from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))

from dd2414.runtime.distributed import AcknowledgedDistributedSampler, SeededEpochDataset
from train_imagenet_gt_ddp import SupervisedForward, stream_batches


class TestImageNetGTStudy(unittest.TestCase):
    def test_standalone_cli_imports_from_a_clean_working_directory(self):
        entrypoint = ROOT/'scripts/train_imagenet_gt_ddp.py'
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, '-E', str(entrypoint), '--help'],
                cwd=directory, text=True, capture_output=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('dino-pretrain', result.stdout)

    def test_stream_resumes_across_pass_boundary(self):
        class Dataset:
            def __len__(self):
                return 6

            def __getitem__(self, index):
                return index, index

        ranks = []
        for rank in (0, 1):
            dataset = SeededEpochDataset(Dataset(), 125)
            sampler = AcknowledgedDistributedSampler(dataset, 125, rank, 2)
            batches = stream_batches(dataset, sampler, rank)
            first_pass = [int(next(batches)) for _ in range(3)]
            self.assertEqual((sampler.epoch, sampler.position), (1, 0))
            resumed = AcknowledgedDistributedSampler(dataset, 125, rank, 2)
            resumed.load_state_dict(sampler.state_dict())
            next_step = int(next(batches))
            self.assertEqual(next_step, int(next(stream_batches(dataset, resumed, rank))))
            ranks.extend(first_pass)
        self.assertEqual(sorted(ranks), list(range(6)))

    def test_gt_loss_keeps_uncertainty_weights_in_ddp_forward_graph(self):
        backbone = torch.nn.Module()
        student = backbone.student = torch.nn.Module()
        student.rand_flip = False
        for name in ('ce_weight', 'center_weight', 'offset_weight'):
            setattr(student, name, torch.nn.Parameter(torch.zeros(())))
        student.feature_weight = torch.nn.Parameter(torch.ones(()))
        backbone.features = lambda inputs: (inputs * student.feature_weight, None, None)
        student.decoder = lambda features, flips: dict(
            segmentation=features, instance_center=features, instance_offset=features)
        target = torch.ones(1, 1, 2, 2)
        labels = dict(segmentation=target, valid=target, center=target, offset=torch.zeros_like(target))

        with TemporaryDirectory() as directory:
            address = (Path(directory) / 'rendezvous').as_uri()
            dist.init_process_group('gloo', init_method=address, rank=0, world_size=1)
            try:
                model = DistributedDataParallel(SupervisedForward(backbone), find_unused_parameters=True)
                with model.no_sync():
                    model(2 * target, labels).backward()
                model(2 * target, labels).backward()
                for name in ('ce_weight', 'center_weight', 'offset_weight'):
                    gradient = getattr(student, name).grad
                    self.assertIsNotNone(gradient)
                    self.assertTrue(torch.isfinite(gradient))
                    self.assertNotEqual(float(gradient), 0.)
            finally:
                dist.destroy_process_group()

    def test_decoder_receives_bev_flips_for_gt_alignment(self):
        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.student = torch.nn.Module()
                self.student.rand_flip = True
                self.student.bev_flip1_index = (True,)
                self.student.bev_flip2_index = (False,)
                self.student.decoder = self.decode
                self.flips = None

            def features(self, inputs):
                return inputs, None, None

            def decode(self, features, flips):
                self.flips = flips
                return {key: features for key in ('segmentation', 'instance_center', 'instance_offset')}

        backbone = Backbone()
        model = SupervisedForward(backbone)
        self.assertEqual(model(3), (3, 3, 3))
        self.assertEqual(backbone.flips, ((True,), (False,)))
        backbone.student.rand_flip = False
        model(3)
        self.assertIsNone(backbone.flips)
