"""Exercise a delayed nonzero rank after the leader publishes config.json."""
from datetime import timedelta
import json
from pathlib import Path
import tempfile
import time
import unittest

import torch.distributed as dist
import torch.multiprocessing as mp

from train_imagenet_gt_ddp import publish_training_config


def exercise_start(rank, world, folder):
    root = Path(folder)
    dist.init_process_group('gloo', init_method=(root/'rdzv').as_uri(),
                            rank=rank, world_size=world, timeout=timedelta(seconds=30))
    try:
        if rank:
            deadline = time.monotonic()+15
            while not (root/'config.json').exists():
                if time.monotonic()>deadline:
                    raise RuntimeError('Leader did not publish the config')
                time.sleep(.015)
        publish_training_config(root, {'seed':125}, resume=False)
        assert json.loads((root/'config.json').read_text()) == {'seed':125}
        # A genuinely distinct new launch must still be rejected on all ranks.
        try:
            publish_training_config(root, {'seed':999}, resume=False)
        except RuntimeError as err:
            assert 'Run already exists' in str(err)
        else:
            raise AssertionError('Previous run was overwritten')
        assert json.loads((root/'config.json').read_text()) == {'seed':125}
        publish_training_config(root, {'seed':125}, resume=True)
    finally:
        dist.destroy_process_group()


class TestDistributedStartup(unittest.TestCase):
    def test_staggered_ranks_and_existing_run_protection(self):
        for world in (2, 5):
            with self.subTest(world=world), tempfile.TemporaryDirectory() as folder:
                mp.start_processes(exercise_start, args=(world, folder), nprocs=world,
                                   start_method='fork', join=True)
