import json
from pathlib import Path
import sys
import unittest

from dd2414.cli.args_train_multisweep_teacher import parse_args
from dd2414.runtime.finetune_extension import check_parent, stop_decision


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'cluster_rpl'))
from extend_depth_finetune import trainer_command


def history(scores):
    return {str(epoch): dict(vehicle_iou=score, samples=6019)
            for epoch, score in enumerate(scores, 1)}


class TestFinetuneExtension(unittest.TestCase):
    def decision(self, scores, limit=20):
        return stop_decision(history(scores), minimum_epochs=10, patience=4, min_delta=.002,
                             epoch_limit=limit, validation_samples=6019)

    def test_minimum_budget_and_archived_best(self):
        scores = [.42, .45, .46, .473, .46] + [.464] * 5
        self.assertIsNone(self.decision(scores[:9])['stop_reason'])
        result = self.decision(scores)
        self.assertEqual(result['stop_reason'], 'validation_iou_plateau')
        self.assertEqual(result['best_epoch'], 4)

    def test_small_gains_accumulate_and_track_true_best(self):
        scores = [.4, .45, .47, .49, .5, .5009, .5017, .5021, .503, .501]
        result = self.decision(scores)
        self.assertIsNone(result['stop_reason'])
        self.assertEqual(result['epochs_without_significant_improvement'], 2)
        self.assertEqual(result['best_epoch'], 9)
        self.assertEqual(self.decision(scores, limit=10)['stop_reason'], 'epoch_limit')

    def test_incomplete_validation_cannot_stop_training(self):
        with self.assertRaises(ValueError):
            self.decision([.4] * 4)
        with self.assertRaises(ValueError):
            self.decision([.4] * 9 + [float('nan')])

    def test_launch_arguments_match_both_archived_runs(self):
        runs = json.loads((ROOT / 'results/depth_study_epochs_20261123/provenance.json').read_text())['runs']
        paths = dict(env_prefix='/env', run_root='/new-output', data_root='/staged-data',
                     workers_per_rank=0, gpus_per_experiment=5, metric_teacher_source='/teacher',
                     metric_teacher_weights='/teacher/weights', metric_teacher_sha256='unused')
        for arm, run in runs.items():
            original = run['finetuning_config']
            paths['bevcar_source'] = original['bevcar_source']
            command = trainer_command(paths, arm, Path('/new-output') / arm,
                                      dict(path='/archive/epoch005.pt', sha256='parent_hash'))
            self.assertNotIn('--checkpoint', command)
            args = vars(parse_args(command[2:]))
            for key in ('resume', 'stop_after_updates', 'checkpoint_every', 'print_every'):
                args.pop(key)
            options = set(args) - {'checkpoint'}
            args = {key: str(value) if isinstance(value, Path) else value for key, value in args.items()}
            args.update({key: original[key] for key in
                         ('manifest_sha256', 'bevcar_sha256', 'dino_weight_sha256')})
            parent = dict(run_config=original, sampler=dict(epoch=5, position=0),
                          progress=dict(epoch=5, update=140650, samples_seen=140650, validations=history([.45] * 5)))
            self.assertEqual(check_parent(parent, args, options), original)
            with self.assertRaises(ValueError):
                check_parent(parent, dict(args, nsweeps=5), options)
