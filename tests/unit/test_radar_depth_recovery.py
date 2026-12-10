import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from imagenet_gt_study import write
from radar_depth_study import ORIGINAL_COMMIT, report
from recover_radar_depth import watch


class TestRecovery(unittest.TestCase):
    def test_compare_pinned_versions_and_reject_other_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'old'
            dst = Path(tmp)/'recovered'
            src.mkdir()
            dst.mkdir()
            write(dst/'settings.json', dict(reference_evidence=str(src),commit='fixed'))
            for folder,arm,commit,score in [(src,'matched-rms',ORIGINAL_COMMIT,.52),
                                             (dst,'unweighted-rms','fixed',.50)]:
                row = dict(samples=6019, update=25000, vehicle_iou=score, precision=.5,
                           recall=.6, f1=.55, tp=20, fp=4, fn=3, tn=100)
                rec = dict(status='complete', progress=dict(update=25000,validations={'final':row}),
                           config=dict(arm=arm,source_code_commit=commit,total_updates=25000,
                               initial_state_sha256='same',manifest_sha256='same',distributed_training={'ranks':2}))
                write(folder/f'{arm}-gt-only.json',rec)
            report(dst)
            data=json.loads((dst/'analysis.json').read_text())
            self.assertAlmostEqual(data['comparisons']['Probability versus unweighted lift']['vehicle_iou'],2.)
            rec['config']['source_code_commit']='unexpected'
            write(dst/'unweighted-rms-gt-only.json',rec)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                report(dst)

    def test_watch_retries_scheduler_loss_only_once_per_segment_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'old'
            dst=Path(tmp)/'recovered'
            src.mkdir()
            dst.mkdir()
            write(src/'jobs.json',{'matched-rms-gt-only-1':'5'})
            write(dst/'settings.json',dict(reference_evidence=str(src),commit='updated'))
            write(dst/'jobs.json',{'unweighted-rms-gt-only-1':'9','calibrated-depth-dino-pretrain-1':'10'})
            states={'5':{'state':'RUNNING'},'9':{'state':'PREEMPTED'},'10':{'state':'PENDING'}}
            with patch('recover_radar_depth.accounting',return_value=states), patch('recover_radar_depth.submit') as sub:
                watch(dst/'settings.json')
            self.assertEqual(sub.call_count,1)
            self.assertEqual(sub.call_args.args[2:],('unweighted-rms','gt-only',2))
            self.assertEqual(json.loads((dst/'live.json').read_text())['phases']['matched-rms-gt-only']['state'],'RUNNING')
