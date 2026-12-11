"""Log finished probe_results/*.json to W&B (one run per result, stable ids).

Results produced by the current probe_bev.py already log themselves; this is
for files written before W&B was set up. Re-running is harmless (same run id).
"""
import glob
import json
import os
import sys

sys.path.insert(0, '.')
from ssl_pretrain import wb  # noqa: E402

skip = ('sanity', 'debug')
for path in sorted(glob.glob('probe_results/*.json')):
    tag = os.path.splitext(os.path.basename(path))[0]
    if any(s in tag for s in skip):
        continue
    d = json.load(open(path))
    wb.init('probe_' + tag, {k: d.get(k) for k in ('model_type', 'init_dir', 'branch', 'readout',
                                                   'radar_mode', 'use_radar', 'train_iters', 'ckpt')},
            group='probe_' + d.get('readout', 'unknown'), job_type='probe',
            tags=[d.get('readout'), d.get('branch'), d.get('radar_mode'), d.get('model_type'), 'backfill'],
            sync_tensorboard=False)
    wb.summary({k: v for k, v in d.items() if k != 'iou_by_threshold'})
    wb.log({'iou_by_threshold/' + t: v for t, v in d['iou_by_threshold'].items()})
    wb.finish()
    print('backfilled', tag, round(100 * d['iou_at_0p5'], 2))
