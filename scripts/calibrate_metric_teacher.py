"""Fit camera-Z and uncertainty on train scenes only; evaluate untouched train scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]
from dd2414.models.metric_bev import METRIC_WEIGHT_SHA256, load_metric_teacher, metric_teacher_depth

CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')


def digest(names):
    return hashlib.sha256('\n'.join(names).encode()).hexdigest()


def fit(p, z):
    edges = np.quantile(p, np.linspace(0, 1, 17))
    index = np.searchsorted(edges[1:-1], p)
    centers, targets = [], []
    for i in np.unique(index):
        select = index == i
        centers.append(float(np.median(p[select])))
        targets.append(float(np.median(z[select])))
    if len(centers) < 2 or np.any(np.diff(centers) <= 0):
        raise ValueError('Degenerate teacher calibration')
    targets = np.maximum.accumulate(targets)
    err = np.abs(np.interp(p, centers, targets) - z)
    widths = [max(2., float(np.quantile(err[index == i], .68))) for i in np.unique(index)]
    return dict(centers=centers, targets=targets.tolist(), sigma=widths)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'source', 'weights', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    teacher = load_metric_teacher(args.source, args.weights, METRIC_WEIGHT_SHA256, 'cuda')
    db = NuScenes(version='v1.0-trainval', dataroot=str(args.data), verbose=False)
    train = sorted(create_splits_scenes()['train'])
    assert len(train) == 700 and not set(train).intersection(create_splits_scenes()['val'])
    scenes = {s['name']: s for s in db.scene}
    partitions = [[], []]
    names = [[], []]
    for i, name in enumerate(train):
        scene = scenes[name]
        rec = db.get('sample', scene['first_sample_token'])
        for _ in range(scene['nbr_samples']//2):
            rec = db.get('sample', rec['next'])
        group = int(i % 5 == 0)
        names[group].append(name)
        for cam in CAMERAS:
            uv, z, im = db.explorer.map_pointcloud_to_image(rec['data']['LIDAR_TOP'], rec['data'][cam])
            w, h = im.size
            image = to_tensor(im.resize((800, 448)))[None,None]
            im.close()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p = metric_teacher_depth(teacher, image, 'cuda', (448,798))[0,0].cpu().numpy()
            y = np.clip(((uv[1]+.5)*448/h).astype(int), 0, 447)
            x = np.clip(((uv[0]+.5)*798/w).astype(int), 0, 797)
            depth = np.full(p.shape, np.inf, np.float32)
            np.minimum.at(depth,(y,x),z)
            valid = np.flatnonzero((depth >= 1) & (depth < 80) & np.isfinite(p) & (p>=1) & (p<=80))
            rng = np.random.default_rng(int(rec['token'][:8],16) + CAMERAS.index(cam))
            if len(valid)>512:
                valid = rng.choice(valid,512,replace=False)
            partitions[group].append(np.stack([p.flat[valid],depth.flat[valid]]))
        if (i+1)%100 == 0:
            print('train scenes processed',i+1,flush=True)
    p,z=np.concatenate(partitions[0], axis=1)
    model=fit(p,z)
    q,t=np.concatenate(partitions[1], axis=1)
    calibrated=np.interp(q,model['centers'],model['targets'])
    record=dict(schema=1, teacher_sha256=METRIC_WEIGHT_SHA256, split='official_train_only',
                fit_scenes=len(names[0]), check_scenes=len(names[1]), fit_scene_hash=digest(names[0]),
                check_scene_hash=digest(names[1]),fit_points=len(z),check_points=len(t),model=model,
                check_mae_before_m=float(np.mean(np.abs(q-t))),
                check_mae_after_m=float(np.mean(np.abs(calibrated-t))))
    args.output.parent.mkdir(exist_ok=True,parents=True)
    temp=args.output.with_suffix('.tmp')
    temp.write_text(json.dumps(record,indent=2)+'\n')
    temp.replace(args.output)
    print(json.dumps(record),flush=True)

if __name__ == '__main__':
    main()
