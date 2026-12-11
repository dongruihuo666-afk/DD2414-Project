"""Sanity statistics of the get_motion dataset fields on real nuScenes data."""
import sys

import torch
from fire import Fire

sys.path.insert(0, '.')
from ssl_pretrain.common import make_loaders  # noqa: E402
from ssl_pretrain.step import unpack_batch  # noqa: E402


def main(data_dir, dset='mini', n=8):
    loader, _ = make_loaders(data_dir, dset, 2, 1, nworkers=2, nsweeps=5, augment=True, get_motion=True)
    it = iter(loader)
    for i in range(n):
        g = unpack_batch(next(it), 'cpu')
        dt = g['dt'][0]
        move = g['cur_T_prev'][0, :, :3, 3].norm(dim=-1)
        vv = g['vel_valid'][0, 0] > 0.5
        speed = g['vel_bev'][0].norm(dim=0)[vv]
        imgdiff = (g['prev_imgs'][0] - g['imgs'][0]).abs().mean().item()
        print('MOTION sample %d: dt=%.3f..%.3fs prev_valid=%d/6 ego_move=%.2fm (%.1f m/s) '
              'vehicle_cells=%d speed mean=%.2f max=%.2f m/s img_absdiff=%.3f'
              % (i, dt.min(), dt.max(), int(g['prev_valid'][0].sum()), move.mean(),
                 (move / dt.clamp_min(1e-3)).mean(), int(vv.sum()),
                 speed.mean() if len(speed) else 0, speed.max() if len(speed) else 0, imgdiff), flush=True)


if __name__ == '__main__':
    Fire(main)
