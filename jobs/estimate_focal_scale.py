"""Does the depth teacher's metric scale follow the focal length? (label-free)

On augmented training frames, record the ego-motion scale k (symmetric estimator) of
every moving camera together with its focal length fx at image resolution. If the
teacher infers depth from apparent size, k should be ~proportional to fx (log-log
slope ~1). Prints the slope, median k/fx (the focal-normalised fallback constant c),
and the spread of k around c*fx versus around a single constant.
"""
import sys

import torch
from fire import Fire

sys.path.insert(0, '.')
from ssl_pretrain import flow as FL  # noqa: E402
from ssl_pretrain.common import Teachers, make_loaders  # noqa: E402
from ssl_pretrain.step import unpack_batch  # noqa: E402
from ssl_pretrain.teachers import load_depth_anything_metric, load_dino  # noqa: E402


def main(data_dir, dav2_source, dav2_weights, dset='trainval', n=300, augment=True):
    dev = 'cuda:0'
    loader, _ = make_loaders(data_dir, dset, 2, 1, nworkers=6, nsweeps=5, augment=augment, shuffle=True,
                             do_shuffle_cams=True, get_motion=True)
    teachers = Teachers(load_dino('dinov2_vits14_reg', dev), load_depth_anything_metric(
        dav2_source, dav2_weights, device=dev), (448, 800), flow_model=FL.load_raft(dev))
    ks, fxs = [], []
    for i, sample in enumerate(loader):
        if i >= n:
            break
        g = unpack_batch(sample, dev)
        B, S, _, H, W = g['imgs'].shape
        with torch.no_grad():
            flat, prev = g['imgs'].flatten(0, 1), g['prev_imgs'].flatten(0, 1)
            dc = teachers.depth(flat).float().view(B, S, 1, 448, 798)
            dp = teachers.depth(prev).float().view(B, S, 1, 448, 798)
            of = teachers.flow(prev, flat).float()
            k, ok = FL.motion_depth_scale(dc, dp, of.view(B, S, *of.shape[1:]), g['pix_T_cams'], g['velo_T_cams'],
                                          g['cur_T_prev'], g['prev_valid'], (H, W))
        fx = g['pix_T_cams'][..., 0, 0]
        ks += k[ok].tolist()
        fxs += fx[ok].tolist()
    k, fx = torch.tensor(ks), torch.tensor(fxs)
    lk, lf = k.log(), fx.log()
    slope = float(((lf - lf.mean()) * (lk - lk.mean())).sum() / ((lf - lf.mean()) ** 2).sum())
    c = float((k / fx).median())
    const = float(k.median())
    mad = lambda r: float((r.log()).abs().median())
    print('FOCALSCALE cameras=%d fx range %.0f..%.0f  log-log slope=%.3f  c=median(k/fx)=%.6f  '
          'const=%.4f  median|log err| const=%.3f focal=%.3f'
          % (len(k), fx.min(), fx.max(), slope, c, const, mad(k / const), mad(k / (c * fx))), flush=True)
    for lo, hi in ((0, 450), (450, 600), (600, 2000)):
        m = (fx >= lo) & (fx < hi)
        if m.sum() > 5:
            print('FOCALSCALE fx in [%d,%d): n=%d median k=%.3f median fx=%.0f' % (lo, hi, int(m.sum()), k[m].median(), fx[m].median()), flush=True)


if __name__ == '__main__':
    Fire(main)
