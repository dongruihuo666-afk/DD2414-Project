"""Label-free global fallback scale for the depth teacher: median ego-motion scale over
training frames where the ego moved (no LiDAR, no labels)."""
import sys

import torch
from fire import Fire

sys.path.insert(0, '.')
from ssl_pretrain import flow as FL  # noqa: E402
from ssl_pretrain.common import Teachers, make_loaders  # noqa: E402
from ssl_pretrain.step import unpack_batch  # noqa: E402
from ssl_pretrain.teachers import load_depth_anything_metric, load_dino  # noqa: E402


def main(data_dir, dav2_source, dav2_weights, dset='trainval', n=300):
    dev = 'cuda:0'
    train_loader, _ = make_loaders(data_dir, dset, 2, 1, nworkers=6, nsweeps=5, augment=False, shuffle=True,
                                   do_shuffle_cams=False, get_motion=True)
    teachers = Teachers(load_dino('dinov2_vits14_reg', dev), load_depth_anything_metric(
        dav2_source, dav2_weights, device=dev), (448, 800), flow_model=FL.load_raft(dev))
    ks = []
    for i, sample in enumerate(train_loader):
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
        ks += k[ok].tolist()
    t = torch.tensor(ks)
    print('GLOBALSCALE median=%.4f mean=%.4f p10=%.4f p90=%.4f cameras=%d'
          % (t.median(), t.mean(), t.quantile(0.1), t.quantile(0.9), len(ks)), flush=True)


if __name__ == '__main__':
    Fire(main)
