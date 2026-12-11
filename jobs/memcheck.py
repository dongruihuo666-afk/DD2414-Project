"""Measure peak GPU memory / step time of one pretraining step on real data."""
import sys
import time

import torch
from fire import Fire

sys.path.insert(0, '.')
from nets.ssl_bev import SSLBEVNet  # noqa: E402
from ssl_pretrain.common import Teachers, X, Z, make_loaders, make_vox  # noqa: E402
from ssl_pretrain.step import StepConfig, pretrain_step  # noqa: E402
from ssl_pretrain.targets import BEVGrid  # noqa: E402
from ssl_pretrain.teachers import load_depth_anything_metric, load_dino  # noqa: E402


def main(data_dir, dav2_source, dav2_weights, dset='mini', batch_sizes=(1, 2), res_scale=2, steps=4):
    dev = 'cuda:0'
    image_hw = (int(224 * res_scale), int(400 * res_scale))
    vox = make_vox()
    grid = BEVGrid(vox, Z, X)
    net = SSLBEVNet(Z, 8, X, vox).to(dev).train()
    teachers = Teachers(load_dino('dinov2_vits14_reg', dev), load_depth_anything_metric(
        dav2_source, dav2_weights, device=dev), image_hw)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], 1e-4)
    for bs in batch_sizes:
        loader, _ = make_loaders(data_dir, dset, res_scale, bs, nworkers=4, nsweeps=5)
        it = iter(loader)
        torch.cuda.reset_peak_memory_stats()
        times = []
        try:
            for i in range(steps):
                sample = next(it)
                torch.cuda.synchronize()
                t = time.time()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss, m, _ = pretrain_step(net, teachers, sample, grid, StepConfig(), dev)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                times.append(time.time() - t)
            print('MEMCHECK batch=%d peak=%.1fGB step=%.2fs (%.2fs/sample) loss=%.3f scale=%.2f anchored=%.2f'
                  % (bs, torch.cuda.max_memory_allocated() / 2 ** 30, sum(times[1:]) / len(times[1:]),
                     sum(times[1:]) / len(times[1:]) / bs, loss.item(), m['depth_scale_mean'],
                     m['depth_scale_anchored_frac']), flush=True)
        except torch.cuda.OutOfMemoryError:
            print('MEMCHECK batch=%d OOM' % bs, flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    Fire(main)
