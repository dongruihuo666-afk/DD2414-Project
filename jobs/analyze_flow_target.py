"""Quality of the pseudo scene-flow target against GT, on real nuScenes frames.

For each frame the target is built (a) from the camera only, (b) camera + radar
Doppler (the training target; all recent returns used as correction), and
(c) camera + radar without the radar depth-scale alignment. Each is scored on
  * vehicle cells: end-point error vs the GT box velocity, split into the radial
    (along-ray from the ego) and tangential components;
  * background cells (no GT vehicle, covered by the target): speed of the target,
    which should be ~0 (pedestrians/cyclists are ignored, so this is an upper bound);
binned by ego speed. Only cells where the target is defined are counted.
"""
import json
import sys
from collections import defaultdict

import torch
from fire import Fire

sys.path.insert(0, '.')
from nets.radar_uncertainty import F_TIME, radar_ego_to_cam0  # noqa: E402
from ssl_pretrain import flow as FL  # noqa: E402
from ssl_pretrain import targets as T  # noqa: E402
from ssl_pretrain.common import Teachers, X, Z, make_loaders, make_vox  # noqa: E402
from ssl_pretrain.step import unpack_batch  # noqa: E402
from ssl_pretrain.teachers import load_depth_anything_metric, load_dino  # noqa: E402


def main(data_dir, dav2_source, dav2_weights, dset='mini', split='val', n=200, out='probe_results/flow_target_quality.json'):
    dev = 'cuda:0'
    train_loader, val_loader = make_loaders(data_dir, dset, 2, 1, nworkers=6, nsweeps=5, augment=False,
                                            shuffle=False, do_shuffle_cams=False, get_motion=True)
    loader = val_loader if split == 'val' else train_loader
    teachers = Teachers(load_dino('dinov2_vits14_reg', dev), load_depth_anything_metric(
        dav2_source, dav2_weights, device=dev), (448, 800), flow_model=FL.load_raft(dev))
    grid = T.BEVGrid(make_vox(), Z, X)
    zs = (torch.arange(Z, device=dev).float() + 0.5) * grid.cz + grid.zmin
    xs = (torch.arange(X, device=dev).float() + 0.5) * grid.cx + grid.xmin
    rz, rx = torch.meshgrid(zs, xs, indexing='ij')
    rn = torch.sqrt(rx ** 2 + rz ** 2).clamp_min(1e-3)
    ur = torch.stack((rx / rn, rz / rn))                                     # radial unit (2, Z, X)

    acc = defaultdict(lambda: defaultdict(float))
    for i, sample in enumerate(loader):
        if i >= n:
            break
        g = unpack_batch(sample, dev)
        B, S, _, H, W = g['imgs'].shape
        radar, valid = radar_ego_to_cam0(g['radar_ego'], g['cam0_T_ego'])
        recent = valid & (radar[..., F_TIME].abs() <= 0.1)
        with torch.no_grad():
            flat, prev = g['imgs'].flatten(0, 1), g['prev_imgs'].flatten(0, 1)
            d_cur = teachers.depth(flat).float().view(B, S, 1, 448, 798)
            d_prev = teachers.depth(prev).float().view(B, S, 1, 448, 798)
            of = teachers.flow(prev, flat).float()
            of = of.view(B, S, *of.shape[1:])
            scale, _ = T.align_depth_scale(d_cur, radar, recent, g['cam0_T_camXs'], g['pix_T_cams'], (H, W))
            ego_speed = float((g['cur_T_prev'][0, :, :3, 3].norm(dim=-1) / g['dt'][0].clamp_min(1e-3)).mean())
            sb = 'ego<1' if ego_speed < 1 else ('ego1-8' if ego_speed < 8 else 'ego>8')
            variants = {
                'camera_only': (scale, None, True),
                'camera+radar': (scale, recent, True),
                'camera+radar_nomotionscale': (scale, recent, False),
                'camera_only_nomotionscale': (scale, None, False),
            }
            for name, (sc, rv, ms) in variants.items():
                s5 = sc.view(B, S, 1, 1, 1)
                tgt = FL.scene_flow_target(d_cur * s5, d_prev * s5, of, g['pix_T_cams'], g['cam0_T_camXs'],
                                           g['velo_T_cams'], g['cur_T_prev'], g['dt'], g['prev_valid'], (H, W),
                                           grid, radar if rv is not None else None, rv, motion_scale=ms)
                if name == 'camera+radar':
                    acc['motion_scale']['sum'] += float(tgt['motion_scale'].mean())
                    acc['motion_scale']['n'] += 1
                cov = tgt['coverage'][0, 0] > 0
                veh = cov & (g['vel_valid'][0, 0] > 0.5)
                bg = cov & (g['seg_bev'][0, 0] < 0.5) & (g['valid_bev'][0, 0] > 0.5)
                err = tgt['target'][0] - g['vel_bev'][0]
                e_rad = (err * ur).sum(0).abs()
                e_tan = (err[0] * -ur[1] + err[1] * ur[0]).abs()
                gt_speed = g['vel_bev'][0].norm(dim=0)
                moving = veh & (gt_speed > 0.5)
                for key in (sb, 'all'):
                    a = acc[f'{name}/{key}']
                    a['frames'] += 1
                    a['veh_cells'] += int(veh.sum())
                    a['veh_moving_cells'] += int(moving.sum())
                    a['veh_epe_sum'] += float(err.norm(dim=0)[veh].sum())
                    a['veh_rad_sum'] += float(e_rad[veh].sum())
                    a['veh_tan_sum'] += float(e_tan[veh].sum())
                    a['moving_epe_sum'] += float(err.norm(dim=0)[moving].sum())
                    a['moving_zero_sum'] += float(gt_speed[moving].sum())
                    a['bg_cells'] += int(bg.sum())
                    a['bg_speed_sum'] += float(tgt['target'][0].norm(dim=0)[bg].sum())
                    a['coverage_sum'] += float(cov.float().mean())
        if i % 20 == 0:
            print('frame', i, 'ego %.1f m/s' % ego_speed, flush=True)

    ms = acc.pop('motion_scale', None)
    if ms:
        print('FLOWQ mean motion scale correction: %.3f' % (ms['sum'] / max(ms['n'], 1)), flush=True)
    res = {}
    for k, a in sorted(acc.items()):
        res[k] = dict(frames=int(a['frames']), coverage=a['coverage_sum'] / max(a['frames'], 1),
                      veh_epe=a['veh_epe_sum'] / max(a['veh_cells'], 1),
                      veh_radial_err=a['veh_rad_sum'] / max(a['veh_cells'], 1),
                      veh_tangential_err=a['veh_tan_sum'] / max(a['veh_cells'], 1),
                      moving_veh_epe=a['moving_epe_sum'] / max(a['veh_moving_cells'], 1),
                      moving_veh_zero_baseline=a['moving_zero_sum'] / max(a['veh_moving_cells'], 1),
                      bg_speed=a['bg_speed_sum'] / max(a['bg_cells'], 1),
                      veh_cells=int(a['veh_cells']), bg_cells=int(a['bg_cells']))
        print('FLOWQ %-32s' % k + ' '.join('%s=%.3f' % (kk, vv) if isinstance(vv, float) else '%s=%d' % (kk, vv)
                                          for kk, vv in res[k].items()), flush=True)
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)


if __name__ == '__main__':
    Fire(main)
