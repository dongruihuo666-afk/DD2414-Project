"""Which per-camera scale for Depth-Anything metric depth is right? (analysis only)

LiDAR is used here purely as ground truth on val frames, never in training.
For every camera we compute the "true" scale median(lidar_depth / teacher_depth)
and compare against: no correction (1.0), the radar median scale used in
training, and the ego-motion self-calibration (when the ego moves).
Also reports the absolute relative depth error of the corrected teacher.
"""
import json
import sys
from collections import defaultdict

import torch
from fire import Fire

sys.path.insert(0, '.')
import utils.geom  # noqa: E402
from nets.radar_uncertainty import F_TIME, radar_ego_to_cam0  # noqa: E402
from ssl_pretrain import flow as FL  # noqa: E402
from ssl_pretrain import targets as T  # noqa: E402
from ssl_pretrain.common import Teachers, X, Z, make_loaders, make_vox  # noqa: E402
from ssl_pretrain.step import unpack_batch  # noqa: E402
from ssl_pretrain.teachers import load_depth_anything_metric, load_dino  # noqa: E402


def main(data_dir, dav2_source, dav2_weights, dset='trainval', n=150, out='probe_results/depth_scale_vs_lidar.json',
         global_scale=None, focal_c=None):
    dev = 'cuda:0'
    _, val_loader = make_loaders(data_dir, dset, 2, 1, nworkers=6, nsweeps=5, augment=False, shuffle=False,
                                 do_shuffle_cams=False, get_motion=True)
    teachers = Teachers(load_dino('dinov2_vits14_reg', dev), load_depth_anything_metric(
        dav2_source, dav2_weights, device=dev), (448, 800), flow_model=FL.load_raft(dev))
    grid = T.BEVGrid(make_vox(), Z, X)
    stats = defaultdict(list)
    for i, sample in enumerate(val_loader):
        if i >= n:
            break
        g = unpack_batch(sample, dev)
        B, S, _, H, W = g['imgs'].shape
        lidar_ego = sample[6][:, 0].to(dev).permute(0, 2, 1).float()                 # (B, V, 3) ego frame
        lidar_ego = lidar_ego[:, lidar_ego[0].norm(dim=-1) > 1.0]
        lidar_cam0 = utils.geom.apply_4x4(g['cam0_T_ego'], lidar_ego)
        radar, valid = radar_ego_to_cam0(g['radar_ego'], g['cam0_T_ego'])
        recent = valid & (radar[..., F_TIME].abs() <= 0.1)
        with torch.no_grad():
            flat, prev = g['imgs'].flatten(0, 1), g['prev_imgs'].flatten(0, 1)
            d_cur = teachers.depth(flat).float().view(B, S, 1, 448, 798)
            d_prev = teachers.depth(prev).float().view(B, S, 1, 448, 798)
            of = teachers.flow(prev, flat).float()
            s_radar, n_anchor = T.align_depth_scale(d_cur, radar, recent, g['cam0_T_camXs'], g['pix_T_cams'], (H, W))
            ft = FL.scene_flow_target(d_cur * s_radar.view(B, S, 1, 1, 1), d_prev * s_radar.view(B, S, 1, 1, 1),
                                      of.view(B, S, *of.shape[1:]), g['pix_T_cams'], g['cam0_T_camXs'],
                                      g['velo_T_cams'], g['cur_T_prev'], g['dt'], g['prev_valid'], (H, W), grid)
            s_motion = s_radar * ft['motion_scale']
            k_raw, k_ok = FL.motion_depth_scale(d_cur, d_prev, of.view(B, S, *of.shape[1:]), g['pix_T_cams'],
                                                g['velo_T_cams'], g['cur_T_prev'], g['prev_valid'], (H, W))
            s_v2 = torch.where(k_ok, k_raw, torch.full_like(k_raw, float(global_scale or 1.0)))
            k_fwd, _ = FL.motion_depth_scale(d_cur, d_prev, of.view(B, S, *of.shape[1:]), g['pix_T_cams'],
                                             g['velo_T_cams'], g['cur_T_prev'], g['prev_valid'], (H, W), symmetric=False)
            ego_moving = (g['cur_T_prev'][0, :, :3, 3].norm(dim=-1) > 0.3)
            u, v, z = T.project_to_cameras(lidar_cam0, g['cam0_T_camXs'], g['pix_T_cams'])
            Ht, Wt = 448, 798
            for s in range(S):
                m = (z[0, s] > 1) & (z[0, s] < 60) & (u[0, s] >= 0) & (u[0, s] <= W - 1) & (v[0, s] >= 0) & (v[0, s] <= H - 1)
                if m.sum() < 50:
                    continue
                ui = (u[0, s, m] * (Wt / W)).round().long().clamp(0, Wt - 1)
                vi = (v[0, s, m] * (Ht / H)).round().long().clamp(0, Ht - 1)
                dt_ = d_cur[0, s, 0, vi, ui]
                ok = dt_ > 0.5
                ratio = z[0, s, m][ok] / dt_[ok]
                s_true = ratio.median()
                stats['true'].append(float(s_true))
                cands = [('none', 1.0), ('radar', float(s_radar[0, s])), ('motion', float(s_motion[0, s]))]
                if global_scale is not None:
                    cands += [('v2_motion_or_global', float(s_v2[0, s])), ('global_only', float(global_scale))]
                if focal_c is not None:
                    fx_s = float(g['pix_T_cams'][0, s, 0, 0])
                    s_focal = float(k_raw[0, s]) if bool(k_ok[0, s]) else focal_c * fx_s
                    cands += [('v3_motion_or_focal', s_focal), ('focal_only', focal_c * fx_s)]
                if bool(k_ok[0, s]):
                    cands += [('motion_symmetric_raw', float(k_raw[0, s])), ('motion_forward_raw', float(k_fwd[0, s]))]
                for name, sc in cands:
                    if name == 'motion' and not bool(ego_moving[s]):
                        continue
                    stats[f'{name}_relerr'].append(abs(sc - float(s_true)) / float(s_true))
                    stats[f'{name}_bias'].append(sc / float(s_true))
                    absrel = ((dt_[ok] * sc - z[0, s, m][ok]).abs() / z[0, s, m][ok]).mean()
                    stats[f'{name}_depth_absrel'].append(float(absrel))
                stats['radar_anchors'].append(int(n_anchor[0, s]))
        if i % 25 == 0:
            print('frame', i, flush=True)
    med = lambda xs: float(torch.tensor(xs).median()) if xs else None
    mean = lambda xs: float(torch.tensor(xs).mean()) if xs else None
    res = {'cameras': len(stats['true']), 'true_scale_median': med(stats['true']),
           'true_scale_p10_p90': [float(torch.tensor(stats['true']).quantile(q)) for q in (0.1, 0.9)]}
    for name in ('none', 'radar', 'motion', 'v2_motion_or_global', 'global_only', 'v3_motion_or_focal', 'focal_only',
                 'motion_symmetric_raw', 'motion_forward_raw'):
        if not stats.get(f'{name}_relerr'):
            continue
        res[name] = dict(scale_relerr_median=med(stats[f'{name}_relerr']),
                         scale_ratio_to_true_median=med(stats[f'{name}_bias']),
                         depth_absrel_mean=mean(stats[f'{name}_depth_absrel']),
                         cameras=len(stats[f'{name}_relerr']))
    print('DEPTHSCALE', json.dumps(res), flush=True)
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)


if __name__ == '__main__':
    Fire(main)
