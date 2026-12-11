"""Tests for the radar-corrected pseudo scene flow (synthetic 6-camera rig)."""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nets import radar_uncertainty as RU  # noqa: E402
from nets.ssl_bev import SSLBEVNet  # noqa: E402
from ssl_pretrain import flow as FL  # noqa: E402
from ssl_pretrain import targets as T  # noqa: E402
from ssl_pretrain.step import StepConfig, pretrain_step, unpack_batch  # noqa: E402
from tests import test_ssl as TS  # noqa: E402

S, H, W = TS.S, TS.H, TS.W
DT = 0.1


def _setup(flow_u=0.0, B=1):
    g = unpack_batch(TS.make_sample(B), 'cpu')
    depth = torch.full((B, S, 1, 28, 56), 10.0)
    flow = torch.zeros(B, S, 2, 16, 28)
    flow[:, 0, 0] = flow_u * (28 / W)            # front camera only, in flow-res pixels
    cur_T_prev = torch.eye(4).repeat(B, S, 1, 1)
    dt = torch.full((B, S), DT)
    valid = torch.ones(B, S)
    return g, depth, flow, cur_T_prev, dt, valid


def _cell(grid, x, z):
    gx, gz = grid.to_cell(torch.tensor(x), torch.tensor(z))
    return int(round(gz.item())), int(round(gx.item()))


def _run(flow_u=0.0, radar=None, tvalid=None):
    g, depth, flow, cT, dt, valid = _setup(flow_u)
    grid = T.BEVGrid(TS.make_vox(), TS.Z, TS.X)
    tgt = FL.scene_flow_target(depth, depth, flow, g['pix_T_cams'], g['cam0_T_camXs'], g['velo_T_cams'],
                               cT, dt, valid, (H, W), grid, radar, tvalid, ray_hw=(14, 28), max_depth=19.0)
    return tgt, grid, g


def test_static_scene_gives_zero_flow():
    tgt, grid, _ = _run(0.0)
    cov = tgt['coverage'][0, 0] > 0
    assert cov.sum() > 0
    assert tgt['target'][0][:, cov].abs().max() < 1e-3


def test_lateral_motion_recovered_from_optical_flow():
    """Front-camera points at 10 m shifted +du px -> lateral speed du/f * D / dt in +x."""
    du = 4.0
    tgt, grid, g = _run(du)
    f = g['pix_T_cams'][0, 0, 0, 0].item()
    expected = du / f * 10.0 / DT
    zi, xi = _cell(grid, 0.0, 10.0)
    vx, vz = tgt['target'][0, :, zi, xi].tolist()
    assert abs(vx - expected) < 0.25 * expected, (vx, expected)
    assert abs(vz) < 0.3 * expected
    # information: much more confident across the ray (x) than along it (z)
    lxx, _, lzz = tgt['info'][0, :, zi, xi].tolist()
    assert lxx > 20 * lzz


def test_radar_doppler_corrects_radial_component():
    """Camera alone cannot see radial motion; a held-out Doppler return supplies it."""
    radar = torch.zeros(1, 1, 19)
    radar[0, 0, RU.F_Z] = 10.0
    radar[0, 0, RU.F_VZ_COMP] = 5.0                   # approaching/receding along +z (radial)
    radar[0, 0, RU.F_PDH0] = 1
    radar[0, 0, RU.F_AMBIG] = 3
    radar[0, 0, RU.F_QUALITY] = 1
    radar[0, 0, RU.F_VX_RMS] = 5                      # 0.018 m/s -> clamped to 0.1 m/s
    tvalid = torch.ones(1, 1, dtype=torch.bool)
    tgt_cam, grid, _ = _run(0.0)
    tgt_rad, _, _ = _run(0.0, radar, tvalid)
    zi, xi = _cell(grid, 0.0, 10.0)
    assert abs(tgt_cam['target'][0, 1, zi, xi]) < 0.1
    assert abs(tgt_rad['target'][0, 1, zi, xi] - 5.0) < 0.6, tgt_rad['target'][0, :, zi, xi]
    assert abs(tgt_rad['target'][0, 0, zi, xi]) < 0.3      # tangential still from camera (static)


def test_flow_loss_zero_at_target_and_positive_elsewhere():
    tgt, _, _ = _run(4.0)
    pred_ok = tgt['target'].clone()
    assert FL.flow_loss(pred_ok, tgt) < 1e-2
    assert FL.flow_loss(pred_ok + 2.0, tgt) > 0.1


class FlowTeachers(TS.FakeTeachers):
    def flow(self, prev, cur):
        return torch.zeros(prev.shape[0], 2, 16, 28)


def test_pretrain_step_with_flow_backward():
    s = list(TS.make_sample(B=2))
    B = 2
    s += [torch.rand(B, 1, S, 3, H, W), torch.eye(4).repeat(B, 1, S, 1, 1), torch.full((B, 1, S), DT),
          torch.ones(B, 1, S), torch.zeros(B, 1, 2, TS.Z, TS.X), torch.zeros(B, 1, 1, TS.Z, TS.X)]
    torch.manual_seed(0)
    net = SSLBEVNet(TS.Z, TS.Y, TS.X, TS.make_vox(), latent_dim=16, depth_bins=16, dmax=32.0,
                    teacher_dim=TS.TD, encoder_pretrained=False)
    cfg = StepConfig(p_drop_camera=0.0, p_drop_radar=0.0, flow_weight=0.5, weights={'flow': 0.5})
    loss, metrics, extras = pretrain_step(net, FlowTeachers(), tuple(s), T.BEVGrid(TS.make_vox(), TS.Z, TS.X),
                                          cfg, 'cpu', torch.Generator().manual_seed(0))
    assert 'flow' in metrics and math.isfinite(metrics['flow'])
    assert extras['flow_t']['camera_points'] > 0
    loss.backward()
    assert net.vel_head[-1].weight.grad.abs().sum() > 0


def test_motion_scale_removes_fake_motion_from_depth_scale_error():
    """Ego drives forward 1.5 m; teacher depth is 20% too large in both frames.
    Without self-calibration static points get fake motion ~0.2 * v_ego; with it ~0."""
    B = 1
    g = unpack_batch(TS.make_sample(B), 'cpu')
    grid = T.BEVGrid(TS.make_vox(), TS.Z, TS.X)
    fwd = 1.5
    cur_T_prev = torch.eye(4).repeat(B, S, 1, 1)
    cur_T_prev[..., 0, 3] = -fwd                       # previous ego origin is 1.5 m behind (ego x fwd)
    # static world: a wall 12 m ahead (cam0 z); prev depth is 13.5 m; flow from exact projection
    K = g['pix_T_cams'][0, 0]
    f = K[0, 0].item()
    hf, wf = 16, 28
    jj, ii = torch.meshgrid(torch.arange(wf).float(), torch.arange(hf).float(), indexing='xy')
    u = (jj + 0.5) * (W / wf) - 0.5
    v = (ii + 0.5) * (H / hf) - 0.5
    cx, cy = K[0, 2].item(), K[1, 2].item()
    z0, z1 = 12.0 + fwd, 12.0
    u1 = cx + (u - cx) * z0 / z1
    v1 = cy + (v - cy) * z0 / z1
    flow = torch.zeros(B, S, 2, hf, wf)
    flow[0, 0, 0] = (u1 - u) * (wf / W)
    flow[0, 0, 1] = (v1 - v) * (hf / H)
    d_cur = torch.full((B, S, 1, 28, 56), z1 * 1.2)
    d_prev = torch.full((B, S, 1, 28, 56), z0 * 1.2)
    dt = torch.full((B, S), DT)
    valid = torch.zeros(B, S)
    valid[:, 0] = 1                                   # front camera only
    args = (d_cur, d_prev, flow, g['pix_T_cams'], g['cam0_T_camXs'], g['velo_T_cams'], cur_T_prev, dt,
            valid, (H, W), grid)
    kw = dict(ray_hw=(14, 28), max_depth=30.0, prior_std=100.0)
    bad = FL.scene_flow_target(*args, motion_scale=False, **kw)
    good = FL.scene_flow_target(*args, motion_scale=True, **kw)
    v_ego = fwd / DT
    # each target is evaluated on its own covered cells (the wrong scale places the wall elsewhere)
    fake_bad = bad['target'][0][:, bad['coverage'][0, 0] > 0].norm(dim=0).median()
    fake_good = good['target'][0][:, good['coverage'][0, 0] > 0].norm(dim=0).median()
    assert fake_bad > 0.1 * v_ego, fake_bad
    assert fake_good < 0.03 * v_ego, fake_good
    assert abs(good['motion_scale'][0, 0].item() - 1 / 1.2) < 0.03


def test_pretrain_step_motion_depth_scale_falls_back_to_global():
    """Static ego -> motion scale undefined -> every camera uses the global fallback."""
    B = 1
    s = list(TS.make_sample(B=B))
    s += [torch.rand(B, 1, S, 3, H, W), torch.eye(4).repeat(B, 1, S, 1, 1), torch.full((B, 1, S), DT),
          torch.ones(B, 1, S), torch.zeros(B, 1, 2, TS.Z, TS.X), torch.zeros(B, 1, 1, TS.Z, TS.X)]
    torch.manual_seed(0)
    net = SSLBEVNet(TS.Z, TS.Y, TS.X, TS.make_vox(), latent_dim=16, depth_bins=16, dmax=32.0,
                    teacher_dim=TS.TD, encoder_pretrained=False)
    cfg = StepConfig(p_drop_camera=0.0, p_drop_radar=0.0, depth_scale='motion', global_depth_scale=0.7)
    loss, metrics, extras = pretrain_step(net, FlowTeachers(), tuple(s), T.BEVGrid(TS.make_vox(), TS.Z, TS.X),
                                          cfg, 'cpu', torch.Generator().manual_seed(0))
    assert abs(metrics['depth_scale_mean'] - 0.7) < 1e-5
    assert metrics['depth_scale_motion_frac'] == 0.0
    assert torch.isfinite(loss)
