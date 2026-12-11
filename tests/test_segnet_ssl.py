"""SegnetSSL = unchanged Simple-BEV Segnet + pretraining-only heads."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.geom  # noqa: E402
from nets.segnet import Segnet  # noqa: E402
from nets.segnet_ssl import SSL_ONLY, SegnetSSL, segnet_state_from_ssl  # noqa: E402
from ssl_pretrain import targets as TG  # noqa: E402
from ssl_pretrain.step import StepConfig, pretrain_step, unpack_batch  # noqa: E402
from tests.test_ssl import TD, X, Y, Z, FakeTeachers, make_sample, make_vox  # noqa: E402


def ssl_net(use_radar=True):
    torch.manual_seed(0)
    return SegnetSSL(Z, Y, X, make_vox(), use_radar=use_radar, encoder_pretrained=False,
                     depth_bins=16, dmin=1.0, dmax=32.0, teacher_dim=TD)


def plain_segnet(use_radar=True):
    return Segnet(Z, Y, X, make_vox(), use_radar=use_radar, use_metaradar=use_radar, do_rgbcompress=True,
                  rand_flip=False, encoder_type='res101', encoder_pretrained=False)


@pytest.mark.parametrize('use_radar', [True, False])
def test_checkpoint_loads_strictly_into_segnet(use_radar):
    net = ssl_net(use_radar)
    seg = plain_segnet(use_radar)
    state = segnet_state_from_ssl(net.state_dict())
    seg.load_state_dict(state, strict=True)          # identical architecture and names
    assert any(k.startswith(SSL_ONLY) for k in net.state_dict())


def _segnet_inputs(g):
    rad = g['radar_ego'].permute(0, 2, 1)
    xyz = utils.geom.apply_4x4(g['cam0_T_ego'], rad[:, :, :3])
    return make_vox().voxelize_xyz_and_feats(xyz, rad[:, :, 3:], Z, Y, X, assert_cube=False)


@pytest.mark.parametrize('use_radar', [True, False])
def test_fused_bev_equals_simplebev(use_radar):
    net = ssl_net(use_radar).eval()
    seg = plain_segnet(use_radar).eval()
    seg.load_state_dict(segnet_state_from_ssl(net.state_dict()))
    g = unpack_batch(make_sample(B=2), 'cpu')
    with torch.no_grad():
        ours = net(g['imgs'] - 0.5, g['pix_T_cams'], g['cam0_T_camXs'], mode='bev',
                   radar_ego=g['radar_ego'], cam0_T_ego=g['cam0_T_ego'])['fused']
        ref = seg(g['imgs'] - 0.5, g['pix_T_cams'], g['cam0_T_camXs'], make_vox(),
                  rad_occ_mem0=_segnet_inputs(g) if use_radar else None, return_bev=True)
    assert torch.allclose(ours, ref, atol=1e-5), (ours - ref).abs().max()


def test_held_out_radar_is_not_input():
    net = ssl_net().eval()
    g = unpack_batch(make_sample(B=1), 'cpu')
    R = g['radar_ego'].shape[-1]
    keep = torch.zeros(1, R, dtype=torch.bool)
    keep[:, : R // 2] = True
    full = net._radar_bev(g['radar_ego'], torch.ones_like(keep), g['cam0_T_ego'], 1)
    part = net._radar_bev(g['radar_ego'], keep, g['cam0_T_ego'], 1)
    only_kept = g['radar_ego'].clone()
    only_kept[:, :, R // 2:] = 0                     # remove the held-out points entirely
    ref = net._radar_bev(only_kept, torch.ones_like(keep), g['cam0_T_ego'], 1)
    assert torch.equal(part, ref) and not torch.equal(part, full)


def test_branches_and_pretrain_step_gradients():
    net = ssl_net()
    grid = TG.BEVGrid(make_vox(), Z, X)
    cfg = StepConfig(p_drop_camera=0.0, p_drop_radar=0.0)
    loss, metrics, extras = pretrain_step(net, FakeTeachers(), make_sample(B=2), grid, cfg, 'cpu',
                                          torch.Generator().manual_seed(0))
    assert torch.isfinite(loss)
    loss.backward()
    out = extras['out']
    for k in ('cam', 'rad', 'fused'):
        assert out[k].shape == (2, 128, Z, X)
    for name, mod in [('encoder', net.encoder), ('bev_compressor', net.bev_compressor),
                      ('depth_head', net.depth_head), ('sem_rad', net.sem_heads['rad']),
                      ('vel_head', net.vel_head)]:
        grads = [p.grad.abs().sum() for p in mod.parameters() if p.grad is not None]
        assert grads and sum(grads) > 0, name
    assert net.decoder.first_conv.weight.grad is None
    for k in ('image', 'depth', 'sem_cam', 'sem_fused', 'sem_rad', 'occ_cam', 'occ_rad', 'occ_fused'):
        assert metrics[k] > 0, k


def test_radar_branch_ignores_camera_and_dropout():
    net = ssl_net().eval()
    g = unpack_batch(make_sample(B=2), 'cpu')
    args = (g['pix_T_cams'], g['cam0_T_camXs'])
    kw = dict(mode='bev', radar_ego=g['radar_ego'], cam0_T_ego=g['cam0_T_ego'])
    with torch.no_grad():
        a = net(g['imgs'] - 0.5, *args, **kw)
        b = net(torch.rand_like(g['imgs']) - 0.5, *args, **kw)
        d = net(g['imgs'] - 0.5, *args, drop_radar=torch.tensor([True, False]), **kw)
    assert torch.allclose(a['rad'], b['rad'])
    assert not torch.allclose(a['cam'], b['cam'])
    assert torch.allclose(d['fused'][0], a['cam'][0], atol=1e-5)   # radar dropped -> camera-only input
    assert torch.allclose(d['fused'][1], a['fused'][1], atol=1e-5)


def test_rgb_only_step():
    net = ssl_net(use_radar=False)
    grid = TG.BEVGrid(make_vox(), Z, X)
    loss, metrics, _ = pretrain_step(net, FakeTeachers(), make_sample(B=1), grid, StepConfig(), 'cpu',
                                     torch.Generator().manual_seed(0))
    loss.backward()
    assert torch.isfinite(loss) and 'sem_rad' not in metrics
