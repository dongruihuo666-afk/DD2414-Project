"""Regression tests for the review fixes (Doppler direction, in-grid velocity loss,
per-cell flow information cap, checkpoint discovery, half-pixel lifting)."""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import saverloader  # noqa: E402
from nets.ssl_bev import SSLBEVNet  # noqa: E402
from ssl_pretrain import losses as L  # noqa: E402
from ssl_pretrain import targets as T  # noqa: E402
from tests import test_ssl as TS  # noqa: E402


def test_doppler_direction_uses_measured_vector():
    # return at (5, 5) whose radar measured a purely +z radial velocity of 4 m/s
    ur, vr = T.doppler_direction(torch.tensor([5.0]), torch.tensor([5.0]), torch.tensor([[0.0, 4.0]]))
    assert torch.allclose(ur, torch.tensor([[0.0, 1.0]])) and torch.allclose(vr, torch.tensor([4.0]))
    # static return: falls back to the ray from the origin, speed 0
    ur, vr = T.doppler_direction(torch.tensor([3.0]), torch.tensor([4.0]), torch.tensor([[0.0, 0.0]]))
    assert torch.allclose(ur, torch.tensor([[0.6, 0.8]])) and vr.item() == 0.0


def test_radial_velocity_loss_ignores_out_of_grid_returns():
    grid = T.BEVGrid(TS.make_vox(), TS.Z, TS.X)
    vel = torch.zeros(1, 2, TS.Z, TS.X, requires_grad=True)
    radar = torch.zeros(1, 2, 19)
    radar[0, 0, 2], radar[0, 0, 9] = 10.0, 3.0      # in grid, z=10 m, moving 3 m/s
    radar[0, 1, 2], radar[0, 1, 9] = 200.0, 3.0     # far outside the 40 m test grid
    radar[..., 10], radar[..., 11], radar[..., 15] = 1, 3, 1
    vt_in = T.radial_velocity_targets(radar[:, :1], torch.ones(1, 1, dtype=torch.bool))
    vt_both = T.radial_velocity_targets(radar, torch.ones(1, 2, dtype=torch.bool))
    assert torch.allclose(L.radial_velocity(vel, vt_in, grid), L.radial_velocity(vel, vt_both, grid))


def test_saverloader_ignores_non_checkpoint_files():
    with tempfile.TemporaryDirectory() as d:
        m = torch.nn.Linear(2, 2)
        torch.save({'model_state_dict': m.state_dict()}, os.path.join(d, 'model-000000005.pth'))
        open(os.path.join(d, 'config.json'), 'w').write('{}')
        orig = saverloader.torch.load
        saverloader.torch.load = lambda p, map_location=None, **k: orig(p, map_location='cpu', **k)
        try:
            step = saverloader.load(d, m)
        finally:
            saverloader.torch.load = orig
        assert step == 5


def test_half_pixel_lifting_flag_shifts_feature_intrinsics():
    g = TS.unpack_batch(TS.make_sample(1), 'cpu')
    kw = dict(latent_dim=16, depth_bins=16, dmax=32.0, teacher_dim=TS.TD, encoder_pretrained=False)
    a = SSLBEVNet(TS.Z, TS.Y, TS.X, TS.make_vox(), lift_half_pixel=True, **kw).eval()
    b = SSLBEVNet(TS.Z, TS.Y, TS.X, TS.make_vox(), lift_half_pixel=False, **kw).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        fa = a(g['imgs'] - 0.5, g['pix_T_cams'], g['cam0_T_camXs'], mode='bev')['cam']
        fb = b(g['imgs'] - 0.5, g['pix_T_cams'], g['cam0_T_camXs'], mode='bev')['cam']
    assert not torch.allclose(fa, fb)          # conventions differ ...
    assert torch.isfinite(fa).all()            # ... and both are well defined
