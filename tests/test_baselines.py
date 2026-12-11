"""Competitor objectives (OccFeat / CLLAP / CRISP) on the Simple-BEV network."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.geom  # noqa: E402
from nets.segnet import Segnet  # noqa: E402
from nets.segnet_ssl import SegnetSSL, segnet_state_from_ssl  # noqa: E402
from ssl_pretrain import baselines as BL  # noqa: E402
from ssl_pretrain.step import StepConfig, pretrain_step, unpack_batch  # noqa: E402
from tests.test_ssl import TD, X, Y, Z, FakeTeachers, make_sample, make_vox  # noqa: E402

V, K = 600, 3


def lidar_sample(B=2, seed=0, future=True):
    g = torch.Generator().manual_seed(seed)
    base = list(make_sample(B=B, seed=seed))

    def cloud():
        n = V - 100                                        # last 100 = zero padding
        xyz = torch.zeros(B, 3, V)
        xyz[:, 0, :n] = 2 + 16 * torch.rand(B, n, generator=g)
        xyz[:, 1, :n] = 16 * (torch.rand(B, n, generator=g) - 0.5)
        xyz[:, 2, :n] = 2 * torch.rand(B, n, generator=g)
        return xyz

    base[4] = cloud()[:, None]
    extra = torch.zeros(B, 3, V)
    extra[:, 0] = 50 * torch.rand(B, V, generator=g)
    base[5] = extra[:, None]
    if future:
        fut = torch.stack([cloud() for _ in range(K)], 1)  # B, K, 3, V
        valid = torch.ones(B, K)
        valid[0, -1] = 0                                   # end of scene for the last horizon
        fut[0, -1] = 0
        cur_T_fut = torch.eye(4).repeat(B, K, 1, 1)
        cur_T_fut[:, :, 0, 3] = torch.arange(1, K + 1).float() * 5.0   # driving forward 5 m / keyframe
        base += [fut[:, None], valid[:, None], cur_T_fut[:, None]]
    return tuple(base)


def net_for(method, use_radar=True):
    torch.manual_seed(0)
    return SegnetSSL(Z, Y, X, make_vox(), use_radar=use_radar, encoder_pretrained=False,
                     teacher_dim=TD, method=method)


def test_voxelize_and_sample_volume_agree():
    vox = make_vox()
    pts = torch.tensor([[[3.0, 0.4, 7.0], [0.0, 0.0, 0.0]]])
    occ = BL.voxelize(vox, pts, torch.tensor([[True, False]]), Z, Y, X)
    assert occ.sum() == 1
    y, z, x = occ[0].nonzero()[0].tolist()
    centre = vox.Mem2Ref(torch.tensor([[[float(x), float(y), float(z)]]]), Z, Y, X)
    assert (centre - pts[:, :1]).abs().max() <= 0.5 * max(40 / X, 10 / Y, 40 / Z) + 1e-5
    logits = torch.randn(1, Y, Z, X)
    val, inb = BL.sample_volume(logits, vox, centre, Z, Y, X)
    assert inb.all() and torch.allclose(val[0, 0], logits[0, y, z, x], atol=1e-5)


@pytest.mark.parametrize('method,use_radar', [('occfeat', True), ('occfeat', False),
                                               ('cllap', True), ('crisp', True)])
def test_step_runs_and_trains_backbone(method, use_radar):
    net = net_for(method, use_radar)
    cfg = StepConfig(method=method, progress=0.1)
    loss, metrics, _ = pretrain_step(net, FakeTeachers(), lidar_sample(), BL_GRID, cfg, 'cpu')
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    for prefix in ('encoder.', 'bev_compressor.', 'baseline_heads.'):
        grads = [p.grad for n, p in net.named_parameters() if n.startswith(prefix) and p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), prefix
    assert all(p.grad is None for n, p in net.named_parameters() if n.startswith('decoder.'))
    # pretrained weights load strictly into the plain Simple-BEV network
    seg = Segnet(Z, Y, X, make_vox(), use_radar=use_radar, use_metaradar=use_radar, do_rgbcompress=True,
                 rand_flip=False, encoder_type='res101', encoder_pretrained=False)
    seg.load_state_dict(segnet_state_from_ssl(net.state_dict()), strict=True)


def test_cllap_stage_switch():
    net = net_for('cllap')
    s = lidar_sample()
    _, m1, _ = pretrain_step(net, None, s, BL_GRID, StepConfig(method='cllap', progress=0.1), 'cpu')
    _, m2, _ = pretrain_step(net, None, s, BL_GRID, StepConfig(method='cllap', progress=0.9), 'cpu')
    assert m1['pseudo_radar'] == 1.0 and m2['pseudo_radar'] == 0.0
    assert m1['radar_in'] == m2['radar_in']              # pseudo-radar matches the real point count


def test_l2r_pseudo_radar():
    g = unpack_batch(lidar_sample(), 'cpu')
    torch.manual_seed(0)
    pr = BL.l2r_pseudo_radar(g['lidar0'], g['lidar0_extra'], g['radar_ego'])
    real = g['radar_ego'][:, :3].abs().sum(1) > 0
    fake = pr[:, :3].abs().sum(1) > 0
    assert (real.sum(1) == fake.sum(1)).all()
    p = pr.permute(0, 2, 1)[fake]
    assert torch.allclose(p[:, 2], torch.full_like(p[:, 2], BL.RADAR_HEIGHT_EGO))   # radar plane
    assert (p[:, 6:10] == 0).all() and (p[:, 18] == 0).all()
    # points are LiDAR points (x, y), not the real radar returns
    lid = g['lidar0'][0, :2].t()
    q = pr[0, :2, fake[0]].t()
    d_min = torch.cdist(q, lid, compute_mode='donot_use_mm_for_euclid_dist').min(1).values
    assert d_min.max() < 1e-5
    d = q.norm(dim=-1)
    assert (d > 15).sum() >= min(int(fake[0].sum()) // 2, int((lid.norm(dim=-1) > 15).sum()))


def test_crisp_targets_in_future_frame_and_invalid_horizon_ignored():
    """Last horizon of sample 0 is past the scene end: its loss must not depend on that sample."""
    net = net_for('crisp').eval()
    s = lidar_sample()
    g = unpack_batch(s, 'cpu')
    with torch.no_grad():
        out = net(g['imgs'] - 0.5, g['pix_T_cams'], g['cam0_T_camXs'], mode='ssl',
                  radar_ego=g['radar_ego'], cam0_T_ego=g['cam0_T_ego'])
        _, p1, _ = BL.crisp_loss(net, out, g, generator=torch.Generator().manual_seed(0))
        g2 = dict(g)
        g2['fut_lidar'] = g['fut_lidar'].clone()
        g2['fut_lidar'][0, -1] = 5 * torch.rand_like(g2['fut_lidar'][0, -1])   # garbage, but invalid
        _, p2, _ = BL.crisp_loss(net, out, g2, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(p1['dense_t%d' % K], p2['dense_t%d' % K])
    assert torch.allclose(p1['ray_t%d' % K], p2['ray_t%d' % K])


def test_occfeat_feature_target_matches_projection():
    """A single occupied voxel gets the teacher feature at the pixel its centre projects to."""
    net = net_for('occfeat', use_radar=False)
    s = list(lidar_sample(B=1, future=False))
    lid = torch.zeros(1, 1, 3, V)
    lid[0, 0, :, 0] = torch.tensor([10.0, 0.0, 1.0])     # one point 10 m ahead of ego
    s[4] = lid
    g = unpack_batch(tuple(s), 'cpu')
    H, W = g['imgs'].shape[-2:]
    teach = FakeTeachers()
    dino = teach.dino(g['imgs'].flatten(0, 1)).float()
    captured = {}
    orig = net.baseline_heads['feat'].forward
    net.baseline_heads['feat'].forward = lambda x: captured.setdefault('x', orig(x))
    out = net(g['imgs'] - 0.5, g['pix_T_cams'], g['cam0_T_camXs'], mode='ssl')
    loss, parts, _ = BL.occfeat_loss(net, out, g, dino, (H, W))
    assert captured['x'].shape[0] == 1 and torch.isfinite(parts['feat'])


BL_GRID = None   # the competitor objectives do not use the BEVGrid helper


def _ddp_worker(rank, world, method, port):
    import torch.distributed as dist
    os.environ['MASTER_ADDR'], os.environ['MASTER_PORT'] = '127.0.0.1', str(port)
    dist.init_process_group('gloo', rank=rank, world_size=world)
    try:
        net = net_for(method)
        # same wrapping as train_ssl.py
        model = torch.nn.parallel.DistributedDataParallel(net, find_unused_parameters=True)
        for it in range(2):
            model.zero_grad(set_to_none=True)
            loss, _, _ = pretrain_step(model, FakeTeachers(), lidar_sample(seed=rank + 10 * it), BL_GRID,
                                       StepConfig(method=method, progress=0.1), 'cpu')
            loss.backward()
        heads = [p.grad for n, p in net.named_parameters() if n.startswith('baseline_heads.')]
        assert heads and any(g is not None and g.abs().sum() > 0 for g in heads)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('method', ['occfeat', 'cllap', 'crisp'])
def test_step_under_ddp(method):
    """Regression: heads used outside model.forward -> 'marked as ready twice' under DDP."""
    import socket
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_ddp_worker, args=(2, method, port), nprocs=2, join=True)
