"""Competitor pretraining objectives re-implemented on the unchanged Simple-BEV network.

All three run inside ``SegnetSSL`` (same encoder, unprojection, metaradar input,
``bev_compressor``) and are fine-tuned / probed exactly like our method, so
only the pretraining signal differs. Unlike ours, all three use LiDAR during
pretraining, as in the original papers.

* ``occfeat``  OccFeat (Sirko-Galouchenko et al., CVPRW 2024). Faithful:
  BEV -> 3D "unsplatting" decoder D_V, L = L_occ + 0.01 L_feat, with L_occ the
  mean BCE over all voxels of single-sweep LiDAR occupancy and L_feat the
  negative cosine to DINOv2 ViT-S/14 features of the occupied voxel centres,
  bilinearly sampled and averaged over the cameras that see them.
* ``cllap``    CLLAP (arXiv 2604.24044). Stage 1 pretrains on pseudo-radar
  sampled from LiDAR with L2R sampling (redundancy removal, two-stage
  intensity / distance / spatial weighted sampling with alpha 4:4:2, mapping
  to the radar plane), stage 2 on real radar. Loss L = L_col + L_global / 6:
  column-level InfoNCE between camera and radar BEV columns (positive =
  most similar camera column in a 3x3 window) and global InfoNCE between
  pooled views of the same scene. Simplifications (unspecified or not
  portable): no FlowNet3D velocities for pseudo-radar (static, v = 0), no
  BCSA attention, 3 global pairs instead of 6 (no radar front view), tau 0.07,
  attention pooling instead of row/column attention, no Lyft data.
* ``crisp``    CRISP (arXiv 2607.04541), single-frame ("0 s history") version.
  From the current camera + radar BEV, an autoregressive decoder conditioned
  on the ego motion predicts LiDAR occupancy of the current and the next
  three keyframes (0.5 s apart) in each keyframe's ego-centric frame. Loss per
  horizon = dense voxel occupancy BCE + sparse ray loss (LiDAR surface
  positive, points before it on the sensor ray negative), as described in
  the paper. Simplifications: conv residual decoder instead of the three
  transformer layers, our 8 height bins instead of 16, no temporal history /
  radar-primed temporal attention (Simple-BEV is single frame).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import utils.geom
from ssl_pretrain import targets as T

LIDAR_ORIGIN_EGO = (0.943713, 0.0, 1.84023)   # nuScenes LIDAR_TOP mounting (ego frame, all cars)
RADAR_HEIGHT_EGO = 0.5                        # nuScenes radar mounting height (ego z)
F_VEL = slice(6, 10)                          # raw + compensated planar velocity rows
F_TIME = 18


# ----------------------------------------------------------------------- heads
class Unsplat(nn.Module):
    """OccFeat's BEV -> 3D decoder D_V: (B, C, Z, X) -> (B, nb, Y, Z, X)."""

    def __init__(self, C, Y, nb=128):
        super().__init__()
        self.Y, self.nb = Y, nb
        self.bev = nn.Sequential(nn.Conv2d(C, nb, 3, padding=1, bias=False), nn.InstanceNorm2d(nb),
                                 nn.ReLU(inplace=True), nn.Conv2d(nb, nb * Y, 1))
        self.vol = nn.Sequential(nn.Conv3d(nb, 2 * nb, 1), nn.Softplus(), nn.Conv3d(2 * nb, nb, 1))

    def forward(self, bev):
        B, _, Z, X = bev.shape
        return self.vol(self.bev(bev).view(B, self.nb, self.Y, Z, X))


class AttnPool(nn.Module):
    """Attention pooling of a feature map to one vector, then a projection MLP."""

    def __init__(self, C, D):
        super().__init__()
        self.score = nn.Conv2d(C, 1, 1)
        self.mlp = nn.Sequential(nn.Linear(C, C), nn.ReLU(inplace=True), nn.Linear(C, D))

    def forward(self, x, groups=1):
        """x: (B*groups, C, h, w) -> (B, D); groups (e.g. cameras) are pooled jointly."""
        N, C, h, w = x.shape
        x = x.float().view(N // groups, groups, C, h * w).permute(0, 2, 1, 3).reshape(N // groups, C, -1)
        a = self.score.weight.view(1, C).float() @ x + self.score.bias.float()
        a = a.softmax(-1)
        return self.mlp((x * a).sum(-1))


def _proj(C, D):
    return nn.Sequential(nn.Conv2d(C, C, 1), nn.ReLU(inplace=True), nn.Conv2d(C, D, 1))


class Forecaster(nn.Module):
    """Autoregressive BEV forecaster conditioned on the ego motion + shared occupancy head."""

    def __init__(self, C, Y):
        super().__init__()
        self.ego = nn.Sequential(nn.Linear(12, 64), nn.ReLU(inplace=True), nn.Linear(64, C))
        self.step = nn.Sequential(nn.Conv2d(C, C, 3, padding=1, bias=False), nn.InstanceNorm2d(C), nn.GELU(),
                                  nn.Conv2d(C, C, 3, padding=1, bias=False), nn.InstanceNorm2d(C))
        self.occ = nn.Sequential(nn.Conv2d(C, C, 3, padding=1, bias=False), nn.InstanceNorm2d(C), nn.GELU(),
                                 nn.Conv2d(C, Y, 1))

    def forward(self, bev, rel):
        """bev (B, C, Z, X); rel (B, K, 12) cam0_t -> cam0_{t+k}. Returns K+1 logits (B, Y, Z, X)."""
        outs, h = [self.occ(bev)], bev
        for k in range(rel.shape[1]):
            h = h + self.step(h + self.ego(rel[:, k].to(h.dtype))[:, :, None, None])
            outs.append(self.occ(h))
        return outs


def build_heads(method, C, Y, teacher_dim, use_radar):
    if method == 'occfeat':
        return nn.ModuleDict(dict(unsplat=Unsplat(C, Y), occ=nn.Conv3d(128, 1, 1),
                                  feat=nn.Linear(128, teacher_dim)))
    if method == 'cllap':
        assert use_radar, 'CLLAP is a camera-radar objective'
        return nn.ModuleDict(dict(col_cam=_proj(C, 128), col_rad=_proj(C, 128),
                                  g_img_fv=AttnPool(C, 128), g_img_bev=AttnPool(C, 128),
                                  g_rad_bev=AttnPool(C, 128)))
    if method == 'crisp':
        return nn.ModuleDict(dict(forecast=Forecaster(C, Y)))
    raise ValueError(method)


# --------------------------------------------------------------------- geometry
def voxelize(vox, xyz_cam0, valid, Z, Y, X):
    """(B, N, 3) cam0 points -> binary occupancy (B, Y, Z, X) (Simple-BEV voxel convention)."""
    B, N, _ = xyz_cam0.shape
    i = vox.Ref2Mem(xyz_cam0, Z, Y, X).round().long()
    x, y, z = i[..., 0], i[..., 1], i[..., 2]
    ok = valid & (x >= 0) & (x < X) & (y >= 0) & (y < Y) & (z >= 0) & (z < Z)
    b = torch.arange(B, device=xyz_cam0.device)[:, None].expand(B, N)
    occ = xyz_cam0.new_zeros((B, Y, Z, X))
    occ[b[ok], y[ok], z[ok], x[ok]] = 1.0
    return occ


def lidar_to_cam0(lidar_ego, cam0_T_ego):
    """(B, 3, V) ego-frame LiDAR (zero padded) -> (B, V, 3) cam0 points + validity."""
    pts = lidar_ego.permute(0, 2, 1).float()
    valid = pts.abs().sum(-1) > 0
    return utils.geom.apply_4x4(cam0_T_ego.float(), pts), valid


def sample_volume(logits, vox, xyz_cam0, Z, Y, X):
    """Trilinear sample of (B, Y, Z, X) logits at (B, P, 3) cam0 points. Returns values, inbounds."""
    m = vox.Ref2Mem(xyz_cam0, Z, Y, X)
    n = torch.stack((2 * m[..., 0] / (X - 1) - 1, 2 * m[..., 1] / (Y - 1) - 1, 2 * m[..., 2] / (Z - 1) - 1), -1)
    inb = (n.abs() <= 1).all(-1)
    vol = logits.float().permute(0, 2, 1, 3).unsqueeze(1)                      # B, 1, Z, Y, X
    val = F.grid_sample(vol, n[:, :, None, None], align_corners=True).view(n.shape[:2])
    return val, inb


def _masked_mean(v, w):
    den = w.sum()
    return (v * w).sum() / den if den > 0 else v.sum() * 0.0


# ---------------------------------------------------------------------- OccFeat
def occfeat_loss(net, out, g, dino, image_hw, lam=0.01, max_vox=20000, generator=None):
    heads, vox = net.baseline_heads, net.vox
    Z, Y, X = net.Z, net.Y, net.X
    bev = out['fused'] if net.use_radar else out['cam']
    B = bev.shape[0]
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        pts, valid = lidar_to_cam0(g['lidar0'], g['cam0_T_ego'])
        occ_t = voxelize(vox, pts, valid, Z, Y, X)
    vol = heads['unsplat'](bev)                                                  # B, nb, Y, Z, X
    occ = heads['occ'](vol).squeeze(1)
    l_occ = F.binary_cross_entropy_with_logits(occ.float(), occ_t)

    S, Dt, hd, wd = g['imgs'].shape[1], dino.shape[1], dino.shape[2], dino.shape[3]
    dino = dino.view(B, S, Dt, hd, wd)
    H, W = image_hw
    preds, tgts = [], []
    for b in range(B):
        idx = occ_t[b].nonzero()                                                 # (P, 3): y, z, x
        if idx.shape[0] > max_vox:
            keep = torch.randperm(idx.shape[0], generator=generator)[:max_vox].to(idx.device)
            idx = idx[keep]
        if idx.shape[0] == 0:
            continue
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            mem = torch.stack((idx[:, 2], idx[:, 0], idx[:, 1]), -1).float()[None]  # x, y, z
            xyz = vox.Mem2Ref(mem, Z, Y, X)                                      # 1, P, 3 voxel centres
            u, v, z = T.project_to_cameras(xyz, g['cam0_T_camXs'][b:b + 1], g['pix_T_cams'][b:b + 1])
            ok = (z > 0.1) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)  # 1, S, P
            grid = torch.stack(((u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1), -1)[0].unsqueeze(1)
            f = F.grid_sample(dino[b].float(), grid, align_corners=False)[:, :, 0]   # S, Dt, P
            w = ok[0].float()                                                    # S, P
            tgt = (f * w[:, None]).sum(0) / w.sum(0).clamp_min(1)                # Dt, P
            seen = w.sum(0) > 0
        if not seen.any():
            continue
        sel = idx[seen]
        preds.append(heads['feat'](vol[b, :, sel[:, 0], sel[:, 1], sel[:, 2]].t()))
        tgts.append(tgt[:, seen].t())
    if preds:
        l_feat = (1 - F.cosine_similarity(torch.cat(preds).float(), torch.cat(tgts), dim=-1)).mean()
    else:
        l_feat = vol.sum() * 0.0
    parts = dict(occ=l_occ, feat=l_feat)
    loss = l_occ + lam * l_feat
    metrics = dict(occ_pos_frac=float(occ_t.mean()))
    return loss, parts, metrics


# ------------------------------------------------------------------------ CLLAP
def l2r_pseudo_radar(lidar0, lidar0_extra, radar_ego, voxel=0.5, far=15.0, alpha=(4.0, 4.0, 2.0),
                     generator=None):
    """CLLAP's LiDAR-to-Radar sampling. Returns pseudo radar (B, 19, R) in the ego frame with
    as many points per frame as the real radar input. alpha = (intensity, distance, spatial)."""
    B, _, R = radar_ego.shape
    out = torch.zeros_like(radar_ego)
    real_valid = radar_ego[:, :3].abs().sum(1) > 0
    for b in range(B):
        n_real = int(real_valid[b].sum())
        pts = lidar0[b].t().float()                                              # V, 3
        ok = pts.abs().sum(-1) > 0
        if n_real == 0 or ok.sum() < 2:
            continue
        pts, inten = pts[ok], lidar0_extra[b, 0][ok].float().clamp_min(0)
        # redundancy removal: one point per voxel (stands in for the KD-tree d_min threshold)
        key = (torch.floor(pts / voxel).long() + 1000).clamp(0, 1999)          # |coord| < 500 m
        key = (key[:, 0] * 2000 + key[:, 1]) * 2000 + key[:, 2]
        _, first = torch.unique(key, return_inverse=True)
        keep = torch.zeros(first.max() + 1, dtype=torch.long, device=pts.device)
        keep.scatter_(0, first, torch.arange(len(first), device=pts.device))
        pts, inten = pts[keep], inten[keep]
        d = pts[:, :2].norm(dim=-1).clamp_min(1.0)
        w_int = inten.sqrt()
        w_dist = 1.0 / d ** 2
        c = pts - pts.mean(0, keepdim=True)
        w_spa = (c ** 2).sum(-1) * len(pts) + (c ** 2).sum()                  # sum_j |p_i - p_j|^2
        norm = lambda w: w / w.sum().clamp_min(1e-12)
        w = alpha[0] * norm(w_int) + alpha[1] * norm(w_dist) + alpha[2] * norm(w_spa)
        n = min(n_real, len(pts))
        n1 = min(n // 2, int((d > far).sum()))
        g = generator if generator is not None and generator.device.type == pts.device.type else None
        chosen = torch.zeros(len(pts), dtype=torch.bool, device=pts.device)
        if n1 > 0:
            wf = torch.where(d > far, w, torch.zeros_like(w))
            chosen[torch.multinomial(wf, n1, replacement=False, generator=g)] = True
        n2 = n - n1
        if n2 > 0:
            wg = torch.where(chosen, torch.zeros_like(w), w)
            chosen[torch.multinomial(wg, n2, replacement=False, generator=g)] = True
        sel = pts[chosen]
        sel[:, 2] = RADAR_HEIGHT_EGO                                            # map to the radar plane
        m = sel.shape[0]
        # radar attributes (RCS, flags, rms ...) borrowed from random real returns of the frame
        src = real_valid[b].nonzero()[:, 0]
        src = src[torch.randint(len(src), (m,), device=src.device)]
        feats = radar_ego[b, :, src].clone()
        feats[:3] = sel.t()
        feats[F_VEL] = 0.0                                                       # static: no scene flow
        feats[F_TIME] = 0.0
        out[b, :, :m] = feats
    return out


def _info_nce(a, b, tau):
    logits = a @ b.t() / tau
    lab = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.t(), lab))


def _gather(x):
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        import torch.distributed.nn.functional as dnn
        return torch.cat(dnn.all_gather(x), 0)
    return x


def cllap_loss(net, out, n_cols=1024, tau=0.07, w_global=1.0 / 6, generator=None):
    heads = net.baseline_heads
    zc = F.normalize(heads['col_cam'](out['cam']).float(), dim=1)               # B, D, Z, X
    zr = F.normalize(heads['col_rad'](out['rad']).float(), dim=1)
    B, D, Z, X = zc.shape
    occ = out['rad_conf'][:, 0] > 0
    l_col, n_used = zc.sum() * 0.0, 0
    for b in range(B):
        cells = occ[b].flatten().nonzero()[:, 0]
        if len(cells) < 2:
            continue
        perm = torch.randperm(len(cells), generator=generator)[:n_cols].to(cells.device)
        cells = cells[perm]
        cz, cx = cells // X, cells % X
        r = zr[b, :, cz, cx].t()                                                 # K, D
        cand = torch.stack([zc[b, :, (cz + dz).clamp(0, Z - 1), (cx + dx).clamp(0, X - 1)].t()
                            for dz in (-1, 0, 1) for dx in (-1, 0, 1)], 1)       # K, 9, D
        best = (cand.detach() * r.detach()[:, None]).sum(-1).argmax(1)          # window search
        pos = cand[torch.arange(len(cells), device=cand.device), best]
        l_col = l_col + _info_nce(r, pos, tau)
        n_used += 1
    l_col = l_col / max(n_used, 1)
    S = out['img_feats'].shape[0] // B
    g = dict(img_fv=heads['g_img_fv'](out['img_feats'], groups=S),
             img_bev=heads['g_img_bev'](out['cam']), rad_bev=heads['g_rad_bev'](out['rad']))
    g = {k: _gather(F.normalize(v.float(), dim=-1)) for k, v in g.items()}
    pairs = (('img_bev', 'img_fv'), ('img_bev', 'rad_bev'), ('img_fv', 'rad_bev'))
    gl = {'g_' + a + '_' + b: _info_nce(g[a], g[b], tau) for a, b in pairs}
    l_glob = sum(gl.values())
    parts = dict(col=l_col, **gl)
    return l_col + w_global * l_glob, parts, dict(cols_frames=float(n_used))


# ------------------------------------------------------------------------ CRISP
def crisp_loss(net, out, g, n_rays=4096, n_free=8, generator=None):
    vox, Z, Y, X = net.vox, net.Z, net.Y, net.X
    bev = out['fused']
    B = bev.shape[0]
    with torch.no_grad(), torch.autocast('cuda', enabled=False):
        cam0_T_ego, ego_T_cam0 = g['cam0_T_ego'].float(), g['ego_T_cam0'].float()
        K = g['fut_lidar'].shape[1]
        rel = cam0_T_ego[:, None] @ g['cur_T_fut'].float() @ ego_T_cam0[:, None]   # B, K, 4, 4
        rel_vec = torch.cat((rel[..., :3, :3].flatten(-2), rel[..., :3, 3] / 10.0), -1)
        clouds = [g['lidar0']] + [g['fut_lidar'][:, k] for k in range(K)]
        valid_t = torch.cat((torch.ones_like(g['fut_valid'][:, :1]), g['fut_valid'].float()), 1)  # B, K+1
        origin = utils.geom.apply_4x4(cam0_T_ego, torch.tensor(LIDAR_ORIGIN_EGO, device=bev.device)
                                      .view(1, 1, 3).expand(B, 1, 3))           # same in every keyframe
    logits = net.baseline_heads['forecast'](bev, rel_vec)
    parts, total = {}, 0.0
    for t, (lg, cloud) in enumerate(zip(logits, clouds)):
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            pts, valid = lidar_to_cam0(cloud, cam0_T_ego)
            occ_t = voxelize(vox, pts, valid, Z, Y, X)
            # rays: LiDAR surface point (occupied) and n_free points before it (free)
            score = torch.rand(valid.shape, generator=generator).to(pts.device) * valid
            idx = score.topk(min(n_rays, valid.shape[1]), dim=1).indices
            p = torch.gather(pts, 1, idx[..., None].expand(-1, -1, 3))
            pv = torch.gather(valid, 1, idx)
            ray = p - origin
            dist = ray.norm(dim=-1, keepdim=True).clamp_min(1e-3)
            frac = torch.rand((B, idx.shape[1], n_free), generator=generator).to(pts.device)
            frac = frac * ((dist - 1.0).clamp_min(0) / dist)                     # stop 1 m before the hit
            free = origin[:, :, None] + frac[..., None] * ray[:, :, None]
            q = torch.cat((p[:, :, None], free), 2).flatten(1, 2)               # B, P*(1+n_free), 3
            lab = torch.zeros(q.shape[:2], device=q.device).view(B, -1, 1 + n_free)
            lab[..., 0] = 1.0
            lab = lab.flatten(1)
            w_ray = (pv & (dist[..., 0] > 2.0))[..., None].expand(-1, -1, 1 + n_free).flatten(1).float()
        vt = valid_t[:, t].view(B, 1, 1, 1)
        dense = _masked_mean(F.binary_cross_entropy_with_logits(lg.float(), occ_t, reduction='none'),
                             vt.expand_as(lg))
        val, inb = sample_volume(lg, vox, q, Z, Y, X)
        w = w_ray * inb.float() * valid_t[:, t:t + 1]
        sparse = _masked_mean(F.binary_cross_entropy_with_logits(val, lab, reduction='none'), w)
        parts['dense_t%d' % t], parts['ray_t%d' % t] = dense, sparse
        total = total + dense + sparse
    return total / len(logits), parts, dict(fut_valid=float(g['fut_valid'].float().mean()))


# ------------------------------------------------------------------------- step
def baseline_step(model, net, teachers, g, cfg, device, generator=None):
    """One pretraining step of a competitor objective. g = unpack_batch(...)."""
    imgs = g['imgs']
    B, S, _, H, W = imgs.shape
    radar_ego = g['radar_ego']
    metrics = {}
    if cfg.method == 'cllap' and cfg.progress < cfg.cllap_pseudo_frac:
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            radar_ego = l2r_pseudo_radar(g['lidar0'], g['lidar0_extra'], radar_ego, generator=None)
        metrics['pseudo_radar'] = 1.0
    elif cfg.method == 'cllap':
        metrics['pseudo_radar'] = 0.0
    extra = dict(radar_ego=radar_ego, cam0_T_ego=g['cam0_T_ego']) if net.use_radar else {}
    if cfg.method == 'occfeat':
        with torch.no_grad():
            dino = teachers.dino(imgs.flatten(0, 1)).float()
        loss_fn = lambda n, o: occfeat_loss(n, o, g, dino, (H, W), generator=generator)  # noqa: E731
    elif cfg.method == 'cllap':
        loss_fn = lambda n, o: cllap_loss(n, o, generator=generator)  # noqa: E731
    elif cfg.method == 'crisp':
        loss_fn = lambda n, o: crisp_loss(n, o, g, generator=generator)  # noqa: E731
    else:
        raise ValueError(cfg.method)
    # the loss runs inside model.forward: DDP must see the head parameters used there
    loss, parts, m, out = model(imgs - 0.5, g['pix_T_cams'], g['cam0_T_camXs'], mode='ssl',
                                loss_fn=loss_fn, **extra)
    metrics.update({k: float(v.detach()) for k, v in parts.items()}, **m, loss=float(loss.detach()))
    if net.use_radar:
        metrics['radar_in'] = float((radar_ego[:, :3].abs().sum(1) > 0).sum()) / B
    return loss, metrics, dict(out=out, geom=g)
