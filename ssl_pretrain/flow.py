"""Pseudo scene flow: frozen optical flow + radar-aligned depth, corrected by radar Doppler.

The two sensors observe complementary motion components:

* optical flow on consecutive 12 Hz camera sweeps pins down motion *across*
  each viewing ray very precisely (pixel accuracy x depth / dt), whereas the
  motion *along* the ray comes from differencing monocular depth and is very
  noisy (error grows with depth);
* radar Doppler measures exactly the radial component, with an error the
  sensor itself reports (VrelLong_rms), and nothing tangential.

Each source is turned into a 2x2 BEV information matrix (inverse covariance)
and information vector. They are accumulated per BEV cell together with a weak
zero-motion prior, and the cell velocity is the information-weighted solution
v = Lambda^-1 eta. The per-cell Lambda doubles as the loss weight, so the
student is held to tangential motion where the camera is confident and to
radial motion where held-out radar observed it.

Velocities are object motion (ego motion removed) in the reference-camera BEV
plane (x right, z forward), in m/s.
"""
import torch
import torch.nn.functional as F
import torchvision

import utils.geom
from ssl_pretrain.targets import doppler_direction
from nets.radar_uncertainty import F_VX_COMP, F_VZ_COMP, F_X, F_Z, decode_uncertainty


def load_raft(device='cuda'):
    """torchvision RAFT-large (C+T+S+K+H, open weights); swap for SEA-RAFT etc. if desired."""
    weights = torchvision.models.optical_flow.Raft_Large_Weights.C_T_SKHT_V2
    model = torchvision.models.optical_flow.raft_large(weights=weights).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def optical_flow(model, prev01, cur01, size=(224, 400), iters=12):
    """Forward flow prev -> cur. imgs (N, 3, H, W) in [0, 1]; returns (N, 2, *size) in pixels of `size`."""
    a = F.interpolate(prev01.float(), size=size, mode='bilinear', align_corners=False) * 2 - 1
    b = F.interpolate(cur01.float(), size=size, mode='bilinear', align_corners=False) * 2 - 1
    return model(a.contiguous(), b.contiguous(), num_flow_updates=iters)[-1]


def _sample(img, u, v, H, W, mode='bilinear'):
    """img (N, C, h, w) defined over an H x W image; sample at image pixel coords u, v (N, P)."""
    h, w = img.shape[-2:]
    uf = (u + 0.5) * (w / W) - 0.5
    vf = (v + 0.5) * (h / H) - 0.5
    grid = torch.stack((2 * uf / max(w - 1, 1) - 1, 2 * vf / max(h - 1, 1) - 1), -1).unsqueeze(1)
    return F.grid_sample(img.float(), grid, mode=mode, align_corners=True,
                         padding_mode='border').squeeze(2)                      # (N, C, P)


def _info_2d(e1, s1, s2):
    """Information matrix with std s1 along unit vector e1 (P, 2), s2 across it. Returns (P, 2, 2)."""
    e2 = torch.stack((-e1[..., 1], e1[..., 0]), -1)
    return (e1[..., :, None] * e1[..., None, :]) / s1[..., None, None] ** 2 \
        + (e2[..., :, None] * e2[..., None, :]) / s2[..., None, None] ** 2


def _splat_info(grid, b_idx, x, z, lam, eta, B):
    """Bilinear accumulation of information matrices (P,2,2) and vectors (P,2) into BEV."""
    vals = torch.cat((lam.reshape(-1, 4)[:, [0, 1, 3]], eta), -1)            # lxx, lxz, lzz, ex, ez
    num, _ = grid.bilinear_splat(b_idx, x, z, vals, torch.ones_like(x), B)
    return num                                                                # (B, 5, Z, X)


def _correspondences(depth_cur, depth_prev, flow, pix_T_cams, velo_T_cams, cur_T_prev, image_hw,
                     ray_hw=(28, 50), max_depth=50.0):
    """Per-camera 3D correspondences of a pixel grid between the previous and current sweep."""
    B, S = velo_T_cams.shape[:2]
    H, W = image_hw
    dev = depth_cur.device
    h, w = ray_hw
    jj, ii = torch.meshgrid(torch.arange(w, device=dev, dtype=torch.float32),
                            torch.arange(h, device=dev, dtype=torch.float32), indexing='xy')
    N = B * S
    u0 = ((jj + 0.5) * (W / w) - 0.5).reshape(1, -1).expand(N, -1)
    v0 = ((ii + 0.5) * (H / h) - 0.5).reshape(1, -1).expand(N, -1)
    fl = flow.reshape(N, 2, *flow.shape[-2:])
    sx, sy = W / fl.shape[-1], H / fl.shape[-2]
    f_uv = _sample(fl, u0, v0, H, W)                                          # (N, 2, P) flow-res px
    u1, v1 = u0 + f_uv[:, 0] * sx, v0 + f_uv[:, 1] * sy
    d0 = _sample(depth_prev.reshape(N, 1, *depth_prev.shape[-2:]), u0, v0, H, W, 'nearest')[:, 0]
    d1 = _sample(depth_cur.reshape(N, 1, *depth_cur.shape[-2:]), u1, v1, H, W, 'nearest')[:, 0]
    fx, fy, cx, cy = utils.geom.split_intrinsics(pix_T_cams.reshape(N, 4, 4))
    def ray(u, v, d):
        return torch.stack(((u - cx[:, None]) / fx[:, None] * d, (v - cy[:, None]) / fy[:, None] * d, d), -1)
    e_T_c = velo_T_cams.reshape(N, 4, 4)
    M = utils.geom.safe_inverse(e_T_c) @ cur_T_prev.reshape(N, 4, 4) @ e_T_c    # cam(t) <- cam(t-1)
    ok = (u1 >= 0) & (u1 <= W - 1) & (v1 >= 0) & (v1 <= H - 1) & (d0 > 1) & (d1 > 1) \
        & (d0 < max_depth) & (d1 < max_depth)
    return dict(u0=u0, v0=v0, u1=u1, v1=v1, d0=d0, d1=d1, X0=ray(u0, v0, d0), X1=ray(u1, v1, d1),
                A=M[:, :3, :3], b=M[:, :3, 3], fx=fx, ok=ok, N=N, B=B, S=S)


@torch.no_grad()
def motion_depth_scale(depth_cur, depth_prev, flow, pix_T_cams, velo_T_cams, cur_T_prev, prev_valid,
                       image_hw, clip=(0.3, 3.0), min_ego_move=0.3, min_points=50, symmetric=True, **kw):
    """Label-free per-camera metric scale of a depth teacher from ego-motion consistency.

    Depth errors of two sweeps 0.1 s apart are strongly correlated (one scale error per
    camera). With accurate ego poses and a mostly static scene, the scale k that makes
    static points consistent, k (X1 - A X0) = b, is the median of <b, D>/|D|^2 over the
    flow correspondences. Returns k (B, S) and a mask (B, S) of cameras where it is
    defined (ego moved more than min_ego_move and enough correspondences).

    symmetric: noise in D enters the denominator of <b,D>/|D|^2 and biases k low
    (regression dilution); the reverse estimator |b|^2/<b,D> is biased high. Their
    geometric mean largely cancels the bias.
    """
    c = _correspondences(depth_cur, depth_prev, flow, pix_T_cams, velo_T_cams, cur_T_prev, image_hw, **kw)
    D = c['X1'] - torch.einsum('nij,npj->npi', c['A'], c['X0'])
    bD = (D * c['b'][:, None]).sum(-1)
    k_pt = bD / (D * D).sum(-1).clamp_min(1e-6)
    k_rev = (c['b'] * c['b']).sum(-1)[:, None] / bD.clamp_min(1e-6)
    moving = (c['b'].norm(dim=-1) > min_ego_move) & (prev_valid.reshape(-1) > 0.5)
    k = torch.ones(c['N'], device=depth_cur.device)
    defined = torch.zeros(c['N'], dtype=torch.bool, device=depth_cur.device)
    for i in range(c['N']):
        sel = c['ok'][i] & torch.isfinite(k_pt[i]) & (k_pt[i] > 0) & (bD[i] > 0)
        if moving[i] and sel.sum() > min_points:
            kf = k_pt[i][sel].median()
            k[i] = (torch.sqrt(kf * k_rev[i][sel].median()) if symmetric else kf).clamp(*clip)
            defined[i] = True
    return k.view(c['B'], c['S']), defined.view(c['B'], c['S'])


@torch.no_grad()
def scene_flow_target(depth_cur, depth_prev, flow, pix_T_cams, cam0_T_camXs, velo_T_cams, cur_T_prev,
                      dt, prev_valid, image_hw, grid, radar=None, radar_tgt_valid=None,
                      ray_hw=(28, 50), max_depth=50.0, rel_depth_std=0.10, abs_depth_std=0.3,
                      flow_px_std=1.0, prior_std=3.0, doppler_min_std=0.1, max_info=25.0,
                      motion_scale=True, motion_scale_clip=(0.7, 1.4), min_ego_move=0.3,
                      residual_scale_std=0.05, max_cell_info=100.0):
    """Radar-corrected pseudo scene flow in BEV.

    depth_cur, depth_prev: (B, S, 1, Ht, Wt) radar-aligned teacher depth of the current
    and previous sweep; flow: (B, S, 2, hf, wf) forward optical flow prev->cur in pixels
    of (hf, wf); velo_T_cams: ego<-camera extrinsics; cur_T_prev: ego(t)<-ego(t-1) per
    camera; dt, prev_valid: (B, S). Returns dict(target (B,2,Z,X), info (B,3,Z,X) =
    [lxx, lxz, lzz], coverage (B,1,Z,X), camera_points, radar_points, motion_scale (B,S)).

    motion_scale: depth errors of two frames 0.1 s apart are strongly correlated, i.e.
    act like one per-camera scale error eps, which turns the ego translation b into fake
    motion eps*b/dt on every static point. Since ego poses are accurate and most pixels
    are static, the scale k that makes the static world consistent, k(X1 - A X0) = b,
    is recovered robustly as the median of <b, D>/|D|^2 over all flow points.
    """
    B, S = cam0_T_camXs.shape[:2]
    H, W = image_hw
    dev = depth_cur.device
    N = B * S
    k = torch.ones(N, device=dev)
    if motion_scale:
        k = motion_depth_scale(depth_cur, depth_prev, flow, pix_T_cams, velo_T_cams, cur_T_prev, prev_valid,
                               image_hw, clip=motion_scale_clip, min_ego_move=min_ego_move,
                               ray_hw=ray_hw, max_depth=max_depth)[0].reshape(N)
        depth_cur, depth_prev = depth_cur * k.view(B, S, 1, 1, 1), depth_prev * k.view(B, S, 1, 1, 1)
    c = _correspondences(depth_cur, depth_prev, flow, pix_T_cams, velo_T_cams, cur_T_prev, image_hw,
                         ray_hw=ray_hw, max_depth=max_depth)
    X0, X1, d0, d1, A, b, fx = c['X0'], c['X1'], c['d0'], c['d1'], c['A'], c['b'], c['fx']
    u1, v1 = c['u1'], c['v1']
    dtt = dt.reshape(N, 1).clamp_min(1e-3)
    X0_in_cur = torch.einsum('nij,npj->npi', A, X0) + b[:, None]
    m_cam = (X1 - X0_in_cur) / dtt[..., None]                                # object motion, cam frame

    c0_T_c = cam0_T_camXs.reshape(N, 4, 4)
    m0 = torch.einsum('nij,npj->npi', c0_T_c[:, :3, :3], m_cam)              # cam0 frame
    p0 = utils.geom.apply_4x4(c0_T_c, X1)                                     # current position, cam0
    origin = c0_T_c[:, :3, 3]
    ray_xz = p0[..., [0, 2]] - origin[:, None, [0, 2]]
    e_ray = ray_xz / ray_xz.norm(dim=-1, keepdim=True).clamp_min(1e-3)

    # uncertainty: along-ray from depth differencing, across-ray from flow accuracy
    sd = lambda d: rel_depth_std * d + abs_depth_std
    s_ego = residual_scale_std * b.norm(dim=-1)[:, None] / dtt                # leftover scale error x ego motion
    s_ray = torch.sqrt((sd(d0) ** 2 + sd(d1) ** 2) / dtt ** 2 + s_ego ** 2)
    s_perp = torch.sqrt(((flow_px_std * 2 ** 0.5 / fx[:, None]) * d1 / dtt + 0.05) ** 2 + s_ego ** 2)
    lam = _info_2d(e_ray, s_ray, s_perp)
    lam = lam / torch.clamp(lam.diagonal(dim1=-2, dim2=-1).amax(-1) / max_info, min=1.0)[..., None, None]
    eta = torch.einsum('npij,npj->npi', lam, m0[..., [0, 2]])

    inside = (u1 >= 0) & (u1 <= W - 1) & (v1 >= 0) & (v1 <= H - 1)
    ok = inside & (d0 > 1) & (d1 > 1) & (d0 < max_depth) & (d1 < max_depth) \
        & (p0[..., 1] > grid.ymin) & (p0[..., 1] < grid.ymax) & (prev_valid.reshape(N, 1) > 0.5) \
        & torch.isfinite(m0).all(-1)
    b_idx = torch.arange(B, device=dev).repeat_interleave(S)[:, None].expand_as(ok)
    acc = _splat_info(grid, b_idx[ok], p0[..., 0][ok], p0[..., 2][ok], lam[ok], eta[ok], B)
    n_cam = int(ok.sum())

    n_rad = 0
    if radar is not None and radar_tgt_valid is not None and radar_tgt_valid.any():
        std, prior = decode_uncertainty(radar)
        sel = radar_tgt_valid
        x, z = radar[..., F_X][sel], radar[..., F_Z][sel]
        ur, vr = doppler_direction(x, z, torch.stack((radar[..., F_VX_COMP][sel], radar[..., F_VZ_COMP][sel]), -1))
        s_d = std['vlong'][sel].clamp_min(doppler_min_std) / prior[sel].clamp_min(0.05).sqrt()
        lam_r = (ur[:, :, None] * ur[:, None, :]) / s_d[:, None, None] ** 2
        lam_r = lam_r / torch.clamp(lam_r.diagonal(dim1=-2, dim2=-1).amax(-1) / max_info, min=1.0)[:, None, None]
        eta_r = lam_r @ (ur * vr[:, None])[..., None]
        rb = torch.arange(B, device=dev)[:, None].expand_as(sel)[sel]
        acc = acc + _splat_info(grid, rb, x, z, lam_r, eta_r[..., 0], B)
        n_rad = int(sel.sum())

    lxx, lxz, lzz, ex, ez = acc.unbind(1)
    covered = (lxx + lzz) > 1e-6
    # cap per-cell information (many points can land in one cell); scaling Lambda and eta
    # together leaves the solution unchanged and only bounds the loss weight
    cap = torch.clamp((lxx + lzz) / max_cell_info, min=1.0)
    lxx, lxz, lzz, ex, ez = lxx / cap, lxz / cap, lzz / cap, ex / cap, ez / cap
    p = 1.0 / prior_std ** 2
    lxx, lzz = lxx + p * covered, lzz + p * covered                           # weak zero-motion prior
    det = (lxx * lzz - lxz * lxz).clamp_min(1e-9)
    vx = (lzz * ex - lxz * ez) / det
    vz = (lxx * ez - lxz * ex) / det
    target = torch.stack((vx, vz), 1) * covered[:, None]
    info = torch.stack((lxx, lxz, lzz), 1) * covered[:, None]
    return dict(target=target, info=info, coverage=covered[:, None].float(),
                camera_points=n_cam, radar_points=n_rad, motion_scale=k.view(B, S))


def flow_loss(pred, tgt, keep=None):
    """Huber on the Mahalanobis distance sqrt(r^T Lambda r) over covered cells.

    No clamp: the Huber tail already bounds the gradient, and a clamp would zero it for
    large (e.g. moving-object) errors."""
    info, cov = tgt['info'], tgt['coverage']
    if keep is not None:
        cov = cov * keep.float().view(-1, 1, 1, 1)
    if cov.sum() == 0:
        return pred.sum() * 0.0
    r = pred.float() - tgt['target']
    rx, rz = r[:, 0], r[:, 1]
    maha = info[:, 0] * rx * rx + 2 * info[:, 1] * rx * rz + info[:, 2] * rz * rz
    dist = torch.sqrt(maha.clamp_min(0) + 1e-6)
    loss = F.smooth_l1_loss(dist, torch.zeros_like(dist), reduction='none', beta=1.0)
    return (loss * cov[:, 0]).sum() / cov.sum()
