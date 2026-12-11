"""Qualitative figures for the paper (nuScenes val, deterministic frames).

  finetune   GT vs. 1%-label fine-tunes: Simple-BEV, ours w/o pre-training (ImageNet), ours pre-trained
  features   PCA (RGB) of frozen 128-d BEV features: ImageNet init, ours (radar / no radar), supervised Simple-BEV
  masks      final segmentation (TP/FP/FN) after 100% / 10% / 1% fine-tuning vs. Simple-BEV
  pretrain   pre-training targets and predictions of our model (semantic / occupancy / radar / velocity / depth)

    python vis_ssl.py --which=finetune,features,pretrain --frames=[100,900,2000,3100,4200,5300]
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from fire import Fire  # noqa: E402

from probe_bev import Backbone  # noqa: E402
from ssl_pretrain.common import X, Z, make_loaders  # noqa: E402

CAM_GRID = [[1, 0, 2], [3, 4, 5]]          # val: reference camera (CAM_FRONT) swapped into slot 0
EXTENT = (-50, 50, -50, 50)                # cam0 x (right), z (forward), metres


def val_set(data_dir, rotate, era=False, motion=False):
    _, val = make_loaders(data_dir, 'trainval', 2, 1, 0, 5, augment=False, shuffle=False,
                          do_shuffle_cams=False, rotate_radar_velocity=rotate, get_motion=motion)
    ds = val.dataset
    if era:
        ds.data_aug_conf['checkpoint_era_resize'] = True
    return ds


def batch(ds, i):
    return tuple(x.unsqueeze(0) if torch.is_tensor(x) else x for x in ds[i])


def mosaic(imgs):
    """imgs (S, 3, H, W) in [0, 1] -> (2H, 3W, 3)."""
    im = imgs.permute(0, 2, 3, 1).cpu().numpy()
    return np.concatenate([np.concatenate([im[j] for j in row], 1) for row in CAM_GRID], 0).clip(0, 1)


def bev(ax, img, title, cmap=None, vmin=None, vmax=None):
    ax.imshow(img, origin='lower', extent=EXTENT, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.plot(0, 0, marker='^', color='red', ms=5)
    ax.set_xlim(EXTENT[0], EXTENT[1])
    ax.set_ylim(EXTENT[2], EXTENT[3])
    ax.set_autoscale_on(False)          # radar beyond the grid must not rescale the panel
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def radar_xz(g):
    from nets.radar_uncertainty import radar_ego_to_cam0
    r, v = radar_ego_to_cam0(g['radar_ego'], g['cam0_T_ego'])
    r = r[0][v[0]]
    return r[:, 0].cpu().numpy(), r[:, 2].cpu().numpy()


def iou(prob, gt, valid):
    p = (prob > 0.5) & (valid > 0)
    t = (gt > 0.5) & (valid > 0)
    return float((p & t).sum()) / max(float((p | t).sum()), 1.0)


def pca_rgb(feats, basis=None):
    """feats list of (C, Z, X) -> list of (Z, X, 3); one PCA basis shared by the list."""
    if basis is None:
        flat = torch.cat([f.flatten(1).t() for f in feats]).float()
        mean = flat.mean(0, keepdim=True)
        sub = flat[torch.randperm(len(flat))[:40000]] - mean
        _, _, V = torch.pca_lowrank(sub, q=3, center=False)
        proj = (flat - mean) @ V
        lo, hi = proj.quantile(0.01, 0), proj.quantile(0.99, 0)
        basis = (mean, V, lo, hi)
    mean, V, lo, hi = basis
    out = []
    for f in feats:
        p = ((f.flatten(1).t().float() - mean) @ V - lo) / (hi - lo)
        out.append(p.clamp(0, 1).view(f.shape[1], f.shape[2], 3).cpu().numpy())
    return out, basis


# ------------------------------------------------------------------ fine-tune figure
def fig_finetune(frames, data_dir, ck, out_dir, device):
    rot, unrot = val_set(data_dir, True), val_set(data_dir, False)
    models = [('Simple-BEV', Backbone('segnet', ck['simplebev_1'], device), unrot),
              ('Ours, no pre-training', Backbone('ssl', ck['imagenet_1'], device), rot),
              ('Ours, pre-trained', Backbone('ssl', ck['ssl_1'], device), rot)]
    n = len(frames)
    fig, axes = plt.subplots(n, 5, figsize=(17, 3.3 * n), gridspec_kw=dict(width_ratios=[1.9, 1, 1, 1, 1]))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(frames):
        preds = []
        for name, bb, ds in models:
            logit, g = bb.seg(batch(ds, i))
            preds.append((name, torch.sigmoid(logit)[0, 0].float().cpu()))
        gt, valid = g['seg_bev'][0, 0].cpu(), g['valid_bev'][0, 0].cpu()
        axes[r, 0].imshow(mosaic(g['imgs'][0]))
        axes[r, 0].set_axis_off()
        axes[r, 0].set_title(f'val frame {i}', fontsize=9)
        bev(axes[r, 1], gt.numpy(), 'ground truth', cmap='gray', vmin=0, vmax=1)
        rx, rz = radar_xz(g)
        axes[r, 1].scatter(rx, rz, s=0.5, c='tab:cyan', alpha=0.6)
        for c, (name, p) in enumerate(preds):
            bev(axes[r, 2 + c], p.numpy(), f'{name}  IoU {100 * iou(p, gt, valid):.1f}',
                cmap='magma', vmin=0, vmax=1)
    fig.suptitle('Fine-tuned with 1% of the labels (vehicle probability, nuScenes val; camera+radar). '
                 'Cyan: radar returns', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = os.path.join(out_dir, 'finetune_1pct.png')
    fig.savefig(path, dpi=130)
    fig.savefig(path.replace('.png', '.pdf'))
    print('saved', path)


# ------------------------------------------------------------------ feature PCA figure
def fig_features(frames, data_dir, ck, out_dir, device):
    rot, unrot = val_set(data_dir, True), val_set(data_dir, False)
    era = val_set(data_dir, False, era=True)
    cols = [('ImageNet init (no pre-training)', lambda: Backbone('ssl', '', device), rot),
            ('Ours, pre-trained', lambda: Backbone('ssl', ck['ssl_pre'], device), rot),
            ('Ours, pre-trained, radar removed', lambda: Backbone('ssl', ck['ssl_pre'], device, radar_mode='empty'), rot),
            ('Simple-BEV, supervised (released)', lambda: Backbone('segnet', ck['simplebev_official'], device), era)]
    feats = {}
    for name, make, ds in cols:
        bb = make()
        feats[name] = [bb.feats(batch(ds, i))[0][0].float().cpu() for i in frames]
        del bb
        torch.cuda.empty_cache()
    gts = [batch(rot, i)[12][0, 0, 0].numpy() for i in frames]
    n = len(frames)
    fig, axes = plt.subplots(n, len(cols) + 1, figsize=(3.3 * (len(cols) + 1), 3.3 * n))
    axes = np.atleast_2d(axes)
    rgbs = {}
    for name, _, _ in cols:
        # one basis per model (fit on all shown frames); radar-removed reuses the pre-trained basis
        basis = rgbs.get('Ours, pre-trained', (None, None))[1] if 'radar removed' in name else None
        rgbs[name] = pca_rgb(feats[name], basis)
    for r in range(n):
        bev(axes[r, 0], gts[r], f'ground truth (frame {frames[r]})', cmap='gray', vmin=0, vmax=1)
        for c, (name, _, _) in enumerate(cols):
            bev(axes[r, c + 1], rgbs[name][0][r], name)
    fig.suptitle('Frozen BEV features, first 3 principal components as RGB', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = os.path.join(out_dir, 'features_pca.png')
    fig.savefig(path, dpi=130)
    fig.savefig(path.replace('.png', '.pdf'))
    print('saved', path)


# ------------------------------------------------------------------ final segmentation masks
def error_map(prob, gt, valid):
    """TP green, FP red, FN blue, TN black, outside valid grey."""
    p, t = prob > 0.5, gt > 0.5
    im = np.zeros(gt.shape + (3,), np.float32)
    im[(p & t).numpy()] = (0.15, 0.8, 0.2)
    im[(p & ~t).numpy()] = (0.9, 0.15, 0.15)
    im[(~p & t).numpy()] = (0.2, 0.45, 1.0)
    im[(valid < 0.5).numpy()] = 0.25
    return im


def fig_masks(frames, data_dir, ck, out_dir, device):
    rot, unrot, era = val_set(data_dir, True), val_set(data_dir, False), val_set(data_dir, False, era=True)
    models = [('Simple-BEV, 100% (released)', lambda: Backbone('segnet', ck['simplebev_official'], device), era),
              ('Ours, no pre-training, 100%', lambda: Backbone('ssl', ck['imagenet_100'], device), rot),
              ('Ours, pre-trained, 100%', lambda: Backbone('ssl', ck['ssl_100'], device), rot),
              ('Ours, pre-trained, 10%', lambda: Backbone('ssl', ck['ssl_10'], device), rot),
              ('Ours, pre-trained, 1%', lambda: Backbone('ssl', ck['ssl_1'], device), rot)]
    preds = {}
    for name, make, ds in models:
        bb = make()
        preds[name] = []
        for i in frames:
            logit, g = bb.seg(batch(ds, i))
            preds[name].append(torch.sigmoid(logit)[0, 0].float().cpu())
        del bb
        torch.cuda.empty_cache()
    n = len(frames)
    fig, axes = plt.subplots(n, len(models) + 2, figsize=(3.0 * (len(models) + 1) + 5.5, 3.1 * n),
                             gridspec_kw=dict(width_ratios=[1.9] + [1] * (len(models) + 1)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(frames):
        g = unpack_g(rot, i, device)
        gt, valid = g['seg_bev'][0, 0].cpu(), g['valid_bev'][0, 0].cpu()
        axes[r, 0].imshow(mosaic(g['imgs'][0]))
        axes[r, 0].set_axis_off()
        axes[r, 0].set_title(f'val frame {i}', fontsize=9)
        bev(axes[r, 1], gt.numpy(), 'ground truth', cmap='gray', vmin=0, vmax=1)
        for c, (name, _, _) in enumerate(models):
            p = preds[name][r]
            bev(axes[r, c + 2], error_map(p, gt, valid), f'{name}\nIoU {100 * iou(p, gt, valid):.1f}')
    fig.suptitle('Final vehicle segmentation (threshold 0.5). Green: true positive, red: false positive, '
                 'blue: missed', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = os.path.join(out_dir, 'final_masks.png')
    fig.savefig(path, dpi=130)
    fig.savefig(path.replace('.png', '.pdf'))
    print('saved', path)


def unpack_g(ds, i, device):
    from ssl_pretrain.step import unpack_batch
    return unpack_batch(batch(ds, i), device)


# ------------------------------------------------------------------ pre-training figure
def fig_pretrain(frames, data_dir, ck, out_dir, device, dav2_source, dav2_weights):
    import saverloader
    from nets.ssl_bev import SSLBEVNet
    from ssl_pretrain.common import Teachers, make_vox
    from ssl_pretrain.flow import load_raft
    from ssl_pretrain.step import StepConfig, pretrain_step
    from ssl_pretrain.targets import BEVGrid
    from ssl_pretrain.teachers import load_depth_anything_metric, load_dino
    ds = val_set(data_dir, True, motion=True)
    vox = make_vox()
    net = SSLBEVNet(Z, 8, X, vox, use_radar=True).to(device)
    saverloader.load(ck['ssl_pre'], net, device_ids=[int(device.split(':')[-1])])
    net.eval()
    teachers = Teachers(load_dino('dinov2_vits14_reg', device), load_depth_anything_metric(
        dav2_source, dav2_weights, 'vits', device=device), (448, 800), flow_model=load_raft(device))
    cfg = StepConfig(p_drop_camera=0.0, p_drop_radar=0.0, depth_scale='motion', global_depth_scale=0.6415)
    grid = BEVGrid(vox, Z, X)
    n = len(frames)
    fig, axes = plt.subplots(n, 7, figsize=(24, 3.4 * n), gridspec_kw=dict(width_ratios=[1.9, 1, 1, 1, 1, 1, 1]))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(frames):
        gen = torch.Generator().manual_seed(i)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            _, _, ex = pretrain_step(net, teachers, batch(ds, i), grid, cfg, device, gen)
        out, g = ex['out'], ex['geom']
        cov = ex['cov'][0, 0].float().cpu()
        (tgt, pred), _ = pca_rgb([ex['sem_t'][0].float().cpu(), out['sem_fused'][0].float().cpu()])
        tgt = tgt * (cov > 0.05).numpy()[..., None]
        occ_t, occ_w = ex['occ_t'][0, 0].float().cpu(), ex['occ_w'][0, 0].float().cpu()
        occ_vis = np.where(occ_w > 0, np.where(occ_t > 0.5, 1.0, 0.0), 0.5)
        radar = ex['radar'][0].float().cpu()
        inp, held = ex['in_valid'][0].cpu(), ex['tgt_valid'][0].cpu()
        vel = out['vel'][0].float().cpu()
        speed = vel.norm(dim=0) * torch.sigmoid(out['occ_fused'][0, 0].float().cpu())
        # depth of the front camera: teacher (scale-aligned) vs student expected depth
        dl = out['depth_logp'][0].float()
        d_student = (dl.exp() * net.bins.centers(dl.device).view(-1, 1, 1)).sum(0).cpu()
        d_teacher = ex['depth'][0, 0, 0].float().cpu()

        axes[r, 0].imshow(mosaic(g['imgs'][0]))
        axes[r, 0].set_axis_off()
        axes[r, 0].set_title(f'val frame {i}', fontsize=9)
        bev(axes[r, 1], tgt, 'semantic target (DINOv2 at teacher depth)')
        bev(axes[r, 2], pred, 'predicted semantics (fused BEV)')
        bev(axes[r, 3], occ_vis, 'occupancy target (white occ., black free)', cmap='gray', vmin=0, vmax=1)
        bev(axes[r, 4], torch.sigmoid(out['occ_fused'][0, 0].float()).cpu().numpy(), 'predicted occupancy',
            cmap='magma', vmin=0, vmax=1)
        bev(axes[r, 5], g['seg_bev'][0, 0].cpu().numpy() * 0.35, 'radar: input (cyan), held-out (red)',
            cmap='gray', vmin=0, vmax=1)
        axes[r, 5].scatter(radar[inp, 0], radar[inp, 2], s=0.6, c='tab:cyan')
        axes[r, 5].scatter(radar[held, 0], radar[held, 2], s=3, c='red')
        bev(axes[r, 6], speed.numpy(), 'predicted speed x occupancy (m/s)', cmap='viridis', vmin=0, vmax=10)
        np.save(os.path.join(out_dir, f'depth_{i}.npy'), np.stack([
            F.interpolate(d_student[None, None], size=d_teacher.shape, mode='bilinear')[0, 0].numpy(),
            d_teacher.numpy()]))
    fig.suptitle('Pre-training targets and predictions of our model (no labels; GT vehicles shown in '
                 'grey under the radar panel for reference only)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = os.path.join(out_dir, 'pretrain_targets.png')
    fig.savefig(path, dpi=130)
    fig.savefig(path.replace('.png', '.pdf'))
    print('saved', path)

    # depth figure: front camera, teacher vs student
    fig, axes = plt.subplots(n, 3, figsize=(12, 2.4 * n))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(frames):
        s, t = np.load(os.path.join(out_dir, f'depth_{i}.npy'))
        img = batch(ds, i)[0][0, 0, 0].permute(1, 2, 0).numpy()
        axes[r, 0].imshow(img.clip(0, 1))
        axes[r, 1].imshow(t, cmap='turbo_r', vmin=0, vmax=60)
        axes[r, 2].imshow(s, cmap='turbo_r', vmin=0, vmax=60)
        for a, ttl in zip(axes[r], ('front camera', 'teacher depth (metric-aligned)', 'student depth')):
            a.set_axis_off()
            a.set_title(ttl, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = os.path.join(out_dir, 'pretrain_depth.png')
    fig.savefig(path, dpi=110)
    print('saved', path)


def main(which='finetune,features,pretrain', frames=(100, 900, 2000, 3100, 4200, 5300),
         data_dir='../nuscenes', out_dir='figures_vis', device='cuda:0', ssl_pre='', ssl_1='', imagenet_1='',
         simplebev_1='', simplebev_official='', dav2_source='', dav2_weights='', ssl_10='', ssl_100='',
         imagenet_100=''):
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(0)
    frames = list(frames)
    ck = dict(ssl_pre=ssl_pre, ssl_1=ssl_1, imagenet_1=imagenet_1, simplebev_1=simplebev_1,
              simplebev_official=simplebev_official, ssl_10=ssl_10, ssl_100=ssl_100, imagenet_100=imagenet_100)
    which = which.split(',') if isinstance(which, str) else list(which)
    if 'finetune' in which:
        fig_finetune(frames, data_dir, ck, out_dir, device)
    if 'features' in which:
        fig_features(frames, data_dir, ck, out_dir, device)
    if 'masks' in which:
        fig_masks(frames, data_dir, ck, out_dir, device)
    if 'pretrain' in which:
        fig_pretrain(frames, data_dir, ck, out_dir, device, dav2_source, dav2_weights)


if __name__ == '__main__':
    Fire(main)
