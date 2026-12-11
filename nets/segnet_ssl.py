"""Self-supervised pretraining on the *unchanged* Simple-BEV network.

``SegnetSSL`` subclasses ``Segnet``: encoder, parameter-free ray unprojection
(masked mean over cameras), metaradar voxelisation and ``bev_compressor`` are
exactly Simple-BEV's, with identical parameter names. A checkpoint therefore
loads into a plain ``Segnet`` for probing and fine-tuning; only the
pretraining heads below are dropped:

  * ``depth_head``   image-space depth bins (auxiliary; does not drive lifting)
  * ``image_head``   DINOv2 patch distillation
  * ``sem_heads`` / ``occ_heads``  per BEV map: 'fused', 'cam', 'rad'
  * ``vel_head``     BEV velocity (held-out Doppler)

Simple-BEV has no separate camera / radar BEV branches, so they are obtained by
running the shared ``bev_compressor`` with the other modality's input zeroed
(the encoder and the unprojection run once). This is also what the network
sees at test time when a sensor is missing. Sensor dropout zeroes the dropped
modality's input to the fused pass.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import utils.basic
import utils.geom
from nets.segnet import Segnet
from nets.ssl_bev import DepthBins, head

# parameters that exist only for pretraining (dropped when loading into Segnet)
SSL_ONLY = ('depth_head.', 'image_head.', 'sem_heads.', 'occ_heads.', 'vel_head.',
            'baseline_heads.')   # heads of the re-implemented competitor objectives
METHODS = ('ours', 'occfeat', 'cllap', 'crisp')
RADAR_META = 16   # Simple-BEV metaradar channels (radar rows 3:19)


class SegnetSSL(Segnet):
    def __init__(self, Z, Y, X, vox_util, use_radar=True, encoder_pretrained=True, latent_dim=128,
                 depth_bins=64, dmin=1.0, dmax=64.0, teacher_dim=384, method='ours'):
        super().__init__(Z, Y, X, vox_util, use_radar=use_radar, use_metaradar=use_radar,
                         do_rgbcompress=True, rand_flip=False, latent_dim=latent_dim,
                         encoder_type='res101', encoder_pretrained=encoder_pretrained)
        assert method in METHODS, method
        self.method = method
        self.vox = vox_util
        self.bins = DepthBins(depth_bins, dmin, dmax)
        C = latent_dim
        if method != 'ours':
            # competitor objectives (ssl_pretrain/baselines.py) bring their own heads
            from ssl_pretrain.baselines import build_heads
            self.baseline_heads = build_heads(method, C, Y, teacher_dim, use_radar)
            self.vel_head = None
            return
        self.depth_head = nn.Sequential(nn.Conv2d(C, C, 3, padding=1, bias=False),
                                        nn.BatchNorm2d(C), nn.ReLU(inplace=True),
                                        nn.Conv2d(C, depth_bins, 1))
        self.image_head = head(C, teacher_dim)
        branches = ['cam', 'fused'] + (['rad'] if use_radar else [])
        self.sem_heads = nn.ModuleDict({b: head(C, teacher_dim, sparse=b == 'rad') for b in branches})
        self.occ_heads = nn.ModuleDict({b: head(C, 2, sparse=b == 'rad') for b in branches})
        self.vel_head = head(C, 2) if use_radar else None

    # ------------------------------------------------------------- camera (Simple-BEV)
    def _unproject(self, feats, featpix_T_cams, camXs_T_cam0, B, S):
        """Segnet's unprojection + masked mean over cameras, flattened to (B, C*Y, Z, X)."""
        Z, Y, X = self.Z, self.Y, self.X
        with torch.autocast('cuda', enabled=False):
            feats = feats.float()
            xyz = self.xyz_camA.to(feats.device).repeat(B * S, 1, 1)
            mems = self.vox.unproject_image_to_mem(
                feats, utils.basic.matmul2(featpix_T_cams.float(), camXs_T_cam0.float()),
                camXs_T_cam0.float(), Z, Y, X, xyz_camA=xyz)
            mems = utils.basic.unpack_seqdim(mems, B)                       # B, S, C, Z, Y, X
            mem = utils.basic.reduce_masked_mean(mems, (mems.abs() > 0).float(), dim=1)
            C = mem.shape[1]
            return mem.permute(0, 1, 3, 2, 4).reshape(B, C * Y, Z, X)

    def _radar_bev(self, radar_ego, radar_valid, cam0_T_ego, B):
        """Segnet's metaradar input from the points flagged in radar_valid (others dropped)."""
        Z, Y, X = self.Z, self.Y, self.X
        with torch.autocast('cuda', enabled=False):
            rad = radar_ego.permute(0, 2, 1).float()                         # B, R, 19
            xyz = utils.geom.apply_4x4(cam0_T_ego.float(), rad[:, :, :3])
            # the voxeliser discards points at the cam0 origin: use it for held-out / padding
            xyz = xyz * radar_valid.unsqueeze(-1).float()
            mem = self.vox.voxelize_xyz_and_feats(xyz, rad[:, :, 3:], Z, Y, X, assert_cube=False)
            return mem.permute(0, 1, 3, 2, 4).reshape(B, RADAR_META * Y, Z, X)

    def forward(self, rgb_camXs, pix_T_cams, cam0_T_camXs, radar=None, radar_valid=None,
                drop_camera=None, drop_radar=None, mode='ssl', radar_ego=None, cam0_T_ego=None,
                loss_fn=None):
        """mode 'ssl' -> dict of SSL outputs; 'bev' -> dict of BEV maps.
        Radar input is ``radar_ego`` (B, 19, R; the loader's ego-frame points, as in
        train_nuscenes.py) masked by ``radar_valid`` (B, R).
        ``loss_fn(net, out)`` (competitor methods only): evaluated here so that
        ``baseline_heads`` are used inside the DDP forward; returns
        ``(*loss_fn(self, out), out)``."""
        assert mode in ('ssl', 'bev')
        B, S, _, H, W = rgb_camXs.shape
        __p = lambda x: utils.basic.pack_seqdim(x, B)
        rgb = (__p(rgb_camXs) + 0.5 - self.mean.to(rgb_camXs.device)) / self.std.to(rgb_camXs.device)
        feats = self.encoder(rgb)
        _, C, Hf, Wf = feats.shape
        featpix_T_cams = utils.geom.scale_intrinsics(__p(pix_T_cams), Wf / float(W), Hf / float(H))
        camXs_T_cam0 = utils.geom.safe_inverse(__p(cam0_T_camXs))
        if torch.is_grad_enabled():
            cam_bev = checkpoint(self._unproject, feats, featpix_T_cams, camXs_T_cam0, B, S,
                                 use_reentrant=False)
        else:
            cam_bev = self._unproject(feats, featpix_T_cams, camXs_T_cam0, B, S)

        out = {}
        if self.use_radar:
            assert radar_ego is not None and cam0_T_ego is not None, 'SegnetSSL needs radar_ego/cam0_T_ego'
            if radar_valid is None:
                radar_valid = radar_ego[:, :3].abs().sum(1).gt(0)
            rad_bev = self._radar_bev(radar_ego, radar_valid, cam0_T_ego, B).to(cam_bev.dtype)
            kc = 1.0 if drop_camera is None else (~drop_camera).to(cam_bev.dtype).view(B, 1, 1, 1)
            kr = 1.0 if drop_radar is None else (~drop_radar).to(cam_bev.dtype).view(B, 1, 1, 1)
            out['fused'] = self.bev_compressor(torch.cat((cam_bev * kc, rad_bev * kr), 1))
            out['cam'] = self.bev_compressor(torch.cat((cam_bev, torch.zeros_like(rad_bev)), 1))
            out['rad'] = self.bev_compressor(torch.cat((torch.zeros_like(cam_bev), rad_bev), 1))
            # cells with at least one input return (weights camera->radar distillation)
            out['rad_conf'] = rad_bev.abs().sum(1, keepdim=True).gt(0).float()
        else:
            out['cam'] = self.bev_compressor(cam_bev)
            out['fused'] = out['cam']
        if mode == 'bev':
            return out
        if self.method != 'ours':
            out['img_feats'] = feats            # (B*S, C, h, w), CLLAP front-view features
            if loss_fn is not None:
                # heads used outside forward break DDP (params marked ready twice)
                return (*loss_fn(self, out), out)
            return out

        out['depth_logp'] = F.log_softmax(self.depth_head(feats).float(), dim=1)
        out['image_sem'] = self.image_head(feats)
        for name in self.sem_heads:
            out['sem_' + name] = self.sem_heads[name](out[name])
            occ = self.occ_heads[name](out[name])
            out['occ_' + name] = occ[:, :1]
            out['occ_logvar_' + name] = occ[:, 1:].clamp(-4, 4)
        if self.vel_head is not None:
            out['vel'] = self.vel_head(out['fused'])
        return out


def segnet_state_from_ssl(state):
    """SegnetSSL checkpoint -> Segnet state dict (drops pretraining heads)."""
    return {k: v for k, v in state.items() if not k.startswith(SSL_ONLY)}
