"""Self-supervised camera+radar BEV pretraining (no labels, no LiDAR).

Single GPU:
    python train_ssl.py --exp_name=dbg --dset=mini --batch_size=1 --grad_acc=1 ...
Multi-GPU (DDP; each rank runs its own teachers on its own data shard):
    torchrun --standalone --nproc_per_node=8 train_ssl.py --exp_name=ssl_full \
        --data_dir=../nuscenes --dav2_source=../Depth-Anything-V2 \
        --dav2_weights=../ckpts/depth_anything_v2_metric_vkitti_vits.pth \
        --batch_size=16 --grad_acc=3 --max_iters=25000

`batch_size` is the global micro-batch (split over ranks); effective batch is
batch_size * grad_acc. Ablations: --use_radar=False, --p_drop_camera=0
--p_drop_radar=0, --weights='{"sem_rad":0,"occ_cam":0}' (no cross-modal), etc.
"""
import datetime
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from fire import Fire
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import functools

import nuscenesdataset
import saverloader
from nets.ssl_bev import SSLBEVNet
from nets.segnet_ssl import SegnetSSL
from ssl_pretrain.common import Teachers, X, Z, make_loaders, make_vox
from ssl_pretrain.step import StepConfig, pretrain_step
from ssl_pretrain.targets import BEVGrid
from ssl_pretrain.teachers import load_depth_anything_metric, load_dino
from ssl_pretrain import wb

torch.multiprocessing.set_sharing_strategy('file_system')

def _worker_init(worker_id, rank=0, seed=125):
    # different augmentation streams per rank and worker (nuscenesdataset uses np.random)
    np.random.seed(seed + 13 + worker_id + 1000 * rank)
    random.seed(seed + 13 + worker_id + 1000 * rank)


# Not used by the SSL objective; trained later during fine-tuning.
UNUSED_IN_PRETRAINING = ('decoder.', 'ce_weight', 'center_weight', 'offset_weight')


def main(exp_name='ssl', data_dir='../nuscenes', dset='trainval', log_dir='logs_ssl',
         ckpt_dir='checkpoints_ssl', max_iters=25000, batch_size=8, grad_acc=5, lr=3e-4,
         weight_decay=1e-7, nworkers=8, res_scale=2, nsweeps=5, use_radar=True,
         encoder_pretrained=True, dino_name='dinov2_vits14_reg', dino_hub_dir='',
         dav2_source='../Depth-Anything-V2', dav2_weights='', dav2_encoder='vits',
         radar_input_frac=0.7, p_drop_camera=0.2, p_drop_radar=0.3, max_depth=60.0,
         weights=None, log_freq=100, save_freq=1000, keep_latest=3, init_dir='',
         seed=125, amp=True, flow_weight=0.0, flow_size=(224, 400), depth_scale='radar',
         global_depth_scale=1.0, arch='ssl', method='ours', cllap_pseudo_frac=0.7, future_frames=3):
    distributed = 'WORLD_SIZE' in os.environ and int(os.environ['WORLD_SIZE']) > 1
    if distributed:
        dist.init_process_group('nccl')
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank, world, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    device = 'cuda:%d' % local_rank
    is_main = rank == 0
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed)          # identical initial weights on every rank
    assert batch_size % world == 0, 'global batch must divide over ranks'
    local_batch = batch_size // world
    weights = json.loads(weights) if isinstance(weights, str) else (weights or {})
    if arch not in ('ssl', 'segnet'):
        raise ValueError(f"arch must be 'ssl' (SSLBEVNet) or 'segnet' (unchanged Simple-BEV), got {arch!r}")
    if method not in ('ours', 'occfeat', 'cllap', 'crisp'):
        raise ValueError(f'unknown method {method!r}')
    if method != 'ours':
        assert arch == 'segnet', 'competitor objectives are implemented on the Simple-BEV network'
        assert flow_weight == 0, 'flow is part of our objective only'
        depth_scale = 'radar'          # unused by competitor objectives (no depth teacher)
    if depth_scale not in ('radar', 'motion'):
        raise ValueError(f"depth_scale must be 'radar' or 'motion', got {depth_scale!r}")
    if depth_scale == 'motion' and not 0.1 < float(global_depth_scale) < 10:
        raise ValueError(f'implausible global_depth_scale {global_depth_scale}')

    tag = os.environ.get('SLURM_JOB_ID') or datetime.datetime.now().strftime('%m%d_%H%M%S')
    name = '%s_%dx%d_%s' % (exp_name, batch_size, grad_acc, tag)
    ckpt_dir = os.path.join(ckpt_dir, name)
    writer = None
    if is_main:
        os.makedirs(ckpt_dir, exist_ok=True)
        config = {k: v for k, v in locals().items() if isinstance(v, (int, float, str, bool, list, dict))}
        with open(os.path.join(ckpt_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        wb.init(name, config, group='pretrain', job_type='pretrain', tags=[exp_name])
        writer = SummaryWriter(os.path.join(log_dir, name), max_queue=10, flush_secs=60)

    base_loader, _ = make_loaders(data_dir, dset, res_scale, local_batch, nworkers, nsweeps, augment=True,
                                  get_motion=method == 'ours' and (flow_weight > 0 or depth_scale == 'motion'),
                                  get_future_lidar=future_frames if method == 'crisp' else 0)
    sampler = DistributedSampler(base_loader.dataset, num_replicas=world, rank=rank, shuffle=True,
                                 seed=seed, drop_last=True) if distributed else None
    train_loader = DataLoader(base_loader.dataset, batch_size=local_batch, shuffle=sampler is None,
                              sampler=sampler, num_workers=nworkers, drop_last=True,
                              worker_init_fn=functools.partial(_worker_init, rank=rank, seed=seed), pin_memory=False,
                              persistent_workers=nworkers > 0)
    image_hw = (int(224 * res_scale), int(400 * res_scale))

    vox = make_vox()
    grid = BEVGrid(vox, Z, X)
    if arch == 'segnet':
        net = SegnetSSL(Z, 8, X, make_vox(device), use_radar=use_radar,
                        encoder_pretrained=encoder_pretrained, method=method).to(device)
    else:
        net = SSLBEVNet(Z, 8, X, vox, use_radar=use_radar, encoder_pretrained=encoder_pretrained).to(device)
    for n, p in net.named_parameters():
        if n.startswith(UNUSED_IN_PRETRAINING):
            p.requires_grad_(False)
    # find_unused_parameters: a frame without valid radar leaves the radar point MLP unused
    model = torch.nn.parallel.DistributedDataParallel(
        net, device_ids=[local_rank], find_unused_parameters=True) if distributed else net
    flow_model = None
    if flow_weight > 0 or depth_scale == 'motion':
        from ssl_pretrain.flow import load_raft
        flow_model = load_raft(device)
    # OccFeat uses DINOv2 only; CLLAP and CRISP use no image teacher
    teachers = Teachers(load_dino(dino_name, device, dino_hub_dir or None) if method in ('ours', 'occfeat') else None,
                        load_depth_anything_metric(dav2_source, dav2_weights, dav2_encoder, device=device)
                        if method == 'ours' else None,
                        image_hw, flow_model=flow_model, flow_size=flow_size)
    cfg = StepConfig(radar_input_frac=radar_input_frac, p_drop_camera=p_drop_camera,
                     p_drop_radar=p_drop_radar, max_depth=max_depth, weights=weights,
                     flow_weight=flow_weight, depth_scale=depth_scale,
                     global_depth_scale=global_depth_scale, method=method,
                     cllap_pseudo_frac=cllap_pseudo_frac)
    if flow_weight > 0:
        cfg.weights = {**cfg.weights, 'flow': flow_weight}

    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, max_iters + 100, pct_start=0.05,
                                                    cycle_momentum=False, anneal_strategy='linear')
    global_step = 0
    if init_dir:
        global_step = saverloader.load(init_dir, net, optimizer, scheduler, device_ids=[local_rank])
    gen = torch.Generator().manual_seed(seed + 1000 * rank + global_step)
    # resume: continue the data order from the epoch the checkpoint was saved in
    epoch = (global_step * batch_size) // max(len(base_loader.dataset), 1) if init_dir else 0
    if sampler is not None:
        sampler.set_epoch(epoch)
    it = iter(train_loader)
    model.train()
    t_log = time.time()
    while global_step < max_iters:
        global_step += 1
        cfg.progress = (global_step - 1) / max_iters
        sums = {}
        for micro in range(grad_acc):
            try:
                sample = next(it)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                it = iter(train_loader)
                sample = next(it)
            sync = (not distributed) or micro == grad_acc - 1
            ctx = model.no_sync() if not sync else torch.enable_grad()
            with ctx:
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                    loss, metrics, _ = pretrain_step(model, teachers, sample, grid, cfg, device, gen)
                (loss / grad_acc).backward()
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + v / grad_acc
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        if distributed and (global_step % 10 == 0 or global_step % log_freq == 0):
            keys = sorted(sums)
            vec = torch.tensor([sums[k] for k in keys], device=device)
            dist.all_reduce(vec)
            sums = {k: v / world for k, v in zip(keys, vec.tolist())}
        if is_main and global_step % 10 == 0:
            for k, v in sums.items():
                writer.add_scalar('train/' + k, v, global_step)
            writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)
        if is_main and (global_step % log_freq == 0 or global_step == 1):
            dt = (time.time() - t_log) / (1 if global_step == 1 else log_freq)
            t_log = time.time()
            mem = torch.cuda.max_memory_allocated(device) / 2 ** 30
            print('%s step %06d/%d (%.2fs/it, %.1fGB) ' % (name, global_step, max_iters, dt, mem)
                  + ' '.join('%s=%.4f' % kv for kv in sorted(sums.items())), flush=True)
        if is_main and (global_step % save_freq == 0 or global_step == max_iters):
            saverloader.save(ckpt_dir, optimizer, net, global_step, scheduler=scheduler,
                             keep_latest=keep_latest)
    if writer is not None:
        writer.close()
        wb.finish()
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    Fire(main)
