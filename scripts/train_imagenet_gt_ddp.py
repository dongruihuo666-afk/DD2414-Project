"""Two-rank full-data comparison of direct GT training and DINO then GT."""

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from _bootstrap import enable_source_package

ROOT = Path(__file__).resolve().parents[1]
enable_source_package()
sys.path.insert(0, str(ROOT))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from dd2414.data.manifest import IndexedSubset, validate_scaling_manifest
from dd2414.evaluation.followup import labels_from_batch, load_datasets, official_counts, supervised_loss
from dd2414.evaluation.probe import metrics_from_counts, reset_seeds
from dd2414.losses.supervised import SimpleLoss
from dd2414.models.metric_bev import (build_metric_model, configure_metric_pretraining,
                                      METRIC_WEIGHT_SHA256, load_metric_teacher)
from dd2414.models.multisweep import configure, prepare_bevcar_inputs
from dd2414.objectives.metric_bev import MetricPretrainingForward, metric_pretraining_loss
from dd2414.runtime.distributed import (
    AcknowledgedDistributedSampler, SeededEpochDataset, any_rank, load_ddp_checkpoint,
    mean_scalars, rank_zero_call, require_completed_ddp_pretraining, save_ddp_checkpoint,
    validation_shard,
)
from dd2414.runtime.fullsize import atomic_json_write, learning_rate_at_step
from dd2414.runtime.provenance import code_commit, digest_file, state_digest
from dd2414.teachers.dino import load_teacher


TRAIN_SAMPLES = 28130
VAL_SAMPLES = 6019
WORLD_SIZE = 2
GT_BATCH = 40
GT_UPDATES = 25000
DINO_EPOCHS = 50
SEED = 125


# (radar RMS input, camera lift, pretraining teacher)
ARMS = {
    'zero-rms': ('zero', 'probability', None),
    'matched-rms': ('matched', 'probability', None),
    'shuffled-rms': ('shuffled', 'probability', None),
    'unweighted-rms': ('matched', 'unweighted', None),
    'double-dino': ('matched', 'probability', 'dino'),
    'calibrated-depth': ('matched', 'probability', 'calibrated'),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('gt-only', 'dino-pretrain', 'dino-gt'))
    for name in ('data-root', 'manifest', 'bevcar-source', 'imagenet-weights', 'run-dir'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--imagenet-sha256', required=True)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-updates', type=int)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--depth-source', type=Path)
    parser.add_argument('--depth-weights', type=Path)
    parser.add_argument('--calibration-file', type=Path)
    args = parser.parse_args()
    if args.arm:
        args.rms_mode, args.projection, supervision = ARMS[args.arm]
        if (args.phase == 'gt-only') != (supervision is None):
            parser.error('Arm and training phase disagree')
        if supervision == 'calibrated' and not args.calibration_file:
            parser.error('Calibrated depth requires the training-only calibration file')
        args.depth_teacher_resolution = (448, 798)
        args.metric_depth_weight, args.metric_depth_sigma = .05, 2.
    if (args.phase == 'dino-gt') != bool(args.parent):
        parser.error('Only dino-gt takes a completed DINO pretraining checkpoint')
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error('The update stop must be positive')
    args.seed = SEED
    args.teacher_resolution = (448, 798)
    args.image_weight, args.bev_weight = .2, .8
    return args


def initialize_imagenet(backbone, path, sha256):
    """Load the official ImageNet-1K V1 backbone, keeping project-specific layers."""
    if not sha256.startswith('63fe2227') or digest_file(path) != sha256:
        raise ValueError('ResNet101 ImageNet-1K V1 SHA-256 mismatch')
    state = torch.load(path, map_location='cpu', weights_only=True)
    encoder = backbone.student.encoder
    trunk = {}
    for source, target in (('conv1', '0'), ('bn1', '1'), ('layer1', '4'), ('layer2', '5')):
        trunk.update({target + name[len(source):]: value for name, value in state.items()
                      if name.split('.')[0] == source})
    encoder.backbone.load_state_dict(trunk, strict=True)
    encoder.layer3.load_state_dict({k.removeprefix('layer3.'): v for k, v in state.items()
                                    if k.startswith('layer3.')}, strict=True)
    return state_digest(backbone)


class SupervisedForward(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.criterion = SimpleLoss(2.13)

    def forward(self, inputs, labels=None):
        student = self.backbone.student
        features, _, _ = self.backbone.features(inputs)
        flips = (student.bev_flip1_index, student.bev_flip2_index) if student.rand_flip else None
        output = student.decoder(features, flips)
        tensors = (output['segmentation'], output['instance_center'], output['instance_offset'])
        if labels is None:
            return tensors
        # The loss reads learned uncertainty weights on the student; DDP must
        # see their gradient paths through the result of this wrapped forward.
        loss, _, _ = supervised_loss(student, (None, None, *tensors), labels, self.criterion)
        return loss


def stream_batches(dataset, sampler, rank):
    """Carry accumulation across epoch boundaries so every GT update sees 40 samples."""
    while True:
        dataset.epoch = sampler.epoch
        loader = DataLoader(dataset, sampler=sampler, batch_size=1, num_workers=0,
                            pin_memory=True, generator=torch.Generator().manual_seed(SEED + sampler.epoch + 1000*rank))
        for positions, batch in loader:
            sampler.acknowledge(len(positions))
            yield batch


def load_parent(backbone, path, config):
    parent = torch.load(path, map_location='cpu', weights_only=False)
    require_completed_ddp_pretraining(parent)
    original = parent['run_config']
    for key in ('imagenet_sha256', 'initial_state_sha256', 'manifest_sha256', 'bevcar_sha256', 'source_code_commit'):
        if original[key] != config[key]:
            raise ValueError(f'DINO initialization mismatch for {key}')
    if original['phase'] != 'dino-pretrain' or original['epochs'] != DINO_EPOCHS:
        raise ValueError('Expected this study’s completed DINO phase')
    if original.get('arm') != config.get('arm') or original.get('calibration_sha256') != config.get('calibration_sha256'):
        raise ValueError('Pretraining treatment differs from downstream treatment')
    backbone.load_state_dict(parent['model'], strict=True)


def validate(model, dataset, manifest, device, *, teacher, args, stop_requested, progress, depth_teacher=None):
    """Use one set of weights on uneven shards; pool confusion counts before IoU."""
    model.eval()
    model.backbone.student.rand_flip = False
    for buffer in model.buffers():
        dist.broadcast(buffer, src=0)
    selected = manifest['val']['dataset_indices']
    indices = validation_shard(selected, dist.get_rank(), dist.get_world_size())
    loader = iter(DataLoader(IndexedSubset(dataset, indices), batch_size=1, num_workers=0,
                             generator=torch.Generator().manual_seed(SEED)))
    keys = ('loss', 'image', 'bev') if teacher is not None else ('tp', 'fp', 'fn', 'tn')
    if depth_teacher is not None:
        keys += ('metric_depth_bev',)
    sums = torch.zeros(len(keys) + 1, dtype=torch.float64, device=device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for step in range(math.ceil(len(selected)/dist.get_world_size())):
            if step % 25 == 0 and stop_requested():
                return None
            if step < len(indices):
                _, batch = next(loader)
                if teacher is not None:
                    loss, parts, _ = metric_pretraining_loss(batch, model, teacher, depth_teacher, args, device)
                    sums[:-1] += torch.stack([loss] + [parts[k] for k in keys[1:]])
                else:
                    output, _, _ = model(prepare_bevcar_inputs(batch, device, getattr(args, 'rms_mode', None)))
                    labels = labels_from_batch(batch, device)
                    if torch.isfinite(output).all():
                        counts = official_counts(output, labels['segmentation'], labels['valid'])
                        sums[:-1] += sums.new_tensor([counts[key] for key in keys])
                    else:
                        sums[0] = float('nan')
                sums[-1] += 1
            if dist.get_rank() == 0 and step % 100 == 0:
                print(f'VALIDATING update={progress["update"]} samples={step*dist.get_world_size()}/{VAL_SAMPLES}', flush=True)
    dist.all_reduce(sums)
    if int(sums[-1]) != VAL_SAMPLES or not torch.isfinite(sums).all():
        raise RuntimeError('Validation coverage or finiteness check failed')
    if teacher is not None:
        result = dict(losses=dict(zip(keys, (sums[:-1]/VAL_SAMPLES).tolist())))
    else:
        result = metrics_from_counts(dict(zip(keys, map(int, sums[:-1].tolist()))))
    return dict(result, samples=VAL_SAMPLES, update=progress['update'], samples_seen=progress['samples_seen'])


def publish_training_config(root, config, resume):
    """Only rank zero admits a new run. All ranks receive the same decision."""
    def publish():
        target = root/'config.json'
        if resume:
            # The caller has already strictly restored the checkpoint/config.
            atomic_json_write(config, target)
            return
        if (root/'checkpoints/latest.pt').exists():
            raise FileExistsError('Run already exists; resume explicitly')
        # Publish a complete file exclusively, including across independent launches.
        with tempfile.NamedTemporaryFile(mode='w', dir=root, prefix='.start-') as staged:
            json.dump(config, staged, indent=2, allow_nan=False)
            staged.write('\n')
            staged.flush()
            try:
                os.link(staged.name, target)
            except FileExistsError:
                raise FileExistsError('Run already exists; resume explicitly') from None
    rank_zero_call(publish)


def run(args, device):
    rank = dist.get_rank()
    root = args.run_dir
    root.mkdir(parents=True, exist_ok=True)
    train_dino = args.phase == 'dino-pretrain'
    world = dist.get_world_size()
    train_batch = world if train_dino else GT_BATCH
    accumulation = train_batch // world
    dino_updates_per_epoch = TRAIN_SAMPLES // world
    total_updates = DINO_EPOCHS*dino_updates_per_epoch if train_dino else GT_UPDATES
    manifest = json.loads(args.manifest.read_text())
    validate_scaling_manifest(manifest)
    if manifest['seed'] != SEED:
        raise ValueError('Unexpected full-data split seed')
    backbone = build_metric_model(device, SEED, args.bevcar_source)
    if args.arm:
        backbone.controlled_projection = args.projection
        fcn = backbone.student.bevcar_encoder.svfe.vfe_1.fcn
        fcn.linear = torch.nn.Linear(11, fcn.linear.out_features).to(device)
        # Keep identical initial parameters in all six arms.
    initial_sha = initialize_imagenet(backbone, args.imagenet_weights, args.imagenet_sha256)
    datasets = load_datasets(args, manifest, 10, resolution=(448, 800))
    for dataset in datasets:
        dataset.data_aug_conf['checkpoint_era_resize'] = True
    if not train_dino:
        datasets[0].data_aug_conf.update(resize_lim=[.8, 1.2], crop_offset=89)
        datasets[0].do_shuffle_cams = True
    subset = SeededEpochDataset(IndexedSubset(datasets[0], manifest['scales']['full']['dataset_indices']), SEED)
    sampler = AcknowledgedDistributedSampler(subset, SEED, rank, world)
    config = dict(phase=args.phase, mode='pretrain' if train_dino else 'finetune',
                  source_code_commit=code_commit(), imagenet_sha256=args.imagenet_sha256,
                  initial_state_sha256=initial_sha, manifest_sha256=manifest['manifest_sha256'],
                  bevcar_sha256=digest_file(args.bevcar_source/'nets/voxelnet.py'),
                  parent_sha256=rank_zero_call(lambda: digest_file(args.parent)) if args.parent else None,
                  epochs=DINO_EPOCHS if train_dino else None, train_samples=TRAIN_SAMPLES, val_samples=VAL_SAMPLES,
                  distributed_training=dict(updates_per_epoch=dino_updates_per_epoch if train_dino else None,
                      ranks=world, per_rank_batch=1, effective_batch=train_batch, accumulation=accumulation),
                  total_updates=total_updates, image_resolution=[448,800], nsweeps=10, velocity='full', seed=SEED,
                  precision='bf16', augmentation='official-style (GT only)', optimizer='AdamW',
                  weight_decay=1e-5 if train_dino else 1e-4, schedule='cosine' if train_dino else 'OneCycle-linear',
                  learning_rate=2e-4 if train_dino else 5e-4)
    depth_teacher = None
    if args.arm:
        config.update(arm=args.arm, rms_mode=args.rms_mode, projection=args.projection,
                      geometry='fp32-pixel-centers', image_weight=.2, bev_weight=.8,
                      pretrain_metric_depth_weight=.05 if args.arm == 'calibrated-depth' else 0.)
        if args.arm == 'calibrated-depth':
            config['calibration_sha256'] = digest_file(args.calibration_file)
            calibration = json.loads(args.calibration_file.read_text())
            if (calibration['split'] != 'official_train_only' or calibration['fit_scenes'] != 560
                    or calibration['teacher_sha256'] != METRIC_WEIGHT_SHA256):
                raise ValueError('Unexpected depth calibration')
            args.calibration = tuple(torch.tensor(calibration['model'][key], device=device)
                                     for key in ('centers','targets','sigma'))
            if train_dino:
                depth_teacher = load_metric_teacher(args.depth_source, args.depth_weights,
                                                    METRIC_WEIGHT_SHA256, device)
    if args.parent:
        load_parent(backbone, args.parent, config)
    reset_seeds(SEED + rank)
    if train_dino:
        configure_metric_pretraining(backbone)
        plain = MetricPretrainingForward(backbone, depth_teacher is not None)
        teacher = load_teacher('dinov2_vits14', device)
        if teacher.training or any(p.requires_grad for p in teacher.parameters()):
            raise RuntimeError('DINO must stay frozen')
        config['dino_sha256'] = rank_zero_call(lambda: digest_file(
            ROOT/'.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth'))
    else:
        configure(backbone, 'finetune')
        plain = SupervisedForward(backbone).to(device)
        teacher = None
    model = DistributedDataParallel(plain, device_ids=[device.index], find_unused_parameters=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = (None if train_dino else torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=5e-4, total_steps=GT_UPDATES+100, pct_start=.05,
        cycle_momentum=False, anneal_strategy='linear'))
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    checkpoint = root/'checkpoints/latest.pt'
    progress = dict(epoch=0, update=0, samples_seen=0, training_seconds=0., validations={}, latest={})
    if args.resume:
        progress = load_ddp_checkpoint(checkpoint, model=backbone, optimizer=optimizer, scaler=scaler,
                                       sampler=sampler, config=config, device=device)
        if scheduler is not None:
            scheduler.load_state_dict(progress['scheduler'])

    def save():
        progress.update(epoch=sampler.epoch, scheduler=scheduler.state_dict() if scheduler else None)
        save_ddp_checkpoint(checkpoint, model=backbone, optimizer=optimizer, scaler=scaler,
                            sampler=sampler, progress=progress, config=config, device=device)

    def stop_requested():
        return any_rank(rank == 0 and (root/'REQUEST_CHECKPOINT').exists(), device)

    def finish_validation():
        at_end = progress['update'] == total_updates
        key = 'final' if at_end and sampler.position else str(sampler.epoch)
        if (sampler.epoch == 0 and not at_end) or key in progress['validations']:
            return True
        row = validate(plain, datasets[1], manifest, device, teacher=teacher, args=args,
                       stop_requested=stop_requested, progress=progress, depth_teacher=depth_teacher)
        if row is None:
            return False
        progress['validations'][key] = row
        save()

        def record():
            target = root/f'checkpoints/update{progress["update"]:07d}.pt'
            if args.arm:
                metric = 'vehicle_iou' if teacher is None else 'loss'
                def score(entry):
                    return entry[metric] if teacher is None else -entry['losses'][metric]
                if score(row) >= max(score(v) for v in progress['validations'].values()):
                    best = root/'checkpoints/best.pt'
                    tmp = best.with_suffix('.tmp')
                    tmp.unlink(missing_ok=True)
                    os.link(checkpoint, tmp)
                    tmp.replace(best)
            if (not args.arm or at_end) and not target.exists():
                os.link(checkpoint, target)
            atomic_json_write(row, root/f'validation/{key}.json')
            print('VALIDATION '+json.dumps(dict(epoch=key, **row)), flush=True)
        rank_zero_call(record)
        return True

    publish_training_config(root, config, args.resume)
    if not args.resume:
        save()
    batches = stream_batches(subset, sampler, rank)
    validated = finish_validation()
    while validated and progress['update'] < total_updates and not stop_requested():
        started = time.monotonic()
        model.train()
        backbone.student.rand_flip = not train_dino
        if train_dino:
            backbone.student.decoder.eval()
            optimizer.param_groups[0]['lr'] = learning_rate_at_step(
                2e-4, progress['update'], total_updates, dino_updates_per_epoch, .1)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        prior_epoch = sampler.epoch
        for micro_step in range(accumulation):
            batch = next(batches)
            sync = nullcontext() if micro_step + 1 == accumulation else model.no_sync()
            with sync:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    if train_dino:
                        loss, parts, _ = metric_pretraining_loss(batch, model, teacher, depth_teacher, args, device)
                    else:
                        loss = model(prepare_bevcar_inputs(batch, device, getattr(args, 'rms_mode', None)), labels_from_batch(batch, device))
                    # Match the scale of the five summed means over batches of eight.
                    scaled = loss if train_dino else loss * (world/8)
                if any_rank(not torch.isfinite(loss), device):
                    raise RuntimeError('Non-finite training loss')
                scaled.backward()
            losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(parameters, 5.)
        if any_rank(not torch.isfinite(norm), device):
            raise RuntimeError('Non-finite gradient norm')
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        progress['update'] += 1
        progress['samples_seen'] += train_batch
        progress['training_seconds'] += time.monotonic()-started
        scalars = dict(loss=torch.stack(losses).mean(), gradient_norm=norm)
        if train_dino and args.arm:
            scalars.update(parts)  # Pretraining uses one microbatch per rank.
        progress['latest'] = mean_scalars(scalars, device)
        if args.arm and args.stop_after_updates and progress['update'] == args.stop_after_updates:
            # Compare actual trainable tensors after DDP reduction and optimizer.step.
            # Exclude buffers: per-rank BatchNorm running statistics may differ.
            import hashlib
            digest = hashlib.sha256()
            for parameter in parameters:
                digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
            states = [None] * world
            dist.all_gather_object(states, digest.hexdigest())
            if len(set(states)) != 1:
                raise RuntimeError('DDP parameters differ between ranks')
            progress['pilot_parameter_sha256'] = states[0]
        interval = 25 if train_dino else 5
        if progress['update'] % interval == 0 and rank == 0:
            print('TRAIN '+json.dumps(dict(update=progress['update'], samples_seen=progress['samples_seen'],
                epoch=progress['samples_seen']/TRAIN_SAMPLES, learning_rate=optimizer.param_groups[0]['lr'],
                samples_per_second=progress['samples_seen']/progress['training_seconds'], **progress['latest'])),
                flush=True)
        if progress['update'] % (250 if train_dino else 50) == 0:
            save()
        if sampler.epoch != prior_epoch or progress['update'] == total_updates:
            save()
            validated = finish_validation()
        if args.stop_after_updates and progress['update'] >= args.stop_after_updates:
            break
    save()
    complete = progress['update'] == total_updates and validated
    status = 'complete' if complete else 'partial'
    rank_zero_call(lambda: atomic_json_write(
        dict(status=status, config=config, progress=progress), root/'summary.json'))


def main():
    args = parse_args()
    ranks = int(os.environ['LOCAL_WORLD_SIZE'])
    rank = int(os.environ['LOCAL_RANK'])
    if (ranks not in ((2, 5) if args.arm else (WORLD_SIZE,))
            or torch.cuda.device_count() != ranks):
        raise RuntimeError('Unexpected rank count or visible GPU allocation')
    torch.cuda.set_device(rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 GPU support is required')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = not bool(args.arm)
    torch.backends.cudnn.allow_tf32 = True
    dist.init_process_group('nccl')
    try:
        run(args, torch.device('cuda', rank))
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
