#!/usr/bin/env python3
"""Submit and run the two-arm ImageNet/nuScenes study on RPL."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PHASES = ('audit', 'pilot', 'gt-only', 'dino-pretrain', 'dino-gt')
MAX_SEGMENTS_PER_PHASE = 16
IMAGENET_SHA256 = '63fe2227b86e8f1f2063f43a75c84d195911b6a0eace650907dd3dc62dd49a0a'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_name(f'.{path.name}-{os.getpid()}')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def enqueue(settings, config, phase, parent=None, segment=1):
    evidence = Path(config['evidence'])
    label = f'dd2414-imagenet-{phase}-{segment}'
    duration = '02:00:00' if phase in ('audit', 'pilot') else '47:00:00'
    arguments = ['sbatch', '--parsable', '--partition=pdebug', '--nodes=1', '--ntasks=1',
                 '--nodelist='+config['node'], '--chdir='+str(ROOT),
                 '--job-name='+label, '--time='+duration, '--output='+str(evidence/'%x-%j.log'),
                 '--cpus-per-task=2' if phase == 'audit' else '--cpus-per-task=8',
                 '--mem=12G' if phase == 'audit' else '--mem=64G']
    if phase != 'audit':
        arguments += ['--gres=gpu:2', '--signal=B:USR1@900']
    if parent is not None:
        if not str(parent).isdigit():
            raise ValueError('Slurm dependencies must be numeric job IDs')
        arguments.append(f'--dependency=afterok:{parent}')
    arguments += [str(ROOT/'cluster_rpl/imagenet_gt_job.sh'), str(settings), phase, str(segment)]
    environment = {k:v for k,v in os.environ.items() if not k.startswith(('SLURM_', 'SBATCH_'))}
    libraries = ['/usr/local/lib', '/usr/local/lib/slurm']
    if environment.get('LD_LIBRARY_PATH'):
        libraries.append(environment['LD_LIBRARY_PATH'])
    environment['LD_LIBRARY_PATH'] = ':'.join(libraries)
    job = subprocess.check_output(arguments, env=environment, text=True, timeout=30).strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError(f'Unexpected sbatch output: {job}')
    with (evidence/'jobs.tsv').open('a') as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.write(f'{phase}\t{segment}\t{job}\t{parent or ""}\n')
    print(f'SUBMITTED {phase} segment={segment} job={job} dependency={parent}', flush=True)
    return job


def audit(config):
    from audit_random_depth import audit_membership
    from check_assets import sensor_files, tree_digest
    from control import digest

    root = Path(config['data_root'])
    membership = audit_membership(root)
    counts = sensor_files(root, read(root/'v1.0-trainval/sample_data.json'))
    if counts['referenced'] != 2631083 or any(counts[key] for key in ('missing', 'empty', 'unsafe')):
        raise ValueError(f'Incomplete full dataset: {counts}')
    if any(not (root/row['filename']).is_file() for row in read(root/'v1.0-trainval/map.json')):
        raise ValueError('Dataset map file missing')
    expected = read(ROOT/'cluster_rpl/assets.json')
    hub = ROOT/'.cache/torch/hub'
    assets = dict(imagenet_sha256=digest(config['imagenet_weights']),
                  bevcar_voxelnet_sha256=digest(Path(config['bevcar_source'])/'nets/voxelnet.py'),
                  dino_weight_sha256=digest(hub/'checkpoints/dinov2_vits14_pretrain.pth'),
                  dino_python_tree_sha256=tree_digest(hub/'facebookresearch_dinov2_main'))
    if assets.pop('imagenet_sha256') != IMAGENET_SHA256 or any(expected[k] != v for k,v in assets.items()):
        raise ValueError('Required ImageNet, DINO or BEVCar hashes changed')
    write(Path(config['evidence'])/'audit.json', dict(commit=config['commit'], counts=counts,
          membership=membership, imagenet_sha256=IMAGENET_SHA256, **assets))
    print('FULL_DATA_AUDIT_PASSED', flush=True)


def read_summary(directory):
    path = directory/'summary.json'
    return read(path) if path.exists() else None


def launch(config, phase, directory, *, limit=None):
    directory.mkdir(parents=True, exist_ok=True)
    previous = read_summary(directory)
    if previous is not None and previous['status'] == 'complete':
        return previous, False
    marker = directory/'REQUEST_CHECKPOINT'
    marker.unlink(missing_ok=True)
    timed_stop = False

    def stop(signum, _frame):
        nonlocal timed_stop
        timed_stop |= signum == signal.SIGUSR1
        marker.touch()

    arguments = [str(Path(config['env_prefix'])/'bin/python'), '-m', 'torch.distributed.run',
                 '--standalone', '--nnodes=1', '--nproc-per-node='+str(config.get('gpus', 2)),
                 str(ROOT/'scripts/train_imagenet_gt_ddp.py'), phase,
                 '--data-root', config['data_root'], '--bevcar-source', config['bevcar_source'],
                 '--manifest', str(ROOT/'configs/radar_scaling_manifest_seed125.json'),
                 '--imagenet-weights', config['imagenet_weights'], '--imagenet-sha256', IMAGENET_SHA256,
                 '--run-dir', str(directory)]
    if config.get('arm'):
        arguments += ['--arm', config['arm']]
        if config['arm'] == 'calibrated-depth':
            arguments += ['--calibration-file', str(ROOT/'configs/train_lidar_depth_calibration.json'),
                          '--depth-source', config['depth_source'], '--depth-weights', config['depth_weights']]
    if phase == 'dino-gt':
        arguments += ['--parent', str(directory.parent/'dino-pretrain/checkpoints/latest.pt')]
    if (directory/'checkpoints/latest.pt').exists():
        arguments.append('--resume')
    if limit is not None:
        arguments += ['--stop-after-updates', str(limit)]
    handlers = {sig:signal.signal(sig, stop) for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
    env = dict(os.environ, TORCH_HOME=str(ROOT/'.cache/torch'), PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    try:
        subprocess.run(arguments, cwd=ROOT, env=env, check=True)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    result = read_summary(directory)
    if result is None or result['config']['phase'] != phase or result['config']['source_code_commit'] != config['commit']:
        raise RuntimeError('Expected a committed summary for the pinned study')
    return result, timed_stop


def pilot(config, output):
    from math import isfinite
    import torch

    results = {}
    for phase in ('gt-only', 'dino-pretrain'):
        directory = output/'pilot'/phase
        if directory.exists():
            raise FileExistsError('Pilot output exists; use fresh output for another admission')
        for steps in (2, 3):
            result, _ = launch(config, phase, directory, limit=steps)
            progress = result['progress']
            if (result['status'] != 'partial' or progress['update'] != steps
                    or progress['samples_seen'] != steps*(40 if phase == 'gt-only' else 2)
                    or not isfinite(progress['latest']['gradient_norm']) or progress['latest']['gradient_norm'] <= 0):
                raise RuntimeError('Pilot did not complete the expected real updates and resume')
        checkpoint = torch.load(directory/'checkpoints/latest.pt', map_location='cpu', weights_only=False)
        if not any(int(state['step']) == 3 for state in checkpoint['optimizer']['state'].values()):
            raise RuntimeError('AdamW did not advance through resume')
        results[phase] = dict(initial_state_sha256=result['config']['initial_state_sha256'],
                              training_seconds=result['progress']['training_seconds'],
                              samples=result['progress']['samples_seen'])
        del checkpoint
    if len({entry['initial_state_sha256'] for entry in results.values()}) != 1:
        raise RuntimeError('The two arms did not start from identical model weights')
    write(Path(config['evidence'])/'pilot.json', dict(commit=config['commit'], results=results))
    print('CUDA_FINITE_UPDATES_AND_RESUME_PASSED', flush=True)


def run_job(settings, config, phase, segment):
    if not os.environ.get('SLURM_JOB_ID') or socket.gethostname().split('.')[0] != config['node']:
        raise RuntimeError('Training or audit requires a Slurm job on the configured data node')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if commit != config['commit']:
        raise RuntimeError('Deployment does not match pinned settings')
    if phase == 'audit':
        return audit(config)
    evidence = Path(config['evidence'])
    if read(evidence/'audit.json')['commit'] != commit:
        raise RuntimeError('Missing matching full-data audit')
    output = Path(config['run_root'])
    if phase == 'pilot':
        return pilot(config, output)
    admission = read(evidence/'pilot.json')
    if admission['commit'] != commit:
        raise RuntimeError('Missing matching two-GPU training and resume pilot')
    with (evidence/f'{phase}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = output/phase
        previous = read_summary(directory)
        if previous is not None and previous['status'] == 'complete':
            raise RuntimeError('Phase already complete')
        start_update = previous['progress']['update'] if previous else 0
        result, timed_stop = launch(config, phase, directory)
        if result['config']['initial_state_sha256'] != admission['results']['gt-only']['initial_state_sha256']:
            raise RuntimeError('Formal run does not match pilot initialization')
        write(evidence/f'{phase}-summary.json', result)
        parent = os.environ['SLURM_JOB_ID']
        if result['status'] == 'complete':
            if phase == 'dino-pretrain':
                enqueue(settings, config, 'dino-gt', parent)
        else:
            progress = result['progress']
            if not timed_stop or progress['update'] < start_update or segment >= MAX_SEGMENTS_PER_PHASE:
                raise RuntimeError('Partial phase has a checkpoint and requires inspection')
            enqueue(settings, config, phase, parent, segment+1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('submit', *PHASES))
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--after-transfer')
    parser.add_argument('--segment', type=int, default=1)
    args = parser.parse_args()
    settings = args.settings.resolve()
    config = read(settings)
    if args.phase != 'submit':
        return run_job(settings, config, args.phase, args.segment)
    evidence = Path(config['evidence'])
    with (evidence/'jobs.tsv').open('x') as ledger:
        ledger.write('phase\tsegment\tjob\tafterok\n')
    audited = enqueue(settings, config, 'audit', args.after_transfer)
    admitted = enqueue(settings, config, 'pilot', audited)
    enqueue(settings, config, 'gt-only', admitted)
    enqueue(settings, config, 'dino-pretrain', admitted)


if __name__ == '__main__':
    main()
