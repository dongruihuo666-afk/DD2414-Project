#!/usr/bin/env python3
"""Audit, smoke-test, or extend the two archived five-epoch GT runs under Slurm."""

import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

from audit_random_depth import audit_membership, sensor_files
from random_depth_study import ROOT, TREATMENTS, treatment_plan
from control import digest, read, write


PROTOCOL = ROOT / 'results/depth_study_epochs_20261123/provenance.json'
MAX_EPOCHS = 20
STEPS_AFTER_PARENT = 140650


def verify_archive(archive):
    manifest = read(archive / 'backup_manifest.json')
    if manifest['status'] != 'verified':
        raise ValueError('Expected a verified archive')
    expected = read(PROTOCOL)['runs']
    verified = {}
    for arm in TREATMENTS:
        prefix = Path(arm) / 'end_to_end_segmentation'
        original = read(archive / prefix / 'config.json')
        if original != expected[arm]['finetuning_config']:
            raise ValueError(f'{arm}: archived supervised configuration changed')
        for epoch in (4, 5):
            rel = (prefix / f'checkpoints/epoch{epoch:03d}.pt').as_posix()
            actual = digest(archive / rel)
            if actual != manifest['sha256'][rel]:
                raise ValueError(f'Archived checkpoint hash mismatch: {rel}')
            if epoch == 5:
                verified[arm] = dict(path=str(archive / rel), sha256=actual)
    return verified


def audit(config, archive, directory, commit):
    versions = {name: importlib.metadata.version(name).split('+')[0] for name in
                ('torch', 'torchvision', 'numpy', 'Pillow', 'nuscenes-devkit')}
    if sys.version_info[:2] != (3, 10) or versions != dict(torch='2.5.1', torchvision='0.20.1',
            numpy='1.23.5', Pillow='9.4.0', **{'nuscenes-devkit': '1.1.11'}):
        raise ValueError(f'Unexpected RPL environment: {versions}')
    asset_path = Path(config['bevcar_source']) / 'nets/voxelnet.py'
    if digest(asset_path) != read(ROOT / 'cluster_rpl/assets.json')['bevcar_voxelnet_sha256']:
        raise ValueError('BEVCar source hash changed')
    root = Path(config['data_root'])
    membership = audit_membership(root)
    table = root / 'v1.0-trainval/sample_data.json'
    counts = sensor_files(root, read(table))
    if counts['referenced'] != 2631083 or any(counts[key] for key in ('missing', 'empty', 'unsafe')):
        raise ValueError(f'Incomplete sensor data: {counts}')
    if any(not (root / row['filename']).is_file() for row in read(root / 'v1.0-trainval/map.json')):
        raise ValueError('Missing referenced nuScenes map')
    parents = verify_archive(archive)
    write(directory / 'audit.json', dict(commit=commit, node=config['node'], data_root=str(root),
          versions=versions, membership=membership, sensor_files=counts, parents=parents))
    print(f'AUDIT_PASSED {counts}', flush=True)


def trainer_command(config, treatment, directory, parent):
    plan = treatment_plan(config, treatment)
    command = next(task['argv'] for task in plan['downstream'] if task['name'] == 'end_to_end_segmentation')
    for flag in ('--epochs', '--checkpoint', '--run-dir'):
        index = command.index(flag)
        del command[index:index + 2]
    return [*command, '--epochs', str(MAX_EPOCHS), '--early-stop-min-epochs', '10',
            '--early-stop-patience', '4', '--early-stop-min-delta', '0.002', '--finetune-parent', parent['path'],
            '--finetune-parent-sha256', parent['sha256'], '--run-dir', str(directory)]


def train(config, treatment, directory, parent, *, stop_after=None):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.launcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        command = trainer_command(config, treatment, directory, parent)
        summary = directory / 'summary.json'
        checkpoint = directory / 'checkpoints/latest.pt'
        if summary.is_file() and read(summary)['status'] == 'complete':
            print(f'ALREADY_COMPLETE {treatment}', flush=True)
            return read(summary)
        if checkpoint.exists():
            command.append('--resume')
        if stop_after is not None:
            command += ['--stop-after-updates', str(stop_after)]
        environment = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                           OPENBLAS_NUM_THREADS='2', PYTHONUNBUFFERED='1')
        child = None
        timed_stop = False

        def stop(signum, _frame):
            nonlocal timed_stop
            timed_stop |= signum == signal.SIGUSR1
            if child is not None and child.poll() is None:
                child.send_signal(signal.SIGUSR1)

        handlers = {sig: signal.signal(sig, stop) for sig in
                    (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
        try:
            child = subprocess.Popen(command, cwd=ROOT, env=environment)
            code = child.wait()
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        if code:
            raise subprocess.CalledProcessError(code, command)
        result = read(summary)
        if result['status'] == 'partial' and (timed_stop or stop_after is not None) and checkpoint.is_file():
            print(f'CHECKPOINTED {treatment} at update {result["progress"]["update"]}', flush=True)
        elif result['status'] != 'complete':
            raise RuntimeError('Unexpected trainer exit without a complete or planned partial result')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['audit', 'pilot', 'train'])
    parser.add_argument('--settings', type=Path, required=True)
    parser.add_argument('--treatment', choices=TREATMENTS)
    parser.add_argument('--last-segment', action='store_true')
    args = parser.parse_args()
    config = read(args.settings)
    node = config['node']
    if (not os.environ.get('SLURM_JOB_ID') or socket.gethostname().split('.')[0] != node
            or config['workers_per_rank'] != 0):
        raise ValueError('A Slurm allocation on the staged node and the historical worker count are required')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if commit != config['commit']:
        raise ValueError('RPL deployment does not match the audit and submission settings')
    evidence = Path(config['evidence'])
    if args.phase == 'audit':
        return audit(config, Path(config['archive']), evidence, commit)
    audited = read(evidence / 'audit.json')
    if any(audited[key] != config[key] for key in ('commit', 'node', 'data_root')):
        raise ValueError('Use the matching successful dataset and checkpoint audit')
    parents = audited['parents']
    output = Path(config['run_root'])
    if args.phase == 'pilot':
        for arm, parent in parents.items():
            for updates in (2, 3):
                result = train(config, arm, output / 'pilot' / arm, parent,
                               stop_after=STEPS_AFTER_PARENT + updates)
                if (result['status'] != 'partial' or result['progress']['update'] != STEPS_AFTER_PARENT + updates
                        or result['progress']['epoch'] != 5):
                    raise RuntimeError(f'{arm}: pilot training or resume did not reach the requested update')
        write(evidence / 'pilot.json', dict(commit=commit, node=node, updates_after_parent=3))
        return
    if args.treatment is None or read(evidence / 'pilot.json') != dict(commit=commit, node=node, updates_after_parent=3):
        raise ValueError('Formal runs require both matching CUDA update/resume pilots')
    result = train(config, args.treatment, output / args.treatment, parents[args.treatment])
    write(evidence / f'{args.treatment}-summary.json', result)
    if result['status'] != 'complete' and args.last_segment:
        raise RuntimeError('Allocation chain ended at a recoverable checkpoint before convergence or epoch limit')


if __name__ == '__main__':
    main()
