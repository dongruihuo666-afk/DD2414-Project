"""Submit independent RPL ablations, resume bounded Slurm segments and publish results."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess

from imagenet_gt_study import ROOT, audit, launch, read, read_summary, write


# Node-local data and checkpoints require pinning the whole life of each arm.
ARMS = {
    'matched-rms': ('isengard', 2), 'unweighted-rms': ('isengard', 2),
    'zero-rms': ('eowyn', 2), 'shuffled-rms': ('eowyn', 2),
    'double-dino': ('eowyn', 5), 'calibrated-depth': ('eowyn', 5),
}
PAIRS = [
    ('Matched versus zero RMS', 'matched-rms', 'zero-rms'),
    ('Matched versus shuffled RMS', 'matched-rms', 'shuffled-rms'),
    ('Probability versus unweighted lift', 'matched-rms', 'unweighted-rms'),
    ('Calibrated depth versus double DINO', 'calibrated-depth', 'double-dino'),
]
OFFICIAL_IOU = .55812030017506  # Coverage: 6,016 frames in the official reproduction.
METRICS = ('vehicle_iou', 'precision', 'recall', 'f1', 'tp', 'fp', 'fn', 'tn')


def setup(path):
    if path.exists():
        return read(path)
    project = Path.home()/'projects/DD2414-Project'
    assets = project/'.cache'
    cfg = dict(commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               evidence=str(path.parent), data_root='/local_storage/users/hongen/datasets/nuscenes',
               run_root='/local_storage/users/hongen/dd2414_runs/'+path.parent.name,
               env_prefix=str(Path.home()/'miniforge3/envs/dd2414'), bevcar_source=str(assets/'BEVCar'),
               imagenet_weights=str(assets/'imagenet-gt-20261129/resnet101-63fe2227.pth'),
               depth_source=str(assets/'Depth-Anything-V2'),
               depth_weights=str(assets/'depth_anything_v2_metric_vkitti_vits.pth'))
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, cfg)
    return cfg


def submit(path, cfg, arm, phase, segment=1, parents=()):
    evidence = path.parent
    if phase == 'audit':
        node, gpus = arm, 0
    else:
        node, gpus = ARMS[arm]
    key = f'{arm}-{phase}-{segment}'
    ledger = evidence/'jobs.json'
    with (evidence/'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = read(ledger) if ledger.exists() else {}
        if key in jobs:
            return jobs[key]
        payload = [str(Path(cfg['env_prefix'])/'bin/python'), '-u', str(Path(__file__).resolve()),
                   'run', str(path), arm, phase, str(segment)]
        command = ['sbatch', '--parsable', '--partition=pdebug', '--nodes=1', '--ntasks=1',
                   '--job-name=bev-'+key, '--nodelist='+node, '--chdir='+str(ROOT),
                   '--output='+str(evidence/'%x-%j.log'), '--time='+('47:00:00' if gpus else '02:00:00'),
                   '--cpus-per-task='+str(12 if gpus==5 else 8 if gpus else 2),
                   '--mem='+('110G' if gpus==5 else '64G' if gpus else '16G')]
        if gpus:
            command += ['--gres=gpu:'+str(gpus), '--signal=B:USR1@900']
        if parents:
            if not all(str(job).isdigit() for job in parents):
                raise ValueError('Invalid dependency')
            command += ['--dependency=afterok:'+':'.join(map(str, parents)), '--kill-on-invalid-dep=yes']
        env = {k:v for k,v in os.environ.items() if not k.startswith(('SLURM_', 'SBATCH_'))}
        env['LD_LIBRARY_PATH'] = '/usr/local/lib:/usr/local/lib/slurm:'+env.get('LD_LIBRARY_PATH', '')
        job = subprocess.check_output(command+['--wrap', 'exec '+shlex.join(payload)],
                                      env=env, text=True, timeout=60).strip().split(';')[0]
        if not job.isdigit():
            raise ValueError('Invalid sbatch response: '+job)
        jobs[key] = job
        write(ledger, jobs)
        print(f'{key}: {job}', flush=True)
        return job


def report(evidence):
    with (evidence/'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        results, comparisons = {}, {}
        lines = ['# RPL radar, projection and depth study', '',
                 'Full official validation split, 6,019 samples. One seed. Scores below are percentages.', '',
                 '| Arm | Status | Update | Final IoU | Best IoU | Precision | Recall | F1 |',
                 '|---|---|---:|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            phase = 'dino-gt' if arm in ('double-dino', 'calibrated-depth') else 'gt-only'
            record = evidence/f'{arm}-{phase}.json'
            if not record.exists():
                lines.append(f'| {arm} | awaiting downstream result | | | | | | |')
                continue
            data = read(record)
            progress = data['progress']
            result = dict(status=data['status'], update=progress['update'], config=data['config'])
            if data['status']=='complete':
                vals = progress['validations']
                row = max(vals.values(), key=lambda v:v['update'])
                if row['samples']!=6019 or row['update']!=25000:
                    raise ValueError('Missing complete downstream evaluation')
                result.update(final={k:row[k] for k in METRICS}, best_iou=max(v['vehicle_iou'] for v in vals.values()),
                              delta_official_pp=100*(row['vehicle_iou']-OFFICIAL_IOU))
                measures = [row['vehicle_iou'], result['best_iou'], row['precision'], row['recall'], row['f1']]
                scores = ' | '.join(f'{100*x:.2f}' for x in measures)
                lines.append(f'| {arm} | complete | 25000 | {scores} |')
            else:
                lines.append(f"| {arm} | {data['status']} | {progress['update']} | | | | | |")
            results[arm] = result
        lines += ['', '## Matched contrasts', '']
        for title, a, b in PAIRS:
            if all('final' in results.get(k,{}) for k in (a,b)):
                ra, rb = results[a], results[b]
                for field in ('initial_state_sha256','manifest_sha256','total_updates','distributed_training','source_code_commit'):
                    if ra['config'][field] != rb['config'][field]:
                        raise ValueError('Unmatched contrast: '+field)
                diff = {k:(ra['final'][k]-rb['final'][k])*(100 if k in METRICS[:4] else 1) for k in METRICS}
                comparisons[title] = diff
                lines.append(f"- {title}: {diff['vehicle_iou']:+.2f} IoU points, {diff['precision']:+.2f} precision points, "
                             f"{diff['recall']:+.2f} recall points and {diff['fp']:+d} FP / {diff['fn']:+d} FN cells.")
            else:
                lines.append('- '+title+': awaiting both complete arms.')
        lines += ['', 'Official radar Simple-BEV reference: 55.81% on 6,016 frames. Each matched contrast above uses 6,019 frames.',
                  'One seed per arm. The depth treatment combines train-only LiDAR calibration and uncertainty-weighted pseudo-depth.']
        write(evidence/'analysis.json', dict(arms=results, comparisons=comparisons, official_iou=OFFICIAL_IOU))
        tmp = evidence/'analysis.md.tmp'
        tmp.write_text('\n'.join(lines)+'\n')
        tmp.replace(evidence/'analysis.md')


def run(path, cfg, arm, phase, segment):
    node, gpus = (arm, 0) if phase=='audit' else ARMS[arm]
    commit = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    if not os.environ.get('SLURM_JOB_ID') or socket.gethostname().split('.')[0]!=node or cfg['commit']!=commit:
        raise RuntimeError('Mismatched node, allocation or source')
    evidence = path.parent
    audit_dir = evidence/('audit-'+node)
    if phase=='audit':
        audit_dir.mkdir(exist_ok=True)
        return audit(dict(cfg, evidence=str(audit_dir)))
    if read(audit_dir/'audit.json')['commit']!=commit:
        raise RuntimeError('Missing data audit')
    cfg = dict(cfg, arm=arm, node=node, gpus=gpus)
    directory = Path(cfg['run_root'])/arm/phase
    with (evidence/f'{arm}-{phase}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        prev = read_summary(directory)
        update = prev['progress']['update'] if prev else 0
        # The same formal trajectory supplies two fresh processes and an exact resume.
        for limit in (2, 6, None):
            if limit and update>=limit:
                continue
            summary, timed = launch(cfg, phase, directory, limit=limit)
            p = summary['progress']
            write(evidence/f'{arm}-{phase}.json', summary)
            report(evidence)
            if timed:
                break
            if limit:
                if (p['update'] != limit or p['samples_seen'] != limit*(gpus if phase=='dino-pretrain' else 40)
                        or not math.isfinite(p['latest']['gradient_norm']) or p['latest']['gradient_norm']<=0
                        or not p.get('pilot_parameter_sha256') or (prev and
                        p['pilot_parameter_sha256']==prev['progress'].get('pilot_parameter_sha256'))):
                    raise RuntimeError('DDP synchronization/update/resume check failed')
                seconds = p['training_seconds']-(prev['progress']['training_seconds'] if prev else 0.)
                rate = (p['samples_seen']-(prev['progress']['samples_seen'] if prev else 0))/seconds
                write(evidence/f'{arm}-{phase}-pilot{limit}.json', dict(update=limit, samples_per_second=rate,
                      synchronized_parameters_sha256=p['pilot_parameter_sha256'], commit=commit, ranks=gpus))
            update, prev = p['update'], summary
        parent = os.environ['SLURM_JOB_ID']
        if summary['status']=='complete':
            if phase=='dino-pretrain':
                submit(path, cfg, arm, 'dino-gt', parents=[parent])
        elif timed:
            if segment>=64:
                raise RuntimeError('Exceeded 64 Slurm segments for this phase')
            submit(path, cfg, arm, phase, segment+1, [parent])
        else:
            raise RuntimeError('Unexpected partial training')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['submit','run','report'])
    parser.add_argument('settings', type=Path)
    parser.add_argument('arm', nargs='?')
    parser.add_argument('phase', nargs='?')
    parser.add_argument('segment', type=int, nargs='?', default=1)
    args = parser.parse_args()
    path = args.settings.resolve()
    if args.action=='report':
        return report(path.parent)
    if args.action=='run':
        return run(path, read(path), args.arm, args.phase, args.segment)
    cfg = setup(path)
    audits = {node:submit(path, cfg, node,'audit') for node in sorted({node for node,_ in ARMS.values()})}
    for arm, (node, _) in ARMS.items():
        phase = 'dino-pretrain' if arm in ('double-dino','calibrated-depth') else 'gt-only'
        submit(path, cfg, arm, phase, parents=[audits[node]])
    report(path.parent)


if __name__=='__main__':
    main()
