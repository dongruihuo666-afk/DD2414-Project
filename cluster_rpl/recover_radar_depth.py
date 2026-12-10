"""Recover the three December startup failures and reconcile their Slurm continuations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime, timezone

from imagenet_gt_study import ROOT, read, write
from radar_depth_study import ORIGINAL_COMMIT, RESTART_ARMS, report, submit

FIXED_TRAINER_SHA = '044484ca244d556ea9a54253150b2e691247b25199819be30fc217c8166a61b7'
TRANSIENT = {'NODE_FAIL', 'BOOT_FAIL', 'PREEMPTED', 'TIMEOUT'}


def accounting(ids):
    if not ids:
        return {}
    if not all(str(job).isdigit() for job in ids):
        raise ValueError('Invalid Slurm job ID')
    output = subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(ids),
        '-o','JobIDRaw,State,ExitCode'],text=True,timeout=30)
    states = {}
    for line in output.splitlines():
        job,state,code = line.strip().split('|')[:3]
        states[job] = {'state': state.split()[0].rstrip('+'), 'exit':code}
    return states


def git(*args):
    return subprocess.check_output(['git', *args],cwd=ROOT,text=True).strip()


def enroll(reference, path):
    old = read(reference)
    if reference.parent == path.parent or old['commit'] != ORIGINAL_COMMIT:
        raise ValueError('Recovery requires a separate directory and the original deployment')
    changes = set(git('diff','--name-only',ORIGINAL_COMMIT,'HEAD').splitlines())
    allowed = {'scripts/train_imagenet_gt_ddp.py','cluster_rpl/radar_depth_study.py',
               'cluster_rpl/recover_radar_depth.py','PROJECT_HANDOFF.md','cluster_rpl/mirror_radar_depth.py'}
    if any(f not in allowed and not f.startswith('tests/unit/') for f in changes):
        raise ValueError('Recovery differs outside the reviewed startup/reporting change')
    if hashlib.sha256((ROOT/'scripts/train_imagenet_gt_ddp.py').read_bytes()).hexdigest()!=FIXED_TRAINER_SHA:
        raise ValueError('Unexpected trainer contents')
    cfg = dict(old, commit=git('rev-parse','HEAD'), reference_evidence=str(reference.parent),
               evidence=str(path.parent), run_root=str(Path(old['run_root']).parent/path.parent.name))
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and read(path)!=cfg:
        raise ValueError('Existing recovery settings differ')
    plan = {arm:('gt-only' if arm=='unweighted-rms' else 'dino-pretrain') for arm in RESTART_ARMS}
    ledger = read(reference.parent/'jobs.json')
    old_ids = [ledger[f'{arm}-{phase}-1'] for arm,phase in plan.items()]
    state = accounting(old_ids)
    for (arm,phase),job in zip(plan.items(),old_ids):
        log = reference.parent/f'bev-{arm}-{phase}-1-{job}.log'
        if state.get(job,{}).get('state')!='FAILED' or 'FileExistsError: Run already exists' not in log.read_text():
            raise ValueError('Missing confirmed startup failure for '+arm)
        if any(k.startswith(f'{arm}-{phase}-') and k!=f'{arm}-{phase}-1' for k in ledger):
            raise ValueError('The original ledger already contains a recovery for '+arm)
    write(path,cfg)
    audited = submit(path,cfg,'eowyn','audit')
    for arm,phase in plan.items():
        submit(path,cfg,arm,phase,parents=[audited])
    report(path.parent)


def latest_segments(jobs):
    last = {}
    for key,job in jobs.items():
        phase,number = key.rsplit('-',1)
        if phase not in last or int(number)>last[phase][0]:
            last[phase] = (int(number),job)
    return last


def tail_progress(path):
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-32768))
        lines=stream.read().decode(errors='replace').splitlines()
    for line in reversed(lines):
        if line.startswith(('TRAIN ', 'VALIDAT', 'FULL_DATA_AUDIT', 'SUBMITTED ', 'Traceback')) or 'Error:' in line:
            return line[:1200]
    return None


def watch(path):
    cfg = read(path)
    evidence = path.parent
    reference = Path(cfg['reference_evidence'])
    original = read(reference/'jobs.json')
    jobs = read(evidence/'jobs.json')
    original_latest = latest_segments(original)
    restored_latest = latest_segments(jobs)
    prior = reference.parent/'imagenet-gt-20261129/recovery-ddp-20261130'
    prior_ledger = prior/'jobs.tsv'
    prior_job = None
    if prior_ledger.is_file():
        for line in prior_ledger.read_text().splitlines():
            fields = line.split('\t')
            if fields[0] == 'dino-gt':
                prior_segment, prior_job = fields[1:3]
    ids = set(original.values()) | set(jobs.values())
    if prior_job:
        ids.add(prior_job)
    state = accounting(sorted(ids))
    snapshot = {}
    if prior_job:
        snapshot['previous-dino-gt'] = dict(job=prior_job, **state.get(prior_job,{}),
            last_log=tail_progress(prior/f'dd2414-imagenet-dino-gt-{prior_segment}-{prior_job}.log'))
    for directory, latest in ((reference,original_latest),(evidence,restored_latest)):
        for phase,(segment,job) in latest.items():
            entry = dict(job=job, segment=segment, **state.get(job,{}))
            entry['last_log'] = tail_progress(directory/f'bev-{phase}-{segment}-{job}.log')
            snapshot[phase] = entry
    for arm in RESTART_ARMS:
        phases = ['gt-only'] if arm=='unweighted-rms' else ['dino-pretrain','dino-gt']
        for phase in phases:
            key = f'{arm}-{phase}'
            if key not in restored_latest:
                continue
            segment, job = restored_latest[key]
            row = state.get(job,{})
            # Graceful time-limit segments submit their own dependent job. This
            # fallback covers scheduler interruption without a successful exit.
            if row.get('state') in TRANSIENT and segment < 64:
                submit(path,cfg,arm,phase,segment+1)
            elif row.get('state')=='COMPLETED':
                result=evidence/f'{key}.json'
                if result.is_file() and read(result)['status']=='partial' and segment < 64:
                    submit(path,cfg,arm,phase,segment+1)
                elif phase=='dino-pretrain' and result.is_file() and read(result)['status']=='complete':
                    submit(path,cfg,arm,'dino-gt',parents=[job])
    write(evidence/'reference-jobs.json',original)
    checked_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
    write(evidence/'live.json',dict(checked_at=checked_at, phases=snapshot))
    lines = ['# RPL training status', '', 'Checked at '+checked_at, '',
             '| Phase | Slurm job | State | Latest progress |','|---|---:|---|---|']
    for name,row in snapshot.items():
        progress = (row.get('last_log') or '').replace('|','/')
        if progress.startswith(('TRAIN {','VALIDATION {')):
            try:
                payload=json.loads(progress.split(' ',1)[1])
            except ValueError:
                payload={}
            if 'update' in payload:
                progress=f"Update {payload['update']}"
            if payload.get('vehicle_iou') is not None:
                progress+=f", validation Vehicle IoU {100*payload['vehicle_iou']:.2f}%"
        lines.append(f"| {name} | {row['job']} | {row.get('state','UNKNOWN')} | {progress} |")
    temp=evidence/f'.live-{os.getpid()}.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(evidence/'live.md')
    report(evidence)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['enroll','watch'])
    parser.add_argument('settings',type=Path)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    path=args.settings.resolve()
    if args.action=='enroll':
        if not args.reference:
            parser.error('--reference is required for enrollment')
        enroll(args.reference.resolve(),path)
    else:
        watch(path)


if __name__=='__main__':
    main()
