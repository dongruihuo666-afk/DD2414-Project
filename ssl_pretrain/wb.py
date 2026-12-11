"""Optional Weights & Biases logging. Never fails a job: if wandb is missing,
disabled or unreachable, everything still logs to TensorBoard / JSON.

Credentials come from the environment (WANDB_API_KEY, WANDB_ENTITY,
WANDB_PROJECT; see jobs/env.sh). sync_tensorboard mirrors every tensorboardX
scalar, so the training scripts need no per-metric wandb calls.
"""
import hashlib
import os

_run = None


def init(name, config=None, group=None, job_type=None, tags=None, sync_tensorboard=True):
    global _run
    if os.environ.get('WANDB_MODE') == 'disabled' or not os.environ.get('WANDB_API_KEY'):
        print('[wandb] disabled (no WANDB_API_KEY)')
        return None
    try:
        import wandb
        run_id = hashlib.md5(name.encode()).hexdigest()[:12]   # stable id -> resumable
        _run = wandb.init(project=os.environ.get('WANDB_PROJECT', 'camera-radar'),
                          entity=os.environ.get('WANDB_ENTITY'), name=name, id=run_id,
                          resume='allow', group=group, job_type=job_type, tags=tags,
                          config=config or {}, sync_tensorboard=sync_tensorboard,
                          dir=os.environ.get('WANDB_DIR'))
        print('[wandb] run', _run.url)
    except Exception as e:  # noqa: BLE001 - logging must never kill training
        print('[wandb] init failed, continuing without it:', repr(e))
        _run = None
    return _run


def log(data, step=None):
    if _run is not None:
        try:
            _run.log(data, step=step)
        except Exception as e:  # noqa: BLE001
            print('[wandb] log failed:', repr(e))


def summary(data):
    if _run is not None:
        try:
            _run.summary.update(data)
        except Exception as e:  # noqa: BLE001
            print('[wandb] summary failed:', repr(e))


def finish():
    global _run
    if _run is not None:
        try:
            _run.finish()
        except Exception:  # noqa: BLE001
            pass
        _run = None
