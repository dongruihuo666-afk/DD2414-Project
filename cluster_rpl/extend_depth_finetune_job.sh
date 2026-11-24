#!/usr/bin/env bash
set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Slurm allocation required' >&2; exit 2; }
settings="$1"
shift
bootstrap="${BOOTSTRAP_PYTHON:-/Midgard/home/hongen/miniforge3/bin/python}"
prefix="$("$bootstrap" -c 'import json,sys; print(json.load(open(sys.argv[1]))["env_prefix"])' "$settings")"
exec "$prefix/bin/python" -u cluster_rpl/extend_depth_finetune.py "$@" --settings "$settings"
