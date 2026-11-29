#!/usr/bin/env bash
set -euo pipefail
settings="$1"
phase="$2"
segment="$3"
python="/Midgard/home/hongen/miniforge3/envs/dd2414/bin/python"
exec "$python" -u cluster_rpl/imagenet_gt_study.py "$phase" --settings "$settings" --segment "$segment"
