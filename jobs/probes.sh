#!/bin/bash
#SBATCH -J bevssl_probes
#SBATCH -A berzelius-2026-200
#SBATCH --gpus 8
#SBATCH -t 1-00:00:00
#SBATCH --output /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_probes.out
#SBATCH --error  /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/logs/slurm/%J_probes.err
# Runs one probe per GPU in parallel. Usage:
#   sbatch jobs/probes.sh <list-file>
# where each line of <list-file> is a full set of probe_bev.py arguments.
source /proj/berzelius-2023-364/users/x_macwo/code/DD2414-Project/jobs/env.sh
LIST=$1
# {FT:<jobid>} in a list line -> checkpoint dir written by that finetune.sh job
if grep -q '{FT:' "$LIST"; then
  RESOLVED=logs/slurm/${SLURM_JOB_ID}_list.txt
  cp "$LIST" $RESOLVED
  for id in $(grep -o '{FT:[0-9]*}' "$LIST" | tr -dc '0-9\n' | sort -u); do
    ck=$(cat logs/slurm/${id}_ckpt.txt 2>/dev/null)
    if [ -z "$ck" ]; then echo "no checkpoint for finetune job $id, skipping its probes"
      sed -i "/{FT:$id}/d" $RESOLVED; else sed -i "s|{FT:$id}|$ck|g" $RESOLVED; fi
  done
  LIST=$RESOLVED
fi
NGPU=$(nvidia-smi -L | wc -l)
i=0
while IFS= read -r args || [ -n "$args" ]; do
  [ -z "$args" ] && continue
  case "$args" in \#*) continue;; esac
  gpu=$((i % NGPU))
  echo "[gpu $gpu] probe_bev.py $args"
  CUDA_VISIBLE_DEVICES=$gpu python probe_bev.py --data_dir=$DATA --nworkers=6 $args \
    > logs/slurm/${SLURM_JOB_ID}_probe_$i.log 2>&1 &
  i=$((i + 1))
  if [ $((i % NGPU)) -eq 0 ]; then wait; fi
done < "$LIST"
wait
grep -h '"iou_at_0p5"\|"best_iou"\|"out"' logs/slurm/${SLURM_JOB_ID}_probe_*.log | head -100
# fail loudly if any probe did not write its result file
missing=0
while IFS= read -r args || [ -n "$args" ]; do
  [ -z "$args" ] && continue
  case "$args" in \#*) continue;; esac
  out=$(echo "$args" | grep -o -- '--out=[^ ]*' | cut -d= -f2)
  [ -n "$out" ] && [ ! -s "$out" ] && { echo "MISSING $out"; missing=$((missing + 1)); }
done < "$LIST"
[ $missing -gt 0 ] && { echo "PROBES_FAILED ($missing missing)"; exit 1; }
echo PROBES_DONE
