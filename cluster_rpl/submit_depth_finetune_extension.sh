#!/usr/bin/env bash
# Run once on the Slurm login node from the pinned deployment.
set -euo pipefail
settings="$(realpath "$1")"
upload="${2:-}"
bootstrap="${BOOTSTRAP_PYTHON:-/Midgard/home/hongen/miniforge3/bin/python}"
node="$("$bootstrap" -c 'import json,sys; print(json.load(open(sys.argv[1]))["node"])' "$settings")"
evidence="$("$bootstrap" -c 'import json,sys; print(json.load(open(sys.argv[1]))["evidence"])' "$settings")"
mkdir -p "$evidence"
set -o noclobber
: > "$evidence/jobs.tsv"
set +o noclobber
if [[ -n "$upload" ]]; then
    [[ "$upload" =~ ^[0-9]+$ ]]
    printf 'upload\t%s\n' "$upload" >> "$evidence/jobs.tsv"
fi
job_script="$PWD/cluster_rpl/extend_depth_finetune_job.sh"
common=(--parsable --partition=pdebug --nodelist="$node" --nodes=1 --ntasks=1
        --chdir="$PWD" --output="$evidence/%x-%j.log")

submit() {
    local name="$1" parent="$2" cpus="$3" memory="$4" duration="$5"
    shift 5
    local gpu_args=()
    local dependency=()
    if [[ "$1" != audit ]]; then gpu_args=(--gres=gpu:1 --signal=B:USR1@5400); fi
    if [[ -n "$parent" ]]; then dependency=(--dependency="afterok:$parent"); fi
    local response id
    response="$(sbatch "${common[@]}" "${dependency[@]}" "${gpu_args[@]}" --job-name="$name" \
        --cpus-per-task="$cpus" --mem="$memory" --time="$duration" "$job_script" "$settings" "$@")" || return
    id="${response%%;*}"
    [[ "$id" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$name" "$id" >> "$evidence/jobs.tsv"
    printf '%s\n' "$id"
}

audit="$(submit dd2414-extension-audit "$upload" 2 12G 02:00:00 audit)"
pilot="$(submit dd2414-extension-pilot "$audit" 4 32G 03:00:00 pilot)"
for arm in dino-only dino-metric-depth-bev; do
    job="$pilot"
    for segment in 1 2 3; do
        flags=()
        if [[ "$segment" == 3 ]]; then flags=(--last-segment); fi
        job="$(submit "dd2414-extend-$arm-$segment" "$job" 4 32G 47:00:00 \
            train --treatment "$arm" "${flags[@]}")"
    done
done
cat "$evidence/jobs.tsv"
