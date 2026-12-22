#!/usr/bin/env bash
# Run a single solver process, retaining a distinct log for each continuation.
set -euo pipefail
if [[ $# -lt 3 ]]; then
    echo "usage: run_resumable.sh CHECKPOINT RUN_DIR DMRG_EXEC [solver arguments...]" >&2
    exit 2
fi
checkpoint=$1; run=$2; solver=$3; shift 3
mkdir -p "$(dirname "$checkpoint")" "$run"
exec 9>"$checkpoint.lock"
flock -n 9 || { echo "checkpoint is already in use: $checkpoint" >&2; exit 1; }
attempt=$(mktemp -d "$run/attempt.XXXXXXXX")
args=()
resume=0
if [[ -f "$checkpoint" ]]; then resume=1; fi
while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint|--resume) echo "checkpoint path is supplied by the wrapper" >&2; exit 2 ;;
        --import-mps)
            [[ $# -ge 2 ]] || exit 2
            if [[ "$resume" == 0 ]]; then args+=("$1" "$2"); fi
            shift 2 ;;
        *) args+=("$1"); shift ;;
    esac
done
cmd=("$solver" "${args[@]}" --checkpoint "$checkpoint")
if [[ "$resume" == 1 ]]; then cmd+=(--resume "$checkpoint"); fi
printf '%q ' "${cmd[@]}" > "$attempt/run.command"
printf '\n' >> "$attempt/run.command"
date -Is > "$attempt/start"
"${cmd[@]}" > "$attempt/result.jsonl" 2> "$attempt/progress.log" &
child=$!
forwarded=0
trap 'forwarded=1; kill -USR1 "$child" 2>/dev/null || true' USR1 TERM INT
set +e
while :; do
    forwarded=0
    wait "$child"
    status=$?
    if [[ "$status" -le 128 || "$forwarded" == 0 ]]; then break; fi
done
set -e
date -Is > "$attempt/end"
printf '%s\n' "$status" > "$attempt/exit-status"
if [[ "$status" == 75 && "${DMRG_REQUEUE:-0}" == 1 && -n "${SLURM_JOB_ID:-}" ]]; then
    [[ -s "$checkpoint" ]] || { echo "stopped without a usable checkpoint" >&2; exit 1; }
    flock -u 9
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
exit "$status"
