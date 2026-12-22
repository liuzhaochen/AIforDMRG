#!/usr/bin/env bash
# Exercise the command-line time limit, signal forwarding and resumption.
set -euo pipefail
solver=${1:?usage: restart_cli.sh DMRG_EXEC RUN_DIR}
out=${2:?usage: restart_cli.sh DMRG_EXEC RUN_DIR}
launcher=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/run_resumable.sh
mkdir -p "$out"
common=(hubbard --length 2 --width 3 --periodic 1 --N 6 --mode chargesu2 --twoS 0
        --cap 16 --sweeps 3 --threads 4 --fixed-krylov 5 --stable-sweeps 10 --seed 2026 --diagnostics 0)
set +e
bash "$launcher" "$out/time.restart" "$out/time" "$solver" "${common[@]}" --time-limit-seconds 0.000001
status=$?
set -e
[[ "$status" == 75 && -s "$out/time.restart" ]]
bash "$launcher" "$out/time.restart" "$out/time" "$solver" "${common[@]}" --checkpoint-seconds 0.001
"$solver" "${common[@]}" > "$out/time-reference.jsonl" 2> "$out/time-reference.log"

signal_args=(hubbard --length 8 --width 4 --periodic 1 --N 28 --mode chargesu2 --twoS 0
             --cap 128 --sweeps 3 --threads 1 --path B --environment serial --svd serial
             --fixed-krylov 5 --stable-sweeps 10 --seed 2026 --diagnostics 0)
bash "$launcher" "$out/signal.restart" "$out/signal" "$solver" "${signal_args[@]}" --checkpoint-sweeps 0 &
launcher_pid=$!
for _ in $(seq 1 200); do
    if grep -q '"type":"input"' "$out"/signal/attempt.*/result.jsonl 2>/dev/null; then break; fi
    if ! kill -0 "$launcher_pid" 2>/dev/null; then break; fi
    sleep 0.05
done
kill -USR1 "$launcher_pid"
set +e
wait "$launcher_pid"; status=$?
set -e
[[ "$status" == 75 && -s "$out/signal.restart" ]]
bash "$launcher" "$out/signal.restart" "$out/signal" "$solver" "${signal_args[@]}"
"$solver" "${signal_args[@]}" > "$out/signal-reference.jsonl" 2> "$out/signal-reference.log"

python3 - "$out" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for case in ('time', 'signal'):
    attempts = sorted((root / case).glob('attempt.*'), key=lambda p: p.stat().st_mtime_ns)
    assert len(attempts) == 2, case
    records = [[json.loads(l) for l in (a / 'result.jsonl').read_text().splitlines()] for a in attempts]
    assert records[0][-1]['stopped'] and not records[1][-1]['stopped'], case
    assert records[1][-1]['completed_sweeps'] == 3 and records[1][-1]['center'] == 0
    sweeps = sorted([r for attempt in records for r in attempt if r['type'] == 'sweep'], key=lambda r: r['sweep'])
    reference = [r for r in map(json.loads, (root / f'{case}-reference.jsonl').read_text().splitlines()) if r['type'] == 'sweep']
    assert len(sweeps) == len(reference) == 3, case
    assert all(abs(a['energy']-b['energy']) < 1e-8 and a['matvec_calls'] == b['matvec_calls'] for a,b in zip(sweeps,reference)), case
    print(json.dumps({'test': case + '_cli_restart', 'passed': True, 'energy_error': abs(sweeps[-1]['energy']-reference[-1]['energy'])}))
PY
