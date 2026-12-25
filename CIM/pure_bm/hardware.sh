#!/usr/bin/env bash
# Submit the two paired jobs in each mode. Resume with the same task names.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KPP_STATS_ENABLED=false
root=outputs/kaiwu-paired-v1
tasks=(color sudoku)
if [[ "${1:-}" == --onehot ]]; then
    tasks=(sudoku_onehot)
    shift
fi
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --parallel ) ]]; then
    echo "Usage: bash hardware.sh [--onehot] [--parallel]" >&2
    exit 2
fi
pending=0
for task in "${tasks[@]}"; do
    if [[ ! -s "$root/$task/plan.json" || ! -s "$root/$task/input.npz" ]]; then
        echo "Missing $task inputs. Run python3 hardware.py prepare --task $task first." >&2
        exit 1
    fi
    if [[ ! -s "$root/$task/optimization/raw.npz" || ! -s "$root/$task/sampling/raw.npz" ]]; then
        pending=1
    fi
done
if [[ $pending == 0 ]]; then
    echo "All requested raw files are present. Skipping SDK access."
    exit 0
fi
if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
    source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
    export LICENSE_USER_ID LICENSE_SDK_CODE
fi
unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
sdk_python=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
status=0
pids=()
run_one() {
    local task="$1" mode="$2" log="$root/$1/$2.log"
    if "$sdk_python" -u hardware.py submit --task "$task" --mode "$mode" >> "$log" 2>&1; then
        echo "saved $task $mode"
    else
        echo "failed $task $mode (see $log)"
        return 1
    fi
}
for mode in optimization sampling; do
    for task in "${tasks[@]}"; do
        if [[ "${1:-}" == --parallel ]]; then
            run_one "$task" "$mode" &
            pids+=("$!")
        else
            run_one "$task" "$mode" || status=1
        fi
    done
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
