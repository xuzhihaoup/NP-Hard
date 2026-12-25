#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KPP_STATS_ENABLED=false
sdk_python=${KAIWU_PYTHON:-/home/aaa/EBM/BM/.venv-kaiwu/bin/python}
submit=0
rows=2000
options=()
modes=(optimization sampling)
while (( $# )); do
    case "$1" in
        --submit) submit=1; shift ;;
        --sampling-rows)
            rows="${2:-}"
            if [[ ! "$rows" =~ ^[1-9][0-9]{1,3}$ ]] || ((rows>2000)); then
                echo "Expected --sampling-rows 10..2000" >&2
                exit 2
            fi
            modes=(sampling)
            options=(--sampling-rows "$rows")
            shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
if (( submit )); then
    if [[ -z "${LICENSE_USER_ID:-}" || -z "${LICENSE_SDK_CODE:-}" ]]; then
        source "${KAIWU_ENV_FILE:-/home/aaa/EBM/BM/.env}"
        export LICENSE_USER_ID LICENSE_SDK_CODE
    fi
    unset ALL_PROXY HTTPS_PROXY HTTP_PROXY all_proxy https_proxy http_proxy
fi
pids=()
for task in queens graph sudoku; do
    for mode in "${modes[@]}"; do
        if (( submit )); then
            folder="outputs/signed-v1/hardware/$task-calibrated-17"
            label="$mode"
            if [[ "$mode" == sampling && "$rows" != 2000 ]]; then
                label="sampling-$rows"
            fi
            if [[ -s "$folder/$label/raw.npz" ]]; then
                echo "already present $task $label"
                continue
            fi
            "$sdk_python" -u signed_device.py "$task" "$mode" "${options[@]}" --submit >> "$folder/$label.log" 2>&1 &
            pids+=("$!")
        else
            "$sdk_python" signed_device.py "$task" "$mode" "${options[@]}"
        fi
    done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
