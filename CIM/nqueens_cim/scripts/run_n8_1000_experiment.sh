#!/usr/bin/env bash
set -euo pipefail

# The legacy-named driver keeps the historical 550-spin smoke modes while its
# formal N=8 train/inference modes use the reviewed 1000-spin configuration.
exec bash "$(dirname "$0")/run_n8_550_experiment.sh" "$@"
