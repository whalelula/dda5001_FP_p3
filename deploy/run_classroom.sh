#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if (( $# == 0 )); then
    if [[ ! -d "$project/.project3" ]]; then
        echo 'Classroom files are missing. Open the staged Project 3 folder, or follow the setup instructions in README.md.' >&2
        exit 1
    fi
    shared=$(realpath -e "$project/.project3")
    export P3_PYTHON="$shared/env/verl-0.9.1/.venv/bin/python"
    set -- "$shared/models/original" "$shared/assets" "$project/booking-run"
fi
if (( $# != 3 )); then
    echo 'Usage: bash deploy/run_classroom.sh [MODEL ASSETS RUN]' >&2
    exit 2
fi
model=$(realpath -e "$1")
assets=$(realpath -e "$2")
run=$(realpath -m "$3")
export P3_TRAIN_LR=3e-6 P3_TRAIN_GENERATIONS=4 P3_EVAL_DRAWS=8 P3_SMOKE=0
export P3_ORIGINAL_RESULTS="$assets/original"
read -r P3_EVAL_MAX_NUM_SEQS P3_EVAL_GRAPHS < <("${P3_PYTHON:-python3}" - "$assets/original/generation.json" <<'PY'
import json, sys
with open(sys.argv[1]) as stream:
    meta = json.load(stream)
print(meta["engine_max_sequences"], int(meta["engine_cuda_graphs"]))
PY
)
export P3_EVAL_MAX_NUM_SEQS P3_EVAL_GRAPHS
exec bash "$project/run.sh" "$model" "$assets/data" "$run"
