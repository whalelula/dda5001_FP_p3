#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# == 0 )); then
    exec bash deploy/run_classroom.sh
fi
if (( $# != 3 )); then
    echo 'Usage: bash run.sh [MODEL DATA RUN]' >&2
    exit 2
fi
model=$(realpath -e "$1")
data=$(realpath -e "$2")
run=$(realpath -m "$3")
python=${P3_PYTHON:-python3}
eval_draws=${P3_EVAL_DRAWS:-8}
case "$eval_draws" in
    4|8) ;;
    *) echo 'P3_EVAL_DRAWS must be 4 or 8' >&2; exit 2 ;;
esac
if [[ "$eval_draws" == 4 && -z ${P3_ORIGINAL_RESULTS:-} ]]; then
    echo 'Set P3_ORIGINAL_RESULTS to the eight-draw original evaluation for a four-draw run.' >&2
    exit 2
fi
mkdir -- "$run"
cp -- "$data/manifest.json" "$run/manifest.json"

if [[ -n ${P3_ORIGINAL_RESULTS:-} ]]; then
    reference=$(realpath -e "$P3_ORIGINAL_RESULTS")
    test -s "$reference/rollouts.jsonl"
    test -s "$reference/generation.json"
    mkdir -- "$run/original"
    cp -- "$reference/rollouts.jsonl" "$reference/generation.json" "$run/original/"
    if [[ -f "$reference/replicates.json" ]]; then
        cp -- "$reference/replicates.json" "$run/original/"
    fi
fi

train_args=()
eval_args=()
eval_args+=(--max-num-seqs "${P3_EVAL_MAX_NUM_SEQS:-32}")
if [[ ${P3_EVAL_GRAPHS:-0} == 1 ]]; then
    eval_args+=(--graphs)
fi
if [[ ${P3_SMOKE:-0} == 1 ]]; then
    train_args+=(trainer.total_training_steps=1)
    eval_args+=(--limit-per-set 1)
fi

bash train.sh "$model" "$data" "$run/train" "${train_args[@]}"
if [[ -z ${P3_ORIGINAL_RESULTS:-} ]]; then
    "$python" evaluate.py "$model" original "$data/eval.jsonl" "$run/original" "${eval_args[@]}"
fi
"$python" evaluate.py "$model" grpo "$data/eval.jsonl" "$run/grpo" "${eval_args[@]}" \
    --adapter "$run/train/export/lora_adapter" --draws "$eval_draws"
python3 export_analysis.py "$run"
