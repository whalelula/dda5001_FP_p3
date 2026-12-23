"""Build evidence tables from the saved verl and evaluation rollouts, using only Python."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import mean, stdev


REPORT_BENCHMARKS = {
    "math500": ("math500",),
    "aime": ("aime24", "aime25", "aime26"),
}


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def training_question_id(row, prompt_ids):
    question_id = row.get("question_id")
    if question_id is not None:
        return question_id
    fingerprint = sha256(row["input"].encode("utf8")).hexdigest()
    if prompt_ids is None or fingerprint not in prompt_ids:
        raise ValueError("Unknown training prompt. Use the manifest from this run.")
    return prompt_ids[fingerprint]


def train_groups(directory, expected=None, prompt_ids=None, rollouts_per_group=4):
    groups = defaultdict(list)
    for file in sorted(directory.glob("*.jsonl"), key=lambda path: int(path.stem)):
        for row in read_rows(file):
            if row["step"] != int(file.stem) or row["score"] not in (0, 1):
                raise ValueError(f"Invalid binary rollout record in {file}")
            question_id = training_question_id(row, prompt_ids)
            groups[row["step"], question_id].append(int(row["score"]))
    if not groups or any(len(rewards) != rollouts_per_group for rewards in groups.values()):
        raise ValueError(f"Expected {rollouts_per_group} rollouts for each (step, question_id)")
    if expected is not None and sorted(expected) != sorted(q for _, q in groups):
        raise ValueError("Training rollout IDs do not match one pass over the prepared panel")
    return groups


def load_eval(directory):
    meta = json.loads((directory / "generation.json").read_text(encoding="utf8"))
    data = defaultdict(dict)
    for row in read_rows(directory / "rollouts.jsonl"):
        if type(row["correct"]) is not bool or row["tokens"] < 0:
            raise ValueError("Invalid evaluation record")
        question = data[row["benchmark"]].setdefault(row["id"], {})
        if row["draw"] in question:
            raise ValueError("Duplicate evaluation draw")
        question[row["draw"]] = row
    if not data or set(data) != set(meta["seconds_by_draw"]):
        raise ValueError("Timing and rollout benchmarks differ")
    draw_counts = {len(times) for times in meta["seconds_by_draw"].values()}
    if draw_counts not in ({4}, {8}):
        raise ValueError("Expected four or eight timing entries for every benchmark")
    draw_count = draw_counts.pop()
    if meta.get("draws", draw_count) != draw_count:
        raise ValueError("Declared draw count differs from generation timing")
    for benchmark, questions in data.items():
        for draws in questions.values():
            if set(draws) != set(range(draw_count)) or len({r["seed"] for r in draws.values()}) != draw_count:
                raise ValueError(f"Expected {draw_count} distinct draws per question in {benchmark}")
    return data, meta, draw_count


def pass_at(k, successes, draw_count=8):
    return sum(1 - comb(draw_count - count, k) / comb(draw_count, k)
               for count in successes.values()) / len(successes)


def cost(questions, times, k):
    # Pass rates use all eight samples. Cost is the measured first k generation batches.
    return {"tokens": sum(draws[d]["tokens"] for draws in questions.values() for d in range(k)),
            "generation_seconds": sum(times[:k]), "questions": len(questions)}


def report_questions(data, sources):
    if len(sources) == 1:
        return data[sources[0]]
    # AIME 2025 and 2026 share numeric IDs. Keep the year in each pooled key.
    return {f"{source}/{key}": draws for source in sources for key, draws in data[source].items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--smoke", action="store_true", help="allow a short rehearsal's incomplete coverage")
    args = p.parse_args()
    if args.reference:
        from instructor.exercises import coverage_transitions, group_signal
    else:
        from exercises import coverage_transitions, group_signal
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf8"))
    training = json.loads((args.run / "train/training.json").read_text(encoding="utf8"))
    rollouts_per_group = training.get("rollouts_per_group", 4)
    if rollouts_per_group not in (4, 8):
        raise ValueError(f"Unsupported rollout group size {rollouts_per_group}")
    groups = train_groups(args.run / "train/rollouts", None if args.smoke else manifest["train_ids"],
                          manifest.get("train_prompt_ids"), rollouts_per_group)
    counts = group_signal(groups)
    total = {key: sum(step[key] for step in counts.values()) for key in ("all_correct", "all_wrong", "mixed")}
    base, base_meta, base_draws = load_eval(args.run / "original")
    grpo, grpo_meta, grpo_draws = load_eval(args.run / "grpo")
    if set(base) != set(grpo) or base_meta["arm"] != "original" or grpo_meta["arm"] != "grpo":
        raise ValueError("Evaluation arms differ")
    if base_draws != 8:
        raise ValueError("The original evaluation must contain eight draws for the inference-cost comparison")
    for field in ("sampling", "max_tokens", "engine_max_sequences", "limit_per_set"):
        if base_meta[field] != grpo_meta[field]:
            raise ValueError(f"Incompatible generation setting {field}")
    for field, default in (("engine_cuda_graphs", False), ("inference_seed", 42)):
        if base_meta.get(field, default) != grpo_meta.get(field, default):
            raise ValueError(f"Incompatible generation setting {field}")
    if not args.smoke:
        sizes = {"math500": 500, "aime24": 30, "aime25": 30, "aime26": 30}
        if {key: len(rows) for key, rows in base.items()} != sizes:
            raise ValueError("Expected complete evaluation benchmarks")

    replicates_path = args.run / "original/replicates.json"
    replicates = None
    if replicates_path.is_file():
        replicates = json.loads(replicates_path.read_text(encoding="utf8"))
        if replicates["eval_sha256"] != manifest["sha256"]["eval.jsonl"]:
            raise ValueError("Original-model replicates use a different held-out manifest")
        if replicates["generation"] != {key: base_meta[key] for key in (
                "sampling", "max_tokens", "engine_max_sequences", "engine_cuda_graphs", "draws")}:
            raise ValueError("Original-model replicates use a different decoding configuration")
        if len(replicates["runs"]) != 5 or len({r["inference_seed"] for r in replicates["runs"]}) != 5:
            raise ValueError("Expected five distinct original-model inference replicates")
    results = {}
    for benchmark, sources in REPORT_BENCHMARKS.items():
        if not any(source in base for source in sources):
            continue
        if any(source not in base for source in sources):
            raise ValueError(f"Incomplete benchmark sources for {benchmark}")
        questions = report_questions(base, sources)
        adapted = report_questions(grpo, sources)
        if set(questions) != set(adapted):
            raise ValueError(f"Question IDs differ for {benchmark}")
        for key, draws in questions.items():
            for draw in range(grpo_draws):
                row = draws[draw]
                if any(row[field] != adapted[key][draw][field] for field in ("problem", "answer", "seed")):
                    raise ValueError(f"Question or sample mismatch for {benchmark}/{key}/{draw}")
        old = {key: sum(draws[draw]["correct"] for draw in range(grpo_draws))
               for key, draws in questions.items()}
        new = {key: sum(row["correct"] for row in draws.values()) for key, draws in adapted.items()}
        base_all = {key: sum(row["correct"] for row in draws.values()) for key, draws in questions.items()}
        original_times = [sum(base_meta["seconds_by_draw"][source][draw] for source in sources)
                          for draw in range(base_draws)]
        grpo_times = [sum(grpo_meta["seconds_by_draw"][source][draw] for source in sources)
                      for draw in range(grpo_draws)]
        ks = (1, 4, 8) if grpo_draws == 8 else (1, 4)
        transition_key = "observed_eight_draw_transitions" if grpo_draws == 8 else "observed_four_draw_transitions"
        results[benchmark] = {
            "questions": len(questions),
            "draws_per_checkpoint": grpo_draws,
            "original": {f"pass@{k}": pass_at(k, old, grpo_draws) for k in ks},
            "grpo": {f"pass@{k}": pass_at(k, new, grpo_draws) for k in ks},
            transition_key: coverage_transitions(old, new),
            "inference_cost": {
                "original_k8": {**cost(questions, original_times, 8), "pass_rate": pass_at(8, base_all)},
                "grpo_k1": {**cost(adapted, grpo_times, 1), "pass_rate": pass_at(1, new, grpo_draws)},
            },
        }
        if replicates is not None:
            anchor = next((r for r in replicates["runs"] if r["inference_seed"] ==
                           base_meta.get("inference_seed", 42)), None)
            if anchor is None or any(abs(anchor[benchmark][f"pass@{k}"] - pass_at(k, base_all)) > 1e-9
                                     for k in (1, 4, 8)):
                raise ValueError(f"Original-model replicate summary does not match the paired run for {benchmark}")
            results[benchmark]["original_five_inference_runs"] = {}
            for k in (1, 4, 8):
                field = f"pass@{k}"
                scores = [r[benchmark][field] for r in replicates["runs"]]
                results[benchmark]["original_five_inference_runs"][field] = {
                    "mean": mean(scores), "sample_sd": stdev(scores), "per_run": scores}
    print(json.dumps({"training": training, "groups_by_step": counts, "groups_total": total,
        "group_fractions": {key: value / len(groups) for key, value in total.items()},
        "benchmarks": results}, indent=2))


if __name__ == "__main__":
    main()
