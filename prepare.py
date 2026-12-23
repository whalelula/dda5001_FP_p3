"""Prepare a pinned DeepScaleR question panel and four held-out evaluation sets."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re

HINT = r"Show your work and put the final answer in \boxed{}."
TRAIN = "agentica-org/DeepScaleR-Preview-Dataset"
BENCHMARKS = {
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test", "unique_id", 500),
    "aime24": ("HuggingFaceH4/aime_2024", "2fe88a2f1091d5048c0f36abc874fb997b3dd99a", "train", "id", 30),
    "aime25": ("MathArena/aime_2025", "c94da77eb22bbd6439e62a323bec18493a421302", "train", "problem_idx", 30),
    "aime26": ("MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112", "train", "problem_idx", 30),
}


def messages(problem):
    return [{"role": "user", "content": problem + "\n" + HINT}]


def prompt_fingerprints(rows, tokenizer):
    """Map the decoded prompt in verl V1's rollout dump to its dataset ID."""
    mapping = {}
    for row in rows:
        ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True,
                                            return_dict=False)
        prompt = tokenizer.decode(ids, skip_special_tokens=True)
        fingerprint = sha256(prompt.encode("utf8")).hexdigest()
        if fingerprint in mapping:
            raise ValueError("Two training questions render to the same prompt")
        mapping[fingerprint] = row["extra_info"]["question_id"]
    return mapping


def normalize(problem):
    return re.findall(r"\w+|[^\w\s]", problem.casefold())


def shingles(tokens):
    return set(zip(*(tokens[i:] for i in range(5))))


def panel(dataset, eval_rows, tokenizer, reference, pool_size, eligible=None):
    index = defaultdict(set)
    held_out = []
    exact = set()
    for row in eval_rows:
        words = normalize(row["problem"])
        exact.add(tuple(words))
        grams = shingles(words)
        for gram in grams:
            index[gram].add(len(held_out))
        held_out.append(grams)

    order = list(range(len(dataset)))
    random.Random(42).shuffle(order)
    selected = []
    for source_index in order:
        row = dataset[source_index]
        problem = row["problem"].strip()
        answer = "" if row["answer"] is None else str(row["answer"]).strip()
        words = normalize(problem)
        if not words or tuple(words) in exact or not answer:
            continue
        grams = shingles(words)
        neighbors = set().union(*(index.get(gram, ()) for gram in grams))
        if any(len(grams & held_out[i]) / len(grams | held_out[i]) >= 0.7 for i in neighbors):
            continue
        prompt = messages(problem)
        ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                            return_dict=False)
        if len(ids) > 512 or not reference(answer):
            continue
        if eligible is not None and not eligible(source_index, row):
            continue
        question_id = f"dsr-{source_index}"
        selected.append({"data_source": TRAIN, "prompt": prompt,
                         "reward_model": {"style": "rule", "ground_truth": answer},
                         "extra_info": {"question_id": question_id}})
        exact.add(tuple(words))
        if len(selected) == pool_size:
            break
    if len(selected) != pool_size:
        raise ValueError(f"Only {len(selected)} eligible questions for pool of {pool_size}")
    return selected


def main():
    from datasets import Dataset, load_dataset
    from transformers import AutoTokenizer
    from reward import reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Qwen3-4B-Instruct-2507 snapshot")
    parser.add_argument("output", type=Path)
    parser.add_argument("--pool-size", type=int, default=128, help="use the first half for GRPO")
    args = parser.parse_args()
    if args.pool_size < 4 or args.pool_size % 4:
        parser.error("--pool-size must be a positive multiple of four")
    args.output.mkdir(parents=True, exist_ok=False)
    revisions = {TRAIN: "b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29"}
    evaluation = []
    for benchmark, (source, revision, split, id_field, count) in BENCHMARKS.items():
        revisions[source] = revision
        data = load_dataset(source, split=split, revision=revision)
        rows = [dict(benchmark=benchmark, id=str(r[id_field]), problem=r["problem"],
                     answer=str(r["answer"])) for r in data]
        if len(rows) != count or len({r["id"] for r in rows}) != count:
            raise ValueError(f"Expected {count} unique problems for {benchmark}")
        if not all(reference(row["answer"]) for row in rows):
            raise ValueError(f"Unparseable answer in {benchmark}")
        evaluation.extend(rows)
    (args.output / "eval.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in evaluation), encoding="utf8")
    ds = load_dataset(TRAIN, split="train", revision=revisions[TRAIN])
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    selected = panel(ds, evaluation, tokenizer, reference, args.pool_size)
    half = len(selected) // 2
    for name, rows in (("train", selected[:half]), ("reserve", selected[half:])):
        Dataset.from_list(rows).to_parquet(args.output / f"{name}.parquet")
    manifest = {"sources": revisions, "train_ids": [r["extra_info"]["question_id"] for r in selected[:half]],
                "train_prompt_ids": prompt_fingerprints(selected[:half], tokenizer),
                "sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in args.output.iterdir()}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
