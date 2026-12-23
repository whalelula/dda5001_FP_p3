"""Save paired stochastic math rollouts and matched batch-generation costs."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

from prepare import BENCHMARKS, messages
from reward import correct

SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0)
DRAWS = 8


def main():
    # Use the native seeded sampler on lab hosts without a system CUDA compiler.
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("arm", choices=["original", "grpo"])
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--limit-per-set", type=int)
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--draws", type=int, choices=(4, DRAWS), default=DRAWS)
    p.add_argument("--inference-seed", type=int, default=42)
    p.add_argument("--max-num-seqs", type=int, choices=(32, 96), default=32)
    p.add_argument("--graphs", action="store_true")
    args = p.parse_args()
    if (args.arm == "grpo") != bool(args.adapter):
        p.error("Supply the final adapter only for the grpo arm")
    if not 1 <= args.tokens <= 8192 or (args.limit_per_set is not None and args.limit_per_set < 1):
        p.error("invalid token or question limit")

    data = defaultdict(list)
    for line in args.data.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        data[row["benchmark"]].append(row)
    if {key: len(rows) for key, rows in data.items()} != {key: info[-1] for key, info in BENCHMARKS.items()}:
        raise ValueError("Expected the complete benchmark manifest")
    args.out.mkdir(parents=True, exist_ok=False)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = args.model
    if args.adapter:
        # Evaluate both arms with dense weights on the same engine and kernels.
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        model = args.out / "merged"
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        weights = PeftModel.from_pretrained(base, args.adapter, torch_device="cpu")
        weights.merge_and_unload(safe_merge=True).save_pretrained(model)
        tokenizer.save_pretrained(model)
        del weights, base

    engine = LLM(model=str(model), dtype="bfloat16", generation_config="vllm", max_model_len=args.tokens + 2048,
                 max_num_seqs=args.max_num_seqs, gpu_memory_utilization=0.85, enforce_eager=not args.graphs,
                 enable_prefix_caching=False)
    warmup = {"prompt_token_ids": [tokenizer.bos_token_id or tokenizer.eos_token_id]}
    engine.generate([warmup], SamplingParams(max_tokens=8), use_tqdm=False)
    timing = {}
    partial = args.out / "rollouts.partial"
    with partial.open("x", encoding="utf8") as stream:
        for benchmark in BENCHMARKS:
            rows = data[benchmark][:args.limit_per_set]
            batch = [{"prompt_token_ids": tokenizer.apply_chat_template(
                messages(row["problem"]), tokenize=True, add_generation_prompt=True, return_dict=False)}
                for row in rows]
            if any(len(row["prompt_token_ids"]) > 2048 for row in batch):
                raise ValueError(f"A {benchmark} prompt exceeds the evaluation context budget")
            timing[benchmark] = []
            for draw in range(args.draws):
                seeds = [int.from_bytes(sha256(f'{args.inference_seed}/{benchmark}/{row["id"]}/{draw}'.encode()).digest()[:4],
                                        "big") for row in rows]
                configs = [SamplingParams(**SAMPLING, max_tokens=args.tokens, seed=seed) for seed in seeds]
                start = perf_counter()
                results = engine.generate(batch, configs, use_tqdm=False)
                timing[benchmark].append(perf_counter() - start)
                for row, result, seed in zip(rows, results, seeds, strict=True):
                    output = result.outputs[0]
                    record = {**row, "draw": draw, "seed": seed, "response": output.text,
                              "correct": correct(row["answer"], output.text), "tokens": len(output.token_ids),
                              "finish_reason": output.finish_reason}
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
    partial.rename(args.out / "rollouts.jsonl")
    (args.out / "generation.json").write_text(json.dumps({"arm": args.arm, "seconds_by_draw": timing,
        "sampling": SAMPLING, "max_tokens": args.tokens, "engine_max_sequences": args.max_num_seqs, "engine_cuda_graphs": args.graphs,
        "inference_seed": args.inference_seed,
        "limit_per_set": args.limit_per_set, "draws": args.draws}, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
