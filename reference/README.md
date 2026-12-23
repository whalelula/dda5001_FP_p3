# P3 reference data

The starting checkpoint is the released Qwen3-4B-Instruct-2507. We evaluated it five times on all 500 MATH-500 questions and all 90 AIME questions from 2024–2026. Each run has eight draws per question, with the same decoding settings and 4,096-token limit used after GRPO.

| Benchmark | pass@1 | pass@4 | pass@8 |
| --- | ---: | ---: | ---: |
| MATH-500 | 87.39 ± 0.25 | 92.32 ± 0.36 | 93.76 ± 0.41 |
| AIME 2024–2026 | 30.50 ± 0.75 | 41.36 ± 0.85 | 45.78 ± 0.93 |

Scores are percentages. The table gives the mean and sample standard deviation across the five runs.

## What to open

| Archive | Contents | Use |
| --- | --- | --- |
| `data/panel-128.zip` | Training and reserve Parquet files, evaluation questions in `eval.jsonl`, and the manifest | Input setup |
| `reference/original-five-seeds.zip` | The designated paired run's 4,720 responses, its generation settings, `replicates.json` with all five sets of scores, and the reference manifest | Input setup and the default paired analysis |
| `reference/original-trajectories.zip` | All 23,600 responses, in five `original-*/rollouts.jsonl` files with their generation settings and scores | Inspect sampling differences across runs |

The full trajectory archive is about 29 MB compressed and about 112 MB unpacked. The designated paired run is also in the full archive under `original-42/`. The classroom launcher uses that run for question-level comparisons and inference-cost measurements.

From the project directory, use these commands to list the files and display the scores or one trajectory.

```bash
unzip -l reference/original-trajectories.zip
unzip -p reference/original-five-seeds.zip replicates.json
unzip -p reference/original-trajectories.zip original-42/rollouts.jsonl | head -n 1
```

Each response row records its benchmark, question ID, draw index, prompt, reference answer, generated text, correctness, token count, and stop reason. See [deployment instructions](../deploy/README.md) for staging the data and the [project README](../README.md) for viewing paired responses from a classroom run.

## Dataset sources

The input bundle selects and reformats question and answer fields from the sources below. The reference archives add the course's generated responses, scores, and timing records. The repository's MIT license applies to the course code. The dataset material follows the terms of its respective source.

| Dataset | Source and revision | License shown on the dataset card |
| --- | --- | --- |
| DeepScaleR | [Agentica](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset/tree/b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29) | MIT |
| MATH-500 | [Hugging Face H4](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be), citing the [PRM800K split](https://github.com/openai/prm800k#math-splits) | No separate license listed on the H4 card |
| AIME 2024 | [Hugging Face H4](https://huggingface.co/datasets/HuggingFaceH4/aime_2024/tree/2fe88a2f1091d5048c0f36abc874fb997b3dd99a) | No license listed on the card |
| AIME 2025 | [MathArena](https://huggingface.co/datasets/MathArena/aime_2025/tree/c94da77eb22bbd6439e62a323bec18493a421302) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| AIME 2026 | [MathArena](https://huggingface.co/datasets/MathArena/aime_2026/tree/d61f486805306e6e6b5913504c07763a99e1b112) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
