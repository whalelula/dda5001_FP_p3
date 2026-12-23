# Part III: Group Relative Policy Optimization

Start from the instruction-tuned [Qwen3-4B-Instruct-2507 checkpoint](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and train one LoRA adapter with verl GRPO. Analyze which training groups give a reward signal, how pass@1, pass@4 and pass@8 change, and how training compares with sampling more answers at inference time.

See the project handbook on Blackboard for report and submission requirements.

## 1. Open the project

### Option A: Classroom workstation

Open the **Project 3** folder (`~/work/project3`) in VS Code on your assigned workstation. Choose **Terminal → New Terminal**. Run the commands below from that folder. The classroom setup provides the Python environment, model and input files through `.project3`.

### Option B: Your own Linux GPU machine

Follow [deploy/README.md](deploy/README.md) to install the pinned environment and stage the model and inputs. The classroom configuration was tested on an RTX 5090 D v2. For the later analysis on your own computer, Python 3 and the exported ZIP are sufficient.

## 2. Train and evaluate

On the classroom workstation, run:

```bash
bash run.sh
```

Progress appears in the terminal. Run it once. It trains for one epoch on 128 DeepScaleR questions, then evaluates the final adapter on all 500 MATH-500 questions and the 90 AIME questions from 2024–2026, with eight responses per question. Plan for roughly **2 h 20 min** of GPU work on a classroom 5090 based on the measured training and evaluation stages.

| Output under `booking-run/` | Contents |
| --- | --- |
| `train/rollouts/<step>.jsonl` | Full training prompts and responses with references and binary rewards |
| `train/train.log` | verl console log, including policy loss, KL loss and other trainer metrics by step |
| `train/training.json` | Training elapsed time and final step |
| `train/export/lora_adapter/` | Final adapter for local backup |
| `original/rollouts.jsonl`, `grpo/rollouts.jsonl` | Paired responses before and after GRPO, with benchmark, question ID, draw, score and generated token count |
| `original/generation.json`, `grpo/generation.json` | Generation settings and batch times |
| `original/replicates.json` | Scores from the five inference runs before GRPO |
| `part3-analysis.zip` | Portable records, log and analysis scripts |

If the launcher says `booking-run/` already exists, keep that directory for analysis or rename it before starting a fresh run. If a run stops early, check the last terminal message and `booking-run/train/train.log` when it exists.

## 3. Complete the TODOs and analyze

In `exercises.py`, implement `group_signal` and `coverage_transitions`. You can work on both while the GPU run is active. The checks should fail on the starter TODOs and pass after you complete them. Keep the function signatures, output keys and checks unchanged. If you use a coding agent, follow [AGENTS.md](AGENTS.md).

```bash
python3 check_analysis.py
python3 analyze.py booking-run > analysis.json
python3 inspect_trajectory.py booking-run training 1
python3 inspect_trajectory.py booking-run eval aime24 QUESTION_ID --draw 0
```

For training, replace `1` with the step you want to inspect. For evaluation, use `math500`, `aime24`, `aime25`, or `aime26`. Replace `QUESTION_ID` with the `id` from the rollout JSONL file and choose a draw from 0 to 7. If the output lists a pooled ID such as `aime24/1`, pass `aime24` and `1` as separate arguments.

Use the paired scores and responses to discuss question-level changes. The five-run summary describes sampling variability at the starting checkpoint. The full responses from **all five** runs before GRPO are in `original-trajectories.zip` in the classroom shared assets (`.project3/assets/`) and in the release's `reference/` folder. The [reference data guide](reference/README.md) lists the scores, archive contents, and commands for inspecting trajectories.

For the cost comparison, use `inference_cost.original_k8` and `inference_cost.grpo_k1` in `analysis.json`. They give generation tokens and measured generation-batch time for eight attempts before GRPO and the first attempt after GRPO. Both pass rates use the eight scored draws. Training time is in `training.training_seconds`.

## 4. Finish and submit

Start with `booking-run/part3-analysis.zip`. Extract it on the workstation or your own computer, then replace the starter `exercises.py` with your completed version. Run the checks and generate the analysis from the extracted folder.

```bash
python3 check_analysis.py
python3 analyze.py run > analysis.json
```

Save your answers to the handbook's three report questions as `report.pdf`. Add it to the extracted folder and zip that folder's **contents** so the following items are at the top level.

| Item | Contents |
| --- | --- |
| `report.pdf` | Report with evidence for all three questions and each member's contribution |
| `analysis.json` | Output of the analysis command above |
| `exercises.py` | Completed TODOs |
| `analyze.py`, `check_analysis.py`, `inspect_trajectory.py` | Supplied analysis scripts from the export |
| `run/` | Exported manifest, training rollouts and log, paired evaluation responses and timing records |

Include any additional analysis scripts used in your report. Upload **one `part3-analysis.zip` per group** to the Part III assignment on Blackboard. Exclude model weights, checkpoints, LoRA adapters, and the shared input ZIPs from your submission. Keep the final adapter locally. The paired responses already in `run/original/` belong in your submission.
