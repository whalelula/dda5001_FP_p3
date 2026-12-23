# P3 workstation deployment

Stage P3 in a fresh directory under the intended account. A rehearsal can reuse the existing read-only Qwen3-4B-Instruct-2507 files. Keep the P3 Python environment and run outputs in separate directories. Validate the environment under the instructor account before rehearsing student logins.

## Install and verify

Use Ubuntu, a Blackwell-compatible NVIDIA driver, Python 3.12, and `uv`. Put the official verl v0.9.1 ZIP, renamed `verl.zip`, and the exact three CUDA 13 wheels listed in `install_env.sh` in one directory. The script verifies their digests, resolves remaining packages from the upstream frozen lock, and checks CUDA and the installed versions. It creates a new environment and uses no system-wide installation. Build the environment before the booked session.

```bash
bash deploy/install_env.sh "$ENV_PARENT" "$SOURCE_ARCHIVES" "$PYTHON312"
export P3_PYTHON="$ENV_PARENT/verl-0.9.1/.venv/bin/python"
python3 deploy/stage_inputs.py data/panel-128.zip reference/original-five-seeds.zip "$ASSETS"
```

The input stage validates each manifest and checksum. The paired original evaluation and its five-run summary share the held-out questions. Place the full student reference archive next to the staged data:

```bash
cp reference/original-trajectories.zip "$ASSETS/"
```

The three input ZIPs are under `data/` and `reference/`. See the [reference data guide](../reference/README.md) for what each ZIP contains and how to preview its records. The separate environment inputs contain `verl.zip` and the pinned wheels listed in the installer.

### Classroom layout

Set `.project3` in each personal Project 3 folder to point to the shared P3 directory. The no-argument `bash run.sh` opens the following inputs through that link and writes `booking-run/` to the personal project folder:

| Path relative to the shared directory | Contents |
| --- | --- |
| `env/verl-0.9.1/.venv/bin/python` | Installed P3 Python environment |
| `models/original/` | Starting Qwen checkpoint |
| `assets/data/`, `assets/original/` | Staged panel and reference files |
| `assets/original-trajectories.zip` | All five original-model inference runs |

For this layout set `ENV_PARENT` to the shared `env` directory and `ASSETS` to the shared `assets` directory. Keep the shared model and reference data readable by students and keep their run outputs in their personal workspaces.

### Own Linux workstation

From the project folder, use the following paths for the install and staging commands above. Put the supplied environment input archives in `environment-inputs/` first.

```bash
ENV_PARENT="$(pwd)/env"
SOURCE_ARCHIVES="$(pwd)/environment-inputs"
PYTHON312="$(command -v python3.12)"
ASSETS="$(pwd)/assets"
```

Use a local copy of Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. To download that checkpoint, use the installed environment:

```bash
MODEL="$(pwd)/models/original"
"$P3_PYTHON" -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download("Qwen/Qwen3-4B-Instruct-2507", revision="cdbee75f17c01a7cc42f958dc650907174af0554", local_dir=sys.argv[1])' "$MODEL"
```

## Run and verify the artifacts

```bash
RUN=booking-run
bash deploy/run_classroom.sh "$MODEL" "$ASSETS" "$RUN"
```

Complete the two functions in `exercises.py`, then check and run the analysis:

```bash
python3 check_analysis.py
python3 analyze.py "$RUN" > analysis.json
```

Use a fresh output directory. A full rehearsal should export its final adapter and a portable ZIP, record 512 training rollouts, capture the verl console log at `train/train.log`, and generate eight answers per question on the 500 MATH-500 and 90 pooled AIME questions. The ZIP includes the log, the matching original draw records and the five-run summary. Extract it on another computer and run the analysis with the exercise functions filled in.

The launcher takes the evaluation scheduler and CUDA Graph settings from the verified original evaluation. This keeps the original and GRPO arms comparable. The measured generation time excludes adapter merging, initialization, warm-up, and answer grading. The classroom timing also tracks total wall time.

The package uses stock verl and vLLM. The staged configuration uses up to 96 concurrent sequences and CUDA Graphs on the classroom Blackwell GPUs. For a different hardware or backend setup, time both arms on the same configuration and include initialization time when budgeting a whole run.
