"""Export portable rollout evidence and the student analysis code."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    path = args.run / "part3-analysis.zip"
    source = Path(__file__).resolve().parent
    checkpoints = ("original", "grpo")
    evidence = ["manifest.json", "train/training.json", "train/train.log"]
    evidence.extend(f"{arm}/{file}" for arm in checkpoints for file in ("rollouts.jsonl", "generation.json"))
    if (args.run / "original/replicates.json").is_file():
        evidence.append("original/replicates.json")
    rollouts = sorted((args.run / "train/rollouts").glob("*.jsonl"))
    missing = [file for file in evidence if not (args.run / file).is_file()]
    if missing:
        raise ValueError("Missing run files: " + ", ".join(missing))
    if not rollouts or (args.run / "train/train.log").stat().st_size == 0:
        raise ValueError("The run must contain training rollouts and a nonempty training log")
    evidence.extend(file.relative_to(args.run).as_posix() for file in rollouts)
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        for file in evidence:
            archive.write(args.run / file, "run/" + file)
        for file in ("analyze.py", "exercises.py", "check_analysis.py", "inspect_trajectory.py"):
            archive.write(source / file, file)
    print(path)


if __name__ == "__main__":
    main()
