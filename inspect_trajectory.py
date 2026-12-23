"""Display one training group or the paired responses for one evaluation draw."""

import argparse
import json
from pathlib import Path

from analyze import read_rows, training_question_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    commands = parser.add_subparsers(dest="mode", required=True)
    train = commands.add_parser("training")
    train.add_argument("step", type=int)
    evaluation = commands.add_parser("eval")
    evaluation.add_argument("benchmark", choices=("math500", "aime24", "aime25", "aime26"))
    evaluation.add_argument("question_id")
    evaluation.add_argument("--draw", type=int, choices=range(8), default=0)
    args = parser.parse_args()

    if args.mode == "training":
        path = args.run / "train/rollouts" / f"{args.step}.jsonl"
        if not path.is_file():
            parser.error(f"No rollouts saved for training step {args.step}")
        manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf8"))
        rows = list(read_rows(path))
        for index, row in enumerate(rows):
            if index == 0:
                question = training_question_id(row, manifest.get("train_prompt_ids"))
                print(f"Step {args.step}, question {question}\n{row['input']}\nReference: {row['gts']}")
            print(f"\nRollout {index + 1}, reward {row['score']}\n{row['output']}")
        return

    key = args.benchmark, args.question_id, args.draw
    matched = {}
    for arm in ("original", "grpo"):
        path = args.run / arm / "rollouts.jsonl"
        matched[arm] = next((row for row in read_rows(path)
                             if (row["benchmark"], row["id"], row["draw"]) == key), None)
        if matched[arm] is None:
            parser.error(f"No {arm} response for {args.benchmark}/{args.question_id} at draw {args.draw}")
    original = matched["original"]
    print(f"{args.benchmark}/{args.question_id}, draw {args.draw}\n{original['problem']}\nReference: {original['answer']}")
    for arm, row in matched.items():
        print(f"\n{arm}: correct={row['correct']}, tokens={row['tokens']}, "
              f"stop={row['finish_reason']}\n{row['response']}")


if __name__ == "__main__":
    main()
