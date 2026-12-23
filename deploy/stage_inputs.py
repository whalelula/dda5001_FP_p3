"""Stage the prepared panel and original-model bundle into a fresh directory."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


def read_bundle(path, manifest, expected):
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted({manifest, *expected}):
            raise ValueError(f"Unexpected bundle members in {path}")
        contents = {name: archive.read(name) for name in archive.namelist()}
    return contents, json.loads(contents[manifest])


def validate(files, expected, hashes):
    if set(hashes) != expected or any(sha256(files[name]).hexdigest() != hashes[name] for name in expected):
        raise ValueError("Input bundle checksum mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "reference", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    panel_files = {"train.parquet", "reserve.parquet", "eval.jsonl"}
    original_files = {"rollouts.jsonl", "generation.json", "replicates.json"}
    panel, data = read_bundle(args.panel, "manifest.json", panel_files)
    original, provenance = read_bundle(args.reference, "reference-manifest.json", original_files)
    validate(panel, panel_files, data["sha256"])
    validate(original, original_files, provenance["sha256"])
    generation = json.loads(original["generation.json"])
    if len(data["train_ids"]) != 128 or data["sha256"]["eval.jsonl"] != provenance["input_sha256"]:
        raise ValueError("The original-model bundle and classroom panel do not match")
    if (generation["draws"], generation["max_tokens"], generation["inference_seed"]) != (8, 4096, 42):
        raise ValueError("Invalid classroom sampling protocol")
    args.out.mkdir()
    for name, files in (("data", panel), ("original", original)):
        directory = args.out / name
        directory.mkdir()
        for file, content in files.items():
            (directory / file).write_bytes(content)


if __name__ == "__main__":
    main()
