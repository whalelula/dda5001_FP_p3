"""Export the final single-rank LoRA checkpoint with verl's adapter writer."""

import argparse
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor
from verl.model_merger.base_model_merger import ModelMergerConfig
from verl.model_merger.fsdp_model_merger import FSDPModelMerger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="actor directory created by this run")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    shards = list(args.checkpoint.glob("model_world_size_*_rank_*.pt"))
    if len(shards) != 1 or shards[0].name != "model_world_size_1_rank_0.pt":
        raise ValueError("Expected a single-rank verl checkpoint")
    if not (args.checkpoint / "lora_train_meta.json").is_file():
        raise ValueError("The checkpoint is missing the LoRA training metadata")
    # This is the local checkpoint written by the preceding trainer process.
    state = torch.load(shards[0], map_location="cpu", weights_only=False)
    adapters = {key: (value.to_local() if isinstance(value, DTensor) else value).contiguous()
                for key, value in state.items() if "lora_" in key}
    if not adapters:
        raise ValueError("The checkpoint contains no LoRA weights")
    config = ModelMergerConfig(operation="merge", backend="fsdp", local_dir=str(args.checkpoint),
                               hf_model_config_path=str(args.checkpoint / "huggingface"),
                               target_dir=str(args.output))
    FSDPModelMerger(config).save_lora_adapter(adapters)


if __name__ == "__main__":
    main()
