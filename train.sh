#!/usr/bin/env bash
# Run stock verl GRPO on one local GPU. P3_PYTHON points at the upstream locked environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
model=$(realpath -e "$1")
data=$(realpath -e "$2")
out=$(realpath -m "$3")
shift 3
python=${P3_PYTHON:-python3}
generations=${P3_TRAIN_GENERATIONS:-4}
case "$generations" in
    4|8) ;;
    *) echo 'P3_TRAIN_GENERATIONS must be 4 or 8' >&2; exit 2 ;;
esac
mkdir -- "$out"

export TOKENIZERS_PARALLELISM=false
export RAY_TMPDIR=${RAY_TMPDIR:-/tmp}
start=$SECONDS
"$python" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    data.train_files="$data/train.parquet" data.val_files="$data/reserve.parquet" \
    data.train_batch_size=1 data.max_prompt_length=512 data.max_response_length=3072 \
    data.truncation=error data.filter_overlong_prompts=False data.shuffle=False data.dataloader_num_workers=0 \
    reward.custom_reward_function.path="$PWD/reward.py" \
    reward.custom_reward_function.name=compute_score reward.num_workers=1 \
    actor_rollout_ref.model.path="$model" \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=False \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.optim.lr="${P3_TRAIN_LR:-3e-5}" \
    actor_rollout_ref.actor.ppo_mini_batch_size=1 actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.checkpoint.save_contents='[model]' \
    +actor_rollout_ref.actor.checkpoint.save_lora_only=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4096 \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.ref.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=4096 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n="$generations" actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.temperature=0.7 actor_rollout_ref.rollout.top_p=0.8 \
    actor_rollout_ref.rollout.top_k=20 actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
    actor_rollout_ref.rollout.max_model_len=3584 \
    actor_rollout_ref.rollout.max_num_seqs=4 actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=4096 \
    trainer.total_epochs=1 trainer.val_before_train=False trainer.test_freq=-1 \
    trainer.n_gpus_per_node=1 trainer.nnodes=1 trainer.logger='[console]' \
    trainer.save_freq=1000000 trainer.resume_mode=disable trainer.max_actor_ckpt_to_keep=1 \
    trainer.default_local_dir="$out/checkpoints" trainer.rollout_data_dir="$out/rollouts" \
    +ray_kwargs.ray_init.object_store_memory=536870912 ray_kwargs.ray_init.num_cpus=12 \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=2 \
    transfer_queue.backend.SimpleStorage.total_storage_size=512 \
    "$@" 2>&1 | tee "$out/train.log"
elapsed=$((SECONDS - start))
step=$(< "$out/checkpoints/latest_checkpointed_iteration.txt")
[[ $step =~ ^[1-9][0-9]*$ ]]
"$python" export_adapter.py "$out/checkpoints/global_step_$step/actor" "$out/export"
test -s "$out/export/lora_adapter/adapter_model.safetensors"
printf '{"training_seconds":%d,"final_step":%d,"rollouts_per_group":%d}\n' \
    "$elapsed" "$step" "$generations" > "$out/training.json"
