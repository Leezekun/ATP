#!/bin/bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# Parametric verl GRPO+vLLM on APB (Llama-3.2-3B LoRA), single-card colocate.
# APB = dense per-step ternary, post-hoc, LONG context (full trajectories). Plan AF#1/§1:
# PURE GRPO from base (no SFT cold-start). Reward = per-traj StepAcc (verl_apb_reward.py).
#   GPUS=4 NGPU=1 GMU=0.35   DATA=data/verl/apb_llama   ADAPTER='' (from base); per-backbone: apb_llama/apb_q25/apb_q3 (ATP-aligned val)
#   LORA_RANK=32 BATCH=8 MINI=8 MICRO=1 ROLLN=8   EPOCHS=2   EXP=apb_pure_base
set -uo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_V1=1
# NOTE: this PCIe-only topology (NODE/SYS, no NVLink) has broken CUDA P2P (DMA deadlocks);
# NCCL must use the SHM transport, which needs a large /dev/shm (host: remount to >=16G).
# So DISABLE P2P (not SHM). Single-card runs ignore this; multi-card requires it.
export NCCL_P2P_DISABLE=1 NCCL_DEBUG=WARN
export RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE=1 RAY_DEDUP_LOGS=0 PYTHONUNBUFFERED=1

GPUS="${GPUS:-4}"; NGPU="${NGPU:-1}"; GMU="${GMU:-0.35}"
DATA="${DATA:-data/verl/apb_llama}"; ADAPTER="${ADAPTER:-}"   # default = 3B ATP-aligned val; old random-val data/verl/apb archived
LORA_RANK="${LORA_RANK:-16}"; LORA_ALPHA="${LORA_ALPHA:-32}"   # r16/alpha32 = match APB traj-SFT
MODEL="${MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
BATCH="${BATCH:-8}"; MINI="${MINI:-8}"; MICRO="${MICRO:-1}"; ROLLN="${ROLLN:-8}"
MAXPROMPT="${MAXPROMPT:-12288}"; MAXRESP="${MAXRESP:-1536}"   # 12288 = retrained APB traj-SFT window
EPOCHS="${EPOCHS:-2}"; SAVEFREQ="${SAVEFREQ:-10}"; TESTFREQ="${TESTFREQ:-5}"
EXP="${EXP:-apb_pure_base}"
export CUDA_VISIBLE_DEVICES=$GPUS
MML=$((MAXPROMPT + MAXRESP))
echo "[run-apb] GPUS=$GPUS GMU=$GMU DATA=$DATA ADAPTER='${ADAPTER:-<from-base>}' rank=$LORA_RANK maxlen=$MML EXP=$EXP"

for c in ${GPUS//,/ }; do
  u=$(nvidia-smi -i $c --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  if [ "${u:-0}" -gt 800 ]; then echo "ABORT: GPU $c busy (${u}MiB)"; exit 2; fi
done

OUT=results/grpo_verl/$EXP; mkdir -p "$OUT"
COLD=""; [ -n "$ADAPTER" ] && COLD="actor_rollout_ref.model.lora_adapter_path=$__ATP_ROOT/$ADAPTER"

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
  data.train_files=$__ATP_ROOT/$DATA/train.parquet \
  data.val_files=$__ATP_ROOT/$DATA/val.parquet \
  data.prompt_key=prompt data.reward_fn_key=data_source \
  data.train_batch_size=$BATCH data.max_prompt_length=$MAXPROMPT data.max_response_length=$MAXRESP \
  data.filter_overlong_prompts=False data.truncation=left \
  actor_rollout_ref.model.path=$MODEL $COLD \
  actor_rollout_ref.model.use_shm=False actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.lora_rank=$LORA_RANK actor_rollout_ref.model.lora_alpha=$LORA_ALPHA actor_rollout_ref.model.target_modules=all-linear \
  actor_rollout_ref.actor.optim.lr=1e-5 \
  actor_rollout_ref.actor.ppo_mini_batch_size=$MINI actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO \
  actor_rollout_ref.actor.use_kl_loss=True actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=True \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=$GMU \
  actor_rollout_ref.rollout.enforce_eager=True actor_rollout_ref.rollout.n=$ROLLN actor_rollout_ref.rollout.max_model_len=$MML \
  actor_rollout_ref.rollout.enable_chunked_prefill=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  custom_reward_function.path=$__ATP_ROOT/src/grpo/verl_apb_reward.py custom_reward_function.name=compute_score \
  trainer.logger=console trainer.project_name=atp_grpo trainer.experiment_name=$EXP \
  trainer.n_gpus_per_node=$NGPU trainer.nnodes=1 trainer.val_before_train=True \
  trainer.save_freq=$SAVEFREQ trainer.test_freq=$TESTFREQ trainer.total_epochs=$EPOCHS \
  trainer.default_local_dir=$OUT ${EXTRA:-}
echo "[run-apb] === main_ppo exited $? ==="
