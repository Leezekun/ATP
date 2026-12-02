# 3B / 7B / 8B GRPO — multi-GPU run guide

> Multi-GPU GRPO has two prerequisites: (1) `/dev/shm` must be large enough (≥16G, see §0), and
> (2) the run scripts already set `NCCL_P2P_DISABLE=1` (avoids a P2P deadlock on PCIe without
> NVLink). Run on genuinely idle GPUs.

## 0. Pre-flight check (once per new session, from the repository root)
```bash
df -h /dev/shm                       # need >=16G. If too small (e.g. 64M): start the container with
                                     #   --shm-size=16g, or remount where permitted:
                                     #   sudo mount -o remount,size=16g /dev/shm
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader   # pick cards with <800MiB used
conda activate verl                  # verl / vllm environment (see src/grpo/build_verl_env.sh)
python -c "import verl,vllm;print('verl ok, vllm',vllm.__version__)"
```

> **GPU count**: AF/APB 3B = **1 GPU**; 7B/8B = **4 GPUs** (FSDP sharding, single-card OOM otherwise).
> Prefer 4 cards in the same NUMA group (0-3 or 4-7); crossing NUMA also works (SHM goes through host
> RAM) but is slightly slower. `NCCL_P2P_DISABLE=1` is exported inside the scripts, no need to add it
> on the command line.

## 1.0 AF 3B (Llama-3.2-3B-Instruct) — single GPU
```bash
GPUS=1 NGPU=1 GMU=0.40 \
MODEL=meta-llama/Llama-3.2-3B-Instruct \
DATA=data/verl/af_sel \
BATCH=32 MINI=16 MICRO=2 ROLLN=8 EPOCHS=1 SAVEFREQ=10 TESTFREQ=5 \
EXP=af3b_p6_pure_base \
setsid -f bash src/grpo/run_verl_af.sh > results/grpo_verl/af3b_p6_pure_base.log 2>&1
```

## 1. AF 7B (Qwen2.5-7B-Instruct) — same backbone as AF SFT-7B (4 GPUs)
`data/verl/af_sel` uses the same train2(1555) / val(389) split as the ATP probe. FSDP sharding across
4 GPUs relieves the per-card memory pressure for 7B. Use 4 idle cards (e.g. 4,5,6,7).
```bash
GPUS=4,5,6,7 NGPU=4 GMU=0.45 \
MODEL=Qwen/Qwen2.5-7B-Instruct \
DATA=data/verl/af_sel \
BATCH=32 MINI=16 MICRO=1 ROLLN=8 EPOCHS=2 SAVEFREQ=10 TESTFREQ=5 \
EXP=af7b_p6_pure_base \
setsid -f bash src/grpo/run_verl_af.sh > results/grpo_verl/af7b_p6_pure_base.log 2>&1
```

## 2. AF 8B (Qwen3-8B) — same backbone as AF SFT-8B (4 GPUs)
Note on the Qwen3 thinking format: the SFT target is `<think>…</think><answer>…</answer>`. Under
pure-base GRPO the reward's format gate pushes the model to learn the format, so after launching
check the log that the reward is not stuck at −1 (format entirely failing); if it is, adjust the
reward or template.
```bash
GPUS=4,5,6,7 NGPU=4 GMU=0.45 \
MODEL=Qwen/Qwen3-8B \
DATA=data/verl/af_sel \
BATCH=32 MINI=16 MICRO=1 ROLLN=8 EPOCHS=2 SAVEFREQ=10 TESTFREQ=5 \
EXP=af8b_p6_pure_base \
setsid -f bash src/grpo/run_verl_af.sh > results/grpo_verl/af8b_p6_pure_base.log 2>&1
```

## 3. APB 3B (Llama-3.2-3B) — aligned-val (single GPU)
> The APB val split is aligned: use the **per-backbone** directory `data/verl/apb_{llama,q25,q3}`,
> whose val equals that backbone's ATP-probe `val_keys` (see `scripts/build_apb_aligned_val.py`).
```bash
GPUS=1 NGPU=1 GMU=0.35 \
MODEL=meta-llama/Llama-3.2-3B-Instruct \
DATA=data/verl/apb_llama \
BATCH=8 MINI=8 MICRO=1 ROLLN=8 EPOCHS=2 SAVEFREQ=10 TESTFREQ=5 \
EXP=apb3b_alignedval_pure_base \
setsid -f bash src/grpo/run_verl_apb.sh > results/grpo_verl/apb3b_alignedval_pure_base.log 2>&1
```

## 4. APB 7B / 8B — (optional) needs an APB SFT 7B/8B first for a same-backbone comparison (4 GPUs)
The bundled APB SFT covers only 3B (`sft_apb12288_llama32-3b`). For a meaningful APB RL comparison at
7B/8B, first train an APB trajectory-SFT at that size. The aligned-val directories are ready: 7B uses
`data/verl/apb_q25`, 8B uses `data/verl/apb_q3`. Command template (context length 13824 requires
4-GPU sharding):
```bash
GPUS=4,5,6,7 NGPU=4 GMU=0.40 \
MODEL=<7B or 8B snapshot> DATA=data/verl/apb_q25   # for 8B use apb_q3 + the 8B snapshot \
BATCH=8 MINI=8 MICRO=1 ROLLN=8 EPOCHS=2 SAVEFREQ=10 TESTFREQ=5 \
EXP=apb7b_alignedval_pure_base \
setsid -f bash src/grpo/run_verl_apb.sh > results/grpo_verl/apb7b_alignedval_pure_base.log 2>&1
```

## 5. Monitoring / evaluation (same container)
- Read training logs: `results/grpo_verl/{exp}.log` (reward / loss / val acc / `step:N - ...` metric rows).
- AF eval: val-best ckpt -> `src/sft/inference_lora_hf_online.py` (add `--enable-thinking` for Qwen3) -> `src/eval/af_metrics_official`.
- APB eval: `scripts/score_grpo_apb.py <preds> <label>` (matched-294).

## Tips
- If warmup OOMs on multi-GPU: append `EXTRA='actor_rollout_ref.rollout.max_num_seqs=16'`.
- Still tight: append `EXTRA='... actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True'`.
- Discipline: only use cards with <800MiB used, launch with `setsid -f`, and kill processes by exact PID/PGID only.
- Smoke test: `smoke_p6_2card` (2-GPU 3B, `total_training_steps=3`) exercises the full multi-GPU path (FSDP collective + Ray env passthrough + vLLM colocate).
