#!/bin/bash
__ATP_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]:-$0}")")/../.." && pwd)"  # repo root (self-locating)
# Build the dedicated `verl` conda env (py3.12 / torch2.8+cu128 / vllm0.11 / verl v0.8.0).
# Decoupled from grpo_vllm: verl owns its own torch/vllm; eval loads the exported checkpoint
# independently, so the GRPO output stays a portable HF adapter. NO nvcc on box -> flash-attn
# MUST be the prebuilt cp312 wheel. Install order is load-bearing: vllm FIRST (pins torch),
# verl LAST with --no-deps (so it cannot clobber the vllm-pinned torch).
set -uo pipefail
LOG() { echo "[build $(date -u +%H:%M:%S)] $*"; }

# 0) verl source at v0.8.0 (tag already fetched locally)
LOG "checkout verl v0.8.0"
git -C $__ATP_ROOT/external/verl checkout -q v0.8.0 || { LOG "FATAL checkout"; exit 1; }
git -C $__ATP_ROOT/external/verl describe --tags

# 1) fresh env
conda activate base || { LOG "FATAL conda"; exit 1; }
if conda env list | grep -qE "/envs/verl$"; then
  LOG "env 'verl' already exists -> reuse"
else
  LOG "conda create -n verl python=3.12"
  conda create -y -q -n verl python=3.12 || { LOG "FATAL create"; exit 1; }
fi
conda activate verl
python -c "import sys; print('python', sys.version.split()[0])"

# 2) inference stack FIRST: vllm==0.11.0 pulls torch 2.8.0+cu128 / torchvision / torchaudio / xformers
LOG "pip install vllm==0.11.0 (pulls torch2.8+cu128; big download)"
pip install --no-cache-dir "vllm==0.11.0" || { LOG "FATAL vllm"; exit 1; }
python -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available(),torch.cuda.get_device_capability())" || { LOG "FATAL torch import"; exit 1; }

# 3) verl deps. HARD PINS (learned the hard way):
#    transformers <5  : 5.x renames tokenizer->TokenizersBackend & drops all_special_tokens_extended
#                       -> vllm0.11 get_cached_tokenizer AttributeError at engine init.
#    peft ==0.17.1    : 0.19.1's _maybe_shard_state_dict_for_tp imports EmbeddingParallel (absent in
#                       transformers 4.57) -> native lora_adapter_path cold-start ImportError-crashes.
#    tensorboard      : verl imports it even with trainer.logger=console.
#    numpy>=2         : vllm0.11 wants it (verl tag pins <2 but runs fine with 2.x).
LOG "pip install verl deps (transformers<5 + peft==0.17.1 pinned)"
pip install --no-cache-dir "transformers[hf_xet]>=4.55.2,<5.0" "peft==0.17.1" accelerate datasets hf-transfer \
  tensorboard "numpy>=2.0.0" "pyarrow>=15.0.0" pandas "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata \
  "ray[default]" codetiming hydra-core pylatexenc wandb dill pybind11 liger-kernel mathruler \
  tqdm "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" \
  "grpcio>=1.62.1" || { LOG "FATAL deps"; exit 1; }

# 4) flash-attn prebuilt wheel (cp312 cu12torch2.8 cxx11abiFALSE). NON-fatal: fall back to sdpa.
WHL=flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
LOG "fetch + install flash-attn prebuilt wheel"
wget -nv -P /tmp "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/${WHL}" \
  && pip install --no-cache-dir "/tmp/${WHL}" \
  && python -c "import flash_attn;print('flash_attn',flash_attn.__version__)" \
  && LOG "flash_attn OK" || LOG "WARN flash_attn unavailable -> smoke must use attn_implementation=sdpa"

# 5) verl LAST, --no-deps (cannot override vllm-pinned torch)
LOG "pip install --no-deps -e $__ATP_ROOT/external/verl"
pip install --no-cache-dir --no-deps -e $__ATP_ROOT/external/verl || { LOG "FATAL verl install"; exit 1; }
python -c "import verl; print('verl', getattr(verl,'__version__','?'), 'import OK')" || { LOG "FATAL verl import"; exit 1; }

LOG "=== BUILD DONE ==="
