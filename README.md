<div align="center">

# ATP: Agent Trajectory Probing

## Generate or Discriminate? Probing Language Models for Agent Trajectory Auditing

<p><img alt="Accepted at AAAI 2027" src="https://img.shields.io/badge/Accepted-AAAI%202027-101768?style=for-the-badge"></p>

<p><a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-3DA639?style=for-the-badge&amp;logo=opensourceinitiative&amp;logoColor=white"></a></p>

</div>

## 🔥 Updates

- 🔥 **Dec 3, 2026:** Released the ATP repository with the code, official scorers, and result files behind the main experiments of the paper.

## Overview

Auditing an LLM-agent trajectory asks *whether, where, and when* an execution goes wrong. Most existing auditors answer by **generating** a verdict: a strong or purpose-trained LLM reads the trajectory and autoregressively decodes a textual judgment, which is expensive to adapt and slow to run online.

**ATP (Agent Trajectory Probing)** is a probing-based alternative. A **frozen** LLM encodes the trajectory, and a small step-aligned **linear probe** predicts per-step failures directly from the hidden states, with no fine-tuning of the LLM and no autoregressive verdict decoding. We evaluate it in two native auditing regimes, *online causal-prefix auditing* on AgentForesight and *post-hoc dense step labeling* on AgentProcessBench, against prompted frontier judges and same-backbone SFT and GRPO auditors.

<div align="center"><img src="assets/fig2_paradigm.png" width="96%" alt="Generation-based versus probing-based auditing"></div>

## Key Highlights

- **A lightweight probing-based auditor.** Agent trajectory auditing is cast as a probing problem over LLM hidden states: a `Linear(D→3)` head on a frozen 3B to 8B backbone replaces autoregressive verdict generation.
- **Strong in both regimes.** The frozen probe outperforms or matches strong zero-shot prompted frontier auditors, including GPT-5.4 and DeepSeek-V4-Pro, on online auditing (AgentForesight) and post-hoc dense step labeling (AgentProcessBench), and is the strongest same-backbone method on AgentProcessBench StepAcc.
- **Favorable accuracy-cost trade-off.** Relative to same-backbone per-prefix SFT, ATP uses about 90x less adaptation compute and 31-47x lower end-to-end inference latency (48-61x with first-alarm stopping). A confidence-gated ATP-to-SFT cascade recovers most of the accuracy gap at less than one-third of SFT's latency.
- **A genuine failure signal.** Shortcut controls and sparse-autoencoder analysis show the probed signal is sparse, functionally involved in the probe's failure score, and temporally aligned with failure onset.

## Benchmarks

| Benchmark | Regime | Test split | Metrics | Source |
|---|---|---|---|---|
| **AgentForesight (AF)** | Online causal-prefix auditing: the auditor sees only a prefix and alarms at the decisive error step | 332 trajectories (169 safe, 163 unsafe) | Exact-F1, Precision, Recall, ASS, FAR (official strict scorer) | [ZBox008003/AFTraj](https://huggingface.co/datasets/ZBox008003/AFTraj), [ZBox1005/AgentForesight](https://github.com/ZBox1005/AgentForesight) |
| **AgentProcessBench (APB)** | Post-hoc dense step labeling: per-step ternary {−1, 0, +1} labels over a completed trajectory | 294 matched trajectories (from a 300-trajectory held-out split) | StepAcc, FirstErrAcc | [RUCBM/AgentProcessBench](https://github.com/RUCBM/AgentProcessBench) |
| **Who&When (WW)** | Cross-framework check: AF-trained auditors applied without WW supervision | 166 trajectories within the 80-step budget | Exact localization | [Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When), [ag2ai/Agents_Failure_Attribution](https://github.com/ag2ai/Agents_Failure_Attribution) |

## Installation

```bash
git clone https://github.com/Leezekun/ATP.git
cd ATP
pip install -r requirements.txt
```

Python 3.11. Key pins:
  - `torch==2.5.1+cu121`
  - `transformers==5.8.1`
  - `peft==0.19.1`
  - `scikit-learn==1.8.0`
  - `numpy==1.26.4`
  - `openai==2.36.0`

The `openai` client is used only for the frontier API judges. The GRPO baseline additionally needs `verl` (v0.8.0) and `vllm`, installed separately by `src/grpo/build_verl_env.sh`.

All commands are run from the repository root, and every path is relative to it. For gated
backbones set `HF_TOKEN`. For the frontier API judges set `OPENAI_API_KEY` (optionally
`OPENAI_BASE_URL`) and `OPENROUTER_API_KEY` in the environment or a local `.env`. No key is stored
in the repository.

## Data and models

| What | Where it goes | Source |
|---|---|---|
| AgentForesight corpus (AFTraj) | `data/aftraj/` | [huggingface.co/datasets/ZBox008003/AFTraj](https://huggingface.co/datasets/ZBox008003/AFTraj) (code: [github.com/ZBox1005/AgentForesight](https://github.com/ZBox1005/AgentForesight)) |
| AgentProcessBench corpus and scorer | `external/apb/` | [github.com/RUCBM/AgentProcessBench](https://github.com/RUCBM/AgentProcessBench) (provides `eval/llm_annotation.py`) |
| Who&When corpus | `data/whoandwhen/` | [huggingface.co/datasets/Kevin355/Who_and_When](https://huggingface.co/datasets/Kevin355/Who_and_When) (code: [github.com/ag2ai/Agents_Failure_Attribution](https://github.com/ag2ai/Agents_Failure_Attribution)) |
| Backbones | HuggingFace hub, via `HF_TOKEN` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) |
| Qwen-Scope sparse autoencoder for Qwen3-8B (layer 20 is used) | `models/qwen_scope/` | [Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50](https://huggingface.co/Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50) |
| `verl` (GRPO baseline only) | `external/verl/` | [github.com/volcengine/verl](https://github.com/volcengine/verl), v0.8.0 |
| Unified trajectories and cached hidden states | `unified/`, `features/` | produced by the pipeline below (hundreds of GB) |

`data/`, `unified/`, `features/`, `external/` and `models/` are obtained or produced locally and are
not shipped. Trained LoRA adapters are not shipped either, only the predictions they produced.

## Main Results

<div align="center"><img src="assets/main_table.png" width="98%" alt="Main results on AgentForesight and AgentProcessBench"></div>

Frozen ATP exceeds every zero-shot frontier judge in AgentForesight Exact-F1 and is the strongest same-backbone method on AgentProcessBench StepAcc. Against same-backbone per-prefix SFT it trades roughly 10-13 Exact-F1 online for a far lower adaptation and inference cost:

<p align="center">
  <img src="assets/fig1_cost_frontier.png" width="520" alt="ATP on the AgentForesight online auditing frontier: Exact-F1 against training compute and inference latency">
</p>
<p align="center"><em>ATP lies on the low-cost side of the AgentForesight online auditing frontier (Figure 1 of the paper). Relative to same-backbone SFT, ATP uses about 90x less training compute and 31-47x lower inference latency (48-61x with first-alarm stopping).</em></p>

### Where each row comes from

`{bb}` ∈ {`qwen3-8b`, `qwen2.5-7b`, `llama3.2-3b`}. ATP rows report 3-seed mean ± population std.

| Row of the main table | Code | Result file |
|---|---|---|
| ATP | `scripts/atp_std.py` | `results/atp_std_{bb}.json` |
| SFT-then-ATP | `scripts/sft_probe_full.py` (AF), `scripts/sft_probe_apb.py` (APB) | `results/r6_sft_probe_{bb}_full.json`, `results/r6_sft_probe_apb_{bb}_full.json` |
| End-to-end ATP | `scripts/e2e_atp_full.py` (AF), `scripts/e2e_atp_apb.py` (APB) | `results/r6_e2e_atp_{bb}_full.json`, `results/r6_e2e_atp_apb_{bb}_full.json` |
| Prompting (AF) | `scripts/rescore_af_strict.py` | `results/r2_af_baselines_online_strict.json` |
| per-prefix SFT (AF) | `scripts/rescore_af_strict.py` | `results/r2_af_baselines_online_strict.json`; predictions `results/phase2/sftprefix_*_online/` |
| Frontier judges (AF) | `scripts/api_online_af.py` + `src/eval/af_metrics_official.py` | `results/phase2/apionline_*/online.jsonl` |
| Prompting (APB) | `scripts/apb_samebackbone_on294.py` | `results/apb_samebackbone_on294.json`; predictions `results/phase_b/prompt_*/preds.jsonl` |
| Frontier judges (APB) | `scripts/apb_judges_on_testsplit.py` | `results/apb_judges_on_300test.json`; predictions `results/phase_b/judge_*/preds.jsonl` |
| trajectory SFT (APB) | `scripts/score_grpo_apb.py` | `results/grpo_verl/apb_sft_eval_scores.txt`; predictions `results/phase_b/*apb12288*/preds.jsonl` |
| GRPO (Appendix) | `scripts/eval_af_rl_sharded.sh` (AF), `scripts/score_grpo_apb.py` (APB) | `results/grpo_verl/rl_eval/af*_metrics.json`, `results/grpo_verl/apb*_valbest_scores.txt` |

## Reproducing the main experiments

The pipeline is: **convert** each benchmark to a unified trajectory format, **extract** frozen
hidden states, **train / evaluate** the step-aligned probe, then **score** with the official metric.
The two scorers, `src/eval/af_metrics_official.py` (AgentForesight and Who&When) and
`src/eval/apb_metrics_official.py` (AgentProcessBench), are the single source of truth for every
metric. Run either file directly to execute its built-in unit tests.

### 1. Convert benchmarks

```bash
python src/converters/run_all.py
# -> unified/{af,apb,ww}.{train,val,test}.jsonl
```

### 2. Extract frozen hidden states

One forward pass per trajectory on the frozen backbone, caching per-step hidden states of all
layers into an `.npz`:

```bash
python src/probing/extract_hidden.py unified/af.train.jsonl features/qwen2.5-7b_sel/af.train.npz --gpu 0
# all backbones x all datasets, sharded across GPUs:
bash src/probing/run_g1_extract_multi_backbone.sh
```

The probe trainers read AF features from `features/{bb}_sel/af.{train2,val,test}.npz` and APB
features from `features/{bb}_apb/apb.{train.shard0,train.shard1,test}.npz`. The driver scripts
under `src/probing/run_g1_*.sh` and `scripts/slice_for_downstream.py` wire the raw extraction
outputs into that layout.

### 3. Train and evaluate the ATP probe

The headline ATP row (frozen backbone, val-selected layer, 3 seeds, AF and APB together):

```bash
python scripts/atp_std.py --bb qwen3-8b --device cuda:0
# -> results/atp_std_qwen3-8b.json
#    AF  Exact-F1/P/R/ASS/FAR   72.01 / 83.35 / 63.39 / 0.15 / 4.73   (3-seed mean)
#    APB StepAcc/FirstErrAcc    75.63 / 45.92
```

The protocol is leakage-free: train on `train2`, select the epoch on `val`, report `test` at the
val-best epoch. The general-purpose trainers are `scripts/main_af.py` (online AF probe, use
`--arch logreg` for the paper's linear probe) and `scripts/main_apb_alllayer.py` (post-hoc APB
probe).

The two adapted-backbone variants of the main table read hidden states of the SFT'd backbone
(`scripts/sft_probe_full.py` for AF, `scripts/sft_probe_apb.py` for APB) or train the LoRA backbone
and the probe head jointly (`scripts/e2e_atp_full.py`, `scripts/e2e_atp_apb.py`).

### 4. Baselines

| Baseline | Run | Score |
|---|---|---|
| Prompted auditor (local backbone) | `src/baselines/run_local_prompt.py`, `src/baselines/run_prompt_online.py` | `scripts/rescore_af_strict.py` (AF), `scripts/apb_samebackbone_on294.py` (APB) |
| Frontier API judges | `scripts/api_online_af.py` (AF online), `scripts/apb_judge.py` (APB) | `scripts/rescore_af_strict.py`, `scripts/apb_judges_on_testsplit.py` |
| Supervised fine-tuning (LoRA) | `src/sft/prepare_data*.py`, `src/sft/train_lora.py`, `scripts/sft_eval.py` | `scripts/rescore_af_strict.py` (AF), `scripts/score_grpo_apb.py` (APB) |
| RL (GRPO) | `scripts/build_af_sel_grpo_data.py`, `scripts/build_apb_aligned_val.py`, then `src/grpo/` with `verl` | `scripts/eval_af_rl_sharded.sh` (AF), `scripts/score_grpo_apb.py` (APB) |

### 5. Cost, latency and cascade

`src/eval/compute_costs.py` does the FLOPs accounting (`results/COST.json`), `scripts/latency_bench.py`
times cached ATP inference against SFT decoding (`results/r6_latency_bench_{bb}.json`), and
`scripts/cascade_threshold.py` evaluates the confidence-gated ATP-to-SFT cascade
(`results/r6_cascade_threshold.json`).

### 6. Who&When cross-framework check

`scripts/ww_transfer.py` applies the AF-trained probe to Who&When without any Who&When supervision
(`results/ww_transfer_{bb}.json`), and `scripts/ww_table.py` assembles every auditor into
`results/ww_table.json` from the bundled predictions.

### 7. Sparse-autoencoder analysis

`scripts/sae_lr_curve.py` measures how well top-K / random-K SAE features recover the probe
(`results/sae_recoverability.json`), `scripts/sae_intervene.py` ablates them
(`results/sae_intervention.json`), and `scripts/sae_temporal.py` aligns the probe's failure
probability and the top features to the gold failure step (`results/sae_temporal.json`), all with
`src/sae/` on Qwen3-8B.

## Repository Structure

```
ATP/
├── README.md
├── LICENSE
├── requirements.txt          # pinned dependencies (Python 3.11)
├── src/                      # library code
│   ├── converters/           # benchmark -> unified trajectory format (+ split/verify helpers)
│   ├── probing/              # extract frozen hidden states; train + aggregate the step-aligned probe
│   ├── eval/                 # official strict scorers (af/apb_metrics_official.py) + aggregators
│   ├── sft/                  # same-backbone SFT baselines (data prep, LoRA training, inference)
│   ├── grpo/                 # same-backbone RL (GRPO) baselines
│   ├── sae/                  # sparse-autoencoder analysis
│   ├── baselines/            # prompted-auditor baselines (local + frontier API judges)
│   └── af_compat/            # AF-native prompt / metric / render compatibility layer
├── scripts/                  # 26 drivers, one per experiment (see above)
├── results/                  # result files behind the main table
│   ├── phase2/               # online AF predictions: frontier API judges and per-prefix SFT
│   ├── phase_b/              # APB predictions: trajectory-SFT, prompting, judges
│   ├── baselines/            # Who&When predictions of the prompted and frontier auditors
│   ├── ww_sft_zeroshot/      # Who&When predictions of the AF-trained SFT
│   └── grpo_verl/            # GRPO training logs and checkpoint scores
└── assets/
    ├── fig2_paradigm.png     # Figure 2: generation-based vs probing-based auditing
    ├── main_table.png        # Table 1
    └── fig1_cost_frontier.png# Figure 1: cost frontier
```

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The benchmark corpora
(AgentForesight, AgentProcessBench, Who&When) and the backbone weights remain under their
respective upstream licenses.
