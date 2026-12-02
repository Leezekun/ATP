"""latency_bench.py — measure REAL latency components for online AF auditing:
  M      = prefill/encoding time (shared by ATP and SFT)
  N_atp  = ATP head/GRU readout time on the cached hidden states (should be ~negligible)
  N_sft  = SFT autoregressive decode time (generate the verdict)
Then real per-trajectory latency = (M + N_atp) vs (M + N_sft), under (1) no cross-step cache and (2) with cache.

Per-traj AF numbers (measured earlier): n_steps=11.5, L_full=1830 tok (cache prefill), Sum_prefix=18381 tok (no-cache),
SFT decode tokens/traj avg_gen (q3 272, 7b/3b 514). out: results/r6_latency_bench.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CFG = {"qwen3-8b": ("Qwen/Qwen3-8B", 1830, 18381, 11.5, 272),
       "qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", 1832, 18416, 11.5, 514),
       "llama3.2-3b": ("meta-llama/Llama-3.2-3B-Instruct", 1789, 18054, 11.5, 514)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bb", default="qwen3-8b"); ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--avg-gen", type=float, default=None,
                    help="override CFG decode tokens/traj (e.g. thinking-ON re-measure, 2026-07-05)")
    a = ap.parse_args()
    dev = a.device; mid, L_full, sum_prefix, n_steps, avg_gen = CFG[a.bb]
    if a.avg_gen is not None: avg_gen = a.avg_gen
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16, device_map={"": dev},
                                                 trust_remote_code=True, attn_implementation="sdpa").eval()
    V = model.config.vocab_size; H = model.config.hidden_size
    g = torch.Generator(device="cpu").manual_seed(0)

    @torch.no_grad()
    def prefill_time(T):
        ids = torch.randint(0, V, (1, T), generator=g).to(dev)
        for _ in range(2):  # warmup
            model(input_ids=ids, use_cache=False); torch.cuda.synchronize(dev)
        ts = []
        for _ in range(a.reps):
            torch.cuda.synchronize(dev); t0 = time.perf_counter()
            model(input_ids=ids, use_cache=False); torch.cuda.synchronize(dev)
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    # prefill timing at several sizes -> fit M(T) = a0 + b*T
    sizes = [128, 256, 512, 1024, 2048]
    pt = {T: prefill_time(T) for T in sizes}
    Ts = np.array(sizes, float); ys = np.array([pt[T] for T in sizes])
    b, a0 = np.polyfit(Ts, ys, 1)  # y = b*T + a0
    M_of = lambda T: a0 + b * T
    M_cache = M_of(L_full)                      # one pass over full traj (cache: each token once)
    M_nocache = n_steps * a0 + b * sum_prefix   # re-prefill growing prefix each step

    # decode per-token: prefill L_full then generate G tokens with KV cache
    @torch.no_grad()
    def decode_per_token(G=128):
        ids = torch.randint(0, V, (1, L_full), generator=g).to(dev)
        for _ in range(1):
            model.generate(input_ids=ids, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize(dev)
        ts = []
        for _ in range(3):
            torch.cuda.synchronize(dev); t0 = time.perf_counter()
            model.generate(input_ids=ids, max_new_tokens=G, min_new_tokens=G, do_sample=False,
                           eos_token_id=None, pad_token_id=tok.eos_token_id)   # force exactly G decode steps
            torch.cuda.synchronize(dev); ts.append(time.perf_counter() - t0)
        gen_total = float(np.median(ts))
        return (gen_total - M_cache) / G        # subtract the one prefill, per-token decode
    dpt = decode_per_token()
    N_sft = dpt * avg_gen                        # decode all verdict tokens (cache-independent)

    # N_atp: linear head over n_steps hidden states (matmul) — measure
    @torch.no_grad()
    def head_time():
        h = torch.randn(int(round(n_steps)), H, device=dev, dtype=torch.bfloat16)
        W = torch.randn(H, 3, device=dev, dtype=torch.bfloat16)
        for _ in range(3): (h @ W); torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(50): (h @ W)
        torch.cuda.synchronize(dev); return (time.perf_counter() - t0) / 50
    N_atp = head_time()

    res = {"bb": a.bb, "H": H, "prefill_fit": {"a0_s": a0, "b_s_per_tok": b}, "prefill_pts": pt,
           "decode_per_token_s": dpt, "M_cache_s": M_cache, "M_nocache_s": M_nocache,
           "N_atp_s": N_atp, "N_sft_s": N_sft, "avg_gen": avg_gen, "n_steps": n_steps,
           "L_full": L_full, "sum_prefix": sum_prefix}
    # real per-traj latency and ratios
    for reg, M in [("cache", M_cache), ("nocache", M_nocache)]:
        atp = M + N_atp; sft = M + N_sft
        res[f"{reg}_ATP_lat_s"] = atp; res[f"{reg}_SFT_lat_s"] = sft; res[f"{reg}_ratio"] = sft / atp
    json.dump(res, open(f"results/r6_latency_bench_{a.bb}.json", "w"), indent=2)
    print(f"[{a.bb}] prefill: {b*1e3:.3f} ms/tok + {a0*1e3:.1f} ms ovh | decode: {dpt*1e3:.2f} ms/tok")
    print(f"  M_cache={M_cache*1e3:.0f}ms  M_nocache={M_nocache*1e3:.0f}ms  N_atp={N_atp*1e6:.1f}us  N_sft={N_sft*1e3:.0f}ms (gen={avg_gen})")
    print(f"  CACHE  : ATP={ (M_cache+N_atp)*1e3:.0f}ms  SFT={(M_cache+N_sft)*1e3:.0f}ms  ratio={(M_cache+N_sft)/(M_cache+N_atp):.1f}x")
    print(f"  NOCACHE: ATP={(M_nocache+N_atp)*1e3:.0f}ms  SFT={(M_nocache+N_sft)*1e3:.0f}ms  ratio={(M_nocache+N_sft)/(M_nocache+N_atp):.1f}x")


if __name__ == "__main__":
    main()
