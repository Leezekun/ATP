"""Phase 6 T2: Split AF features into train_p6 / val_p6 by id.

After T1 (make_af_val_split.py) produced unified/af.{train_p6,val_p6}.jsonl,
we need to mirror that split in every AF feature cache so existing training
scripts can consume `--train features/.../af.train_p6.npz --val features/.../af.val_p6.npz`
without code change.

Three flavors of cache:
  (a) monolithic NPZ (qwen2.5-7b, qwen2.5-7b-ao, qwen2.5-7b-m4)
       af.train.shard0.npz + af.train.shard1.npz  ->  af.train_p6.npz + af.val_p6.npz
  (b) per-trajectory dir (qwen2.5-7b-ba)
       af.train.shard{0,1}/*.npz  ->  af.train_p6/ + af.val_p6/  (symlink by id)

Usage:
  python src/converters/split_af_features_p6.py
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

UNIFIED = Path("unified")
FEAT_ROOT = Path("features")


def load_id_sets() -> tuple[set[str], set[str]]:
    train_ids = {json.loads(l)["id"] for l in open(UNIFIED / "af.train_p6.jsonl")}
    val_ids = {json.loads(l)["id"] for l in open(UNIFIED / "af.val_p6.jsonl")}
    overlap = train_ids & val_ids
    assert not overlap, f"train/val id overlap: {len(overlap)}"
    return train_ids, val_ids


def split_monolithic(cache_dir: Path, train_ids: set[str], val_ids: set[str]):
    """Load all shard NPZs, filter by id, save af.train_p6.npz + af.val_p6.npz.

    Memory-efficient: explicit gc after each load + after each write, to avoid
    OOM when processing the m4 cache (~130 GB uncompressed in RAM peak).
    """
    import gc
    shards = sorted(cache_dir.glob("af.train.shard*.npz"))
    if not shards:
        print(f"  no shards in {cache_dir}, skipping")
        return
    print(f"  loading {len(shards)} shards from {cache_dir}")

    all_step_hs, all_step_mask, all_metas = [], [], []
    for p in shards:
        print(f"    loading {p.name}...")
        d = np.load(p, allow_pickle=True)
        all_step_hs.append(d["step_hs"])
        all_step_mask.append(d["step_mask"])
        all_metas.extend(d["metas"].tolist())
        del d
        gc.collect()

    print(f"    concatenating...")
    step_hs = np.concatenate(all_step_hs, axis=0)
    del all_step_hs; gc.collect()
    step_mask = np.concatenate(all_step_mask, axis=0)
    del all_step_mask; gc.collect()
    n = len(all_metas)
    assert step_hs.shape[0] == n, f"{step_hs.shape[0]} vs {n}"
    print(f"    {n} traj, step_hs {step_hs.shape} ({step_hs.nbytes/1e9:.1f} GB)")

    train_idx = [i for i, m in enumerate(all_metas) if m["id"] in train_ids]
    val_idx = [i for i, m in enumerate(all_metas) if m["id"] in val_ids]
    n_unmatched = n - len(train_idx) - len(val_idx)
    print(f"    train_p6: {len(train_idx)}, val_p6: {len(val_idx)}, unmatched (skipped traj): {n_unmatched}")

    # Write train_p6 first, then explicit gc before val_p6 to keep RAM low
    out_train = cache_dir / "af.train_p6.npz"
    train_step_hs = step_hs[train_idx]
    train_step_mask = step_mask[train_idx]
    train_metas = np.array([all_metas[i] for i in train_idx], dtype=object)
    print(f"    saving {out_train.name} ...")
    np.savez_compressed(out_train, step_hs=train_step_hs, step_mask=train_step_mask, metas=train_metas)
    print(f"    wrote {out_train} ({out_train.stat().st_size / 1e9:.1f} GB)")
    del train_step_hs, train_step_mask, train_metas
    gc.collect()

    out_val = cache_dir / "af.val_p6.npz"
    val_step_hs = step_hs[val_idx]
    val_step_mask = step_mask[val_idx]
    val_metas = np.array([all_metas[i] for i in val_idx], dtype=object)
    print(f"    saving {out_val.name} ...")
    np.savez_compressed(out_val, step_hs=val_step_hs, step_mask=val_step_mask, metas=val_metas)
    print(f"    wrote {out_val} ({out_val.stat().st_size / 1e9:.1f} GB)")
    del val_step_hs, val_step_mask, val_metas, step_hs, step_mask, all_metas
    gc.collect()


def split_per_trajectory(cache_root: Path, train_ids: set[str], val_ids: set[str]):
    """For BA cache: symlink per-traj .npz files into af.train_p6/ + af.val_p6/."""
    shard_dirs = sorted(cache_root.glob("af.train.shard*"))
    if not shard_dirs:
        print(f"  no shard dirs in {cache_root}, skipping")
        return
    print(f"  scanning {len(shard_dirs)} shard dirs in {cache_root}")

    out_train = cache_root / "af.train_p6"
    out_val = cache_root / "af.val_p6"
    out_train.mkdir(exist_ok=True)
    out_val.mkdir(exist_ok=True)

    n_train, n_val, n_skip = 0, 0, 0
    for shard in shard_dirs:
        for npz_path in sorted(shard.glob("*.npz")):
            d = np.load(npz_path, allow_pickle=True)
            meta = d["meta"].item() if hasattr(d["meta"], "item") else d["meta"].tolist()
            traj_id = meta["id"]
            # Use a stable name = traj_id-derived (the original idx-based filename
            # is shard-local, so we rename to e.g. {traj_id}.npz which is globally unique)
            dst_name = npz_path.name  # keep original name; symlink works since dirs differ
            # But same name might collide across shards in target dir. Prefix with shard.
            shard_tag = shard.name.split(".shard")[-1]  # "0" or "1"
            dst_name = f"shard{shard_tag}_{npz_path.name}"
            if traj_id in train_ids:
                dst = out_train / dst_name
                n_train += 1
            elif traj_id in val_ids:
                dst = out_val / dst_name
                n_val += 1
            else:
                n_skip += 1
                continue
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(npz_path.resolve())

    print(f"  train_p6: {n_train} symlinks -> {out_train}")
    print(f"  val_p6:   {n_val} symlinks -> {out_val}")
    print(f"  unmatched (skipped traj): {n_skip}")


def main():
    train_ids, val_ids = load_id_sets()
    print(f"loaded {len(train_ids)} train_p6 ids, {len(val_ids)} val_p6 ids\n")

    # (a) Monolithic NPZ caches
    for sub in ["qwen2.5-7b", "qwen2.5-7b-ao", "qwen2.5-7b-m4"]:
        cache_dir = FEAT_ROOT / sub
        if not cache_dir.exists():
            continue
        print(f"--- {sub} (monolithic) ---")
        split_monolithic(cache_dir, train_ids, val_ids)
        print()

    # (b) BA per-trajectory dir
    print("--- qwen2.5-7b-ba (per-traj) ---")
    split_per_trajectory(FEAT_ROOT / "qwen2.5-7b-ba", train_ids, val_ids)


if __name__ == "__main__":
    main()
