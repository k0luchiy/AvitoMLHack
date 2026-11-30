"""Inductive Semantic IDs (RQ-KMeans), cluster statistics, IQP transitions, and sid_cf (sid1)."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from loguru import logger

from ..core.paths import feature_dir, work_dir
from ..loaders.embeddings import load_embeddings
from ..loaders.reader import explode_candidates, impression_files
from .item_stats import msk_timestamp

N_CATEGORIES = 54  # known categories 0..53
UNKNOWN_CATEGORY = 54
N_CAT_BUCKETS = 55
K1 = 64
K2 = 64
DIM = 128
N_P1 = N_CAT_BUCKETS * K1  # 3520
N_P2 = N_P1 * K2           # 225280
N_EVENT_TYPES = 11         # 0..10 (unknown -> 0)

EPS = 1e-6
SID_DECAY = 0.95
_DECAY_POWERS = SID_DECAY ** np.arange(512, dtype=np.float64)

P1_PRIOR_WEIGHT = 20.0
P2_PRIOR_WEIGHT = 15.0
IQP_CAT_SMOOTH = 1.0
IQP_CAT_PRIOR_WEIGHT = 55.0
IQP_P1_PRIOR_WEIGHT = 50.0
TOP_P1_TRANSITIONS = 128

_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

SID1_COLUMNS = [
    # 1. Cluster statistics (7)
    "sid_p1_ctr",
    "sid_p1_std",
    "sid_p2_ctr",
    "sid_p2_std",
    "sid_p2_pos_mean",
    "sid_p2_top10",
    "sid_p2_logn",
    # 2. Cluster co-visitation and IQP (7)
    "iqp_cat_max",
    "iqp_cat_mean",
    "iqp_cat_last",
    "sid_cf_sum",
    "sid_cf_max",
    "sid_cf_rec",
    "sid_same_p1_cnt",
    # 3. Within-feed context _dm and _rk (8, full feed FP32)
    "sid_p2_ctr_dm",
    "sid_p2_ctr_rk",
    "sid_cf_sum_dm",
    "sid_cf_sum_rk",
    "sid_cf_max_dm",
    "sid_cf_max_rk",
    "iqp_cat_max_dm",
    "iqp_cat_max_rk",
]
SID2_COLUMNS = [*SID1_COLUMNS, "sid_cf_mean", "sid_cf_rec_mean"]
COLUMNS = SID1_COLUMNS


def columns_for(version: str) -> list[str]:
    return SID2_COLUMNS if version == "sid2" else SID1_COLUMNS


_CONTEXT_BASE_COLS = ("sid_p2_ctr", "sid_cf_sum", "sid_cf_max", "iqp_cat_max")


# --- Paths & manifests ------------------------------------------------------------------------
def artifacts_dir() -> Path:
    path = work_dir() / "artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def rq_kmeans_path(version: str = "sid1") -> Path:
    return work_dir() / "artifacts" / f"rq_kmeans_{version}.npz"


def sid_stats_path(kind: str, until: str | None = None, version: str = "sid1") -> Path:
    name = f"{version}_full.parquet" if kind == "full" else f"{version}_until_{until}.parquet"
    return work_dir() / "artifacts" / name


def sid_train_from(version: str) -> str | None:
    """First MSK date with sid1 values in the train cache (None: not a sid1 version)."""
    path = feature_dir(version, "train") / "_manifest.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    return manifest.get("train_from") if manifest.get("kind") in ("sid1", "sid2") else None


# --- Bucketing & RQ-KMeans encoding -----------------------------------------------------------
def bucket_category(category: np.ndarray) -> np.ndarray:
    cat = np.asarray(category, dtype=np.int32)
    return np.where((cat >= 0) & (cat < N_CATEGORIES), cat, UNKNOWN_CATEGORY).astype(np.int32)


def bucket_event_type(event_type: np.ndarray) -> np.ndarray:
    ht = np.asarray(event_type, dtype=np.int32)
    return np.where((ht >= 0) & (ht < N_EVENT_TYPES), ht, 0).astype(np.int32)


def _l2_normalize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(x, axis=1)
    valid = np.all(np.isfinite(x), axis=1) & (norms > EPS)
    out = np.zeros_like(x, dtype=np.float32)
    if valid.any():
        out[valid] = x[valid] / norms[valid, None]
    return out, valid


def load_sid_artifacts(path: Path | None = None) -> dict:
    target = Path(path) if path is not None else rq_kmeans_path()
    if not target.exists():
        raise FileNotFoundError(f"{target}: run tools/fit_rq_kmeans.py first")
    with np.load(target, allow_pickle=False) as data:
        out: dict = {}
        for key in data.files:
            val = data[key]
            if val.ndim == 0:
                out[key] = val.item()
            else:
                out[key] = np.ascontiguousarray(val)
    return out


def _assign_nearest(x: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    c_norm2 = np.sum(centroids * centroids, axis=1)
    scores = 2.0 * (x @ centroids.T) - c_norm2[None, :]
    return np.argmax(scores, axis=1).astype(np.int32)


def encode_sid(emb_f32: np.ndarray, category_i32: np.ndarray, artifacts: dict) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic vectorized encoding into (p1, p2); invalid/zero vectors get (-1, -1)."""
    emb = np.asarray(emb_f32, dtype=np.float32)
    cats = np.asarray(category_i32, dtype=np.int32)
    if emb.ndim != 2 or cats.ndim != 1 or emb.shape[0] != cats.shape[0]:
        raise ValueError(f"Expected emb (N, D) and category (N,), got {emb.shape} and {cats.shape}")

    n = len(cats)
    p1 = np.full(n, -1, dtype=np.int32)
    p2 = np.full(n, -1, dtype=np.int32)
    if n == 0:
        return p1, p2

    norms = np.linalg.norm(emb, axis=1)
    valid = np.all(np.isfinite(emb), axis=1) & (norms > EPS)
    if not valid.any():
        return p1, p2

    v_idx = np.flatnonzero(valid)
    x = emb[v_idx].astype(np.float32, copy=True)
    if bool(artifacts.get("normalize_l1", True)):
        x /= norms[v_idx, None]

    c1 = np.asarray(artifacts["centroids_l1"], dtype=np.float32)
    if bool(artifacts.get("normalize_l1_centroids", False)):
        c1_norms = np.maximum(np.linalg.norm(c1, axis=-1, keepdims=True), EPS)
        c1 = c1 / c1_norms
    c2 = np.asarray(artifacts["centroids_l2"], dtype=np.float32)
    norm_res = bool(artifacts.get("normalize_residual", False))

    v_cats = bucket_category(cats[v_idx])
    order = np.argsort(v_cats, kind="stable")
    sorted_cats = v_cats[order]
    _, starts, counts = np.unique(sorted_cats, return_index=True, return_counts=True)

    for start, count in zip(starts, counts):
        sl = order[start : start + count]
        cat = int(sorted_cats[start])
        x_cat = x[sl]
        l1 = _assign_nearest(x_cat, c1[cat])
        res = x_cat - c1[cat, l1]
        if norm_res:
            r_norm = np.linalg.norm(res, axis=1, keepdims=True)
            res = np.where(r_norm > EPS, res / np.maximum(r_norm, EPS), 0.0)
        c2_cat = c2 if c2.ndim == 2 else c2[cat]
        l2 = _assign_nearest(res, c2_cat)
        orig = v_idx[sl]
        p1_cat = cat * K1 + l1
        p1[orig] = p1_cat
        p2[orig] = p1_cat * K2 + l2

    return p1, p2


# --- RQ-KMeans fitting ------------------------------------------------------------------------
def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Deterministic uint64 mixing for uniform hash sampling across shards."""
    z = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _kmeans_numpy(
    x: np.ndarray, k: int, *, batch_size: int = 4096, n_init: int = 3, max_iter: int = 30, seed: int = 42
) -> np.ndarray:
    """Deterministic mini-batch / full-batch Euclidean K-Means in pure NumPy."""
    n, d = x.shape
    if n == 0:
        raise ValueError("Cannot fit K-Means on empty array")
    rng = np.random.default_rng(seed)
    best_inertia = np.inf
    best_centroids = None

    use_minibatch = n > max(batch_size * 4, 65536)
    n_steps = max(max_iter * 3, (n // batch_size) * 2) if use_minibatch else max_iter

    for _ in range(n_init):
        if n >= k:
            init_idx = rng.choice(n, size=k, replace=False)
        else:
            init_idx = rng.choice(n, size=k, replace=True)
        centroids = x[init_idx].astype(np.float32, copy=True)

        if use_minibatch:
            counts = np.zeros(k, dtype=np.float64)
            for _step in range(n_steps):
                b_idx = rng.integers(0, n, size=batch_size)
                xb = x[b_idx]
                assign = _assign_nearest(xb, centroids)
                bc = np.bincount(assign, minlength=k)
                sums = np.zeros((k, d), dtype=np.float64)
                np.add.at(sums, assign, xb)
                for c_idx in np.flatnonzero(bc > 0):
                    old_cnt = counts[c_idx]
                    new_cnt = old_cnt + bc[c_idx]
                    eta = bc[c_idx] / new_cnt
                    centroids[c_idx] = ((1.0 - eta) * centroids[c_idx] + eta * (sums[c_idx] / bc[c_idx])).astype(
                        np.float32
                    )
                    counts[c_idx] = new_cnt
        else:
            for _step in range(n_steps):
                assign = _assign_nearest(x, centroids)
                bc = np.bincount(assign, minlength=k)
                sums = np.zeros((k, d), dtype=np.float64)
                np.add.at(sums, assign, x)
                live = bc > 0
                centroids[live] = (sums[live] / bc[live, None]).astype(np.float32)
                dead = np.flatnonzero(~live)
                if len(dead):
                    centroids[dead] = x[rng.integers(0, n, size=len(dead))]

        # Compute inertia in chunks to keep memory flat.
        inertia = 0.0
        for s in range(0, n, 32768):
            xb = x[s : s + 32768]
            assign = _assign_nearest(xb, centroids)
            diff = xb - centroids[assign]
            inertia += float(np.sum(diff * diff))
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids

    assert best_centroids is not None
    return best_centroids


def _kmeans_torch(
    x_np: np.ndarray, k: int, *, n_init: int = 3, max_iter: int = 30, seed: int = 42, device: str = "cuda"
) -> np.ndarray:
    import torch

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    x = torch.as_tensor(x_np, device=dev, dtype=torch.float32)
    n, d = x.shape
    best_inertia = float("inf")
    best_c = None

    for r in range(n_init):
        gen = torch.Generator(device=dev).manual_seed(seed + r)
        if n >= k:
            perm = torch.randperm(n, generator=gen, device=dev)[:k]
        else:
            perm = torch.randint(0, n, (k,), generator=gen, device=dev)
        c = x[perm].clone()
        for _ in range(max_iter):
            c_norm2 = (c * c).sum(dim=1)
            # Chunked assignment for large N (e.g. 1M global L1/L2) to cap VRAM
            if n > 131072:
                assign = torch.empty(n, dtype=torch.long, device=dev)
                for s in range(0, n, 65536):
                    xb = x[s : s + 65536]
                    assign[s : s + 65536] = (2.0 * (xb @ c.T) - c_norm2[None, :]).argmax(dim=1)
            else:
                assign = (2.0 * (x @ c.T) - c_norm2[None, :]).argmax(dim=1)
            counts = torch.bincount(assign, minlength=k)
            sums = torch.zeros((k, d), dtype=torch.float32, device=dev)
            sums.index_add_(0, assign, x)
            live = counts > 0
            if live.any():
                c[live] = sums[live] / counts[live].unsqueeze(1)
            dead = ~live
            if dead.any():
                reseed = torch.randint(0, n, (int(dead.sum().item()),), generator=gen, device=dev)
                c[dead] = x[reseed]

        c_norm2 = (c * c).sum(dim=1)
        inertia = 0.0
        for s in range(0, n, 65536):
            xb = x[s : s + 65536]
            assign = (2.0 * (xb @ c.T) - c_norm2[None, :]).argmax(dim=1)
            inertia += float(((xb - c[assign]) ** 2).sum().item())
        if inertia < best_inertia:
            best_inertia = inertia
            best_c = c.detach().cpu().numpy().astype(np.float32)

    assert best_c is not None
    return best_c


def fit_kmeans(
    x: np.ndarray, k: int, *, batch_size: int = 4096, n_init: int = 3, max_iter: int = 30,
    seed: int = 42, backend: str = "auto", device: str = "cuda"
) -> np.ndarray:
    """Fit K-Means centroids on `x` using PyTorch (if available) or pure NumPy."""
    if backend in ("auto", "torch"):
        try:
            import torch  # noqa: F401
            return _kmeans_torch(x, k, n_init=n_init, max_iter=max_iter, seed=seed, device=device)
        except ImportError:
            if backend == "torch":
                raise
    return _kmeans_numpy(x, k, batch_size=batch_size, n_init=n_init, max_iter=max_iter, seed=seed)


def fit_rq_kmeans_from_arrays(
    emb_f32: np.ndarray,
    category_i32: np.ndarray,
    *,
    k1: int = K1,
    k2: int = K2,
    normalize_residual: bool = False,
    l2_per_category: bool = True,
    seed: int = 42,
    n_init: int = 3,
    max_iter: int = 30,
    backend: str = "auto",
    device: str = "cuda",
) -> dict:
    """Fit 2-level RQ-KMeans artifacts from unique train vectors and category IDs."""
    x, valid = _l2_normalize(np.asarray(emb_f32, dtype=np.float32))
    cats = bucket_category(category_i32)[valid]
    x = x[valid]
    if len(x) == 0:
        raise ValueError("No valid non-zero vectors provided to fit_rq_kmeans_from_arrays")

    dim = x.shape[1]
    rng = np.random.default_rng(seed)

    # Global fallback L1 centroids fitted on up to 200k balanced samples.
    sample_n = min(len(x), 200_000)
    sample_idx = rng.choice(len(x), size=sample_n, replace=False) if len(x) > sample_n else np.arange(len(x))
    global_c1 = fit_kmeans(
        x[sample_idx], k1, n_init=n_init, max_iter=max_iter, seed=seed, backend=backend, device=device
    )

    centroids_l1 = np.empty((N_CAT_BUCKETS, k1, dim), dtype=np.float32)
    cat_counts = np.zeros(N_CAT_BUCKETS, dtype=np.int64)
    residuals = np.empty_like(x)

    for cat in range(N_CAT_BUCKETS):
        mask = cats == cat
        cnt = int(mask.sum())
        cat_counts[cat] = cnt
        if cnt == 0:
            centroids_l1[cat] = global_c1
            continue
        xc = x[mask]
        if cnt < k1:
            c1_cat = global_c1.copy()
            c1_cat[:cnt] = xc
        else:
            c1_cat = fit_kmeans(
                xc, k1, n_init=n_init, max_iter=max_iter, seed=seed + 100 + cat, backend=backend, device=device
            )
        centroids_l1[cat] = c1_cat
        l1_assign = _assign_nearest(xc, c1_cat)
        res = xc - c1_cat[l1_assign]
        if normalize_residual:
            r_norm = np.linalg.norm(res, axis=1, keepdims=True)
            res = np.where(r_norm > EPS, res / np.maximum(r_norm, EPS), 0.0)
        residuals[mask] = res

    res_sample = residuals[sample_idx]
    global_c2 = fit_kmeans(
        res_sample, k2, n_init=n_init, max_iter=max_iter, seed=seed + 1000, backend=backend, device=device
    )

    if l2_per_category:
        centroids_l2 = np.empty((N_CAT_BUCKETS, k2, dim), dtype=np.float32)
        for cat in range(N_CAT_BUCKETS):
            mask = cats == cat
            cnt = int(mask.sum())
            if cnt < k2:
                c2_cat = global_c2.copy()
                if cnt > 0:
                    c2_cat[:cnt] = residuals[mask]
                centroids_l2[cat] = c2_cat
            else:
                centroids_l2[cat] = fit_kmeans(
                    residuals[mask], k2, n_init=n_init, max_iter=max_iter,
                    seed=seed + 2000 + cat, backend=backend, device=device,
                )
    else:
        centroids_l2 = fit_kmeans(
            residuals, k2, n_init=n_init, max_iter=max_iter, seed=seed + 2000, backend=backend, device=device
        )

    return {
        "centroids_l1": centroids_l1.astype(np.float32),
        "centroids_l2": centroids_l2.astype(np.float32),
        "global_centroids_l1": global_c1.astype(np.float32),
        "global_centroids_l2": global_c2.astype(np.float32),
        "normalize_l1": True,
        "normalize_l1_centroids": False,
        "normalize_residual": bool(normalize_residual),
        "l2_per_category": bool(l2_per_category),
        "seed": int(seed),
        "n_samples": int(len(x)),
        "cat_counts": cat_counts,
    }


def _waterfill_caps(counts: np.ndarray, max_total: int, min_floor: int = 20_000) -> np.ndarray:
    """Allocate per-category caps <= max_total while preserving up to min_floor per category."""
    if counts.sum() <= max_total:
        return counts.copy()
    capped_floor = np.minimum(counts, min_floor)
    if capped_floor.sum() <= max_total:
        # Should rarely exceed, just return min_floor cap
        return capped_floor
    lo, hi = 0, int(counts.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if int(np.minimum(counts, mid).sum()) <= max_total:
            lo = mid
        else:
            hi = mid - 1
    caps = np.minimum(counts, lo)
    rem = max_total - int(caps.sum())
    if rem > 0:
        for idx in np.flatnonzero(counts > caps)[:rem]:
            caps[idx] += 1
    return caps


def sample_unique_train_items(
    max_items: int = 1_000_000,
    per_cat_target: int = 20_000,
    seed: int = 42,
    train_files: int = 0,
    batch_shards: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream all train shards and uniformly sample unique (emb_idx, cat_bucket) across categories."""
    files = impression_files("train")
    if train_files:
        files = files[:train_files]
    pool_limit = max(per_cat_target + 5_000, per_cat_target)

    # Per-category reservoir keyed by hash(item_id) -> uniform random sample over all unique items.
    cat_pools: list[pl.DataFrame | None] = [None] * N_CAT_BUCKETS
    started = time.time()

    def _merge_pairs(df: pl.DataFrame, is_cand: bool) -> None:
        if df.is_empty():
            return
        items = df["item_id"].to_numpy().astype(np.uint64)
        cats = bucket_category(df["cat"].to_numpy())
        idxs = df["idx"].to_numpy()
        hashes = _splitmix64(items ^ np.uint64(seed))
        # Candidate categories take tiny hash priority over history-only entries via bit 0 if needed,
        # while sorting by bucket then hash keeps each bucket reservoir uniform.
        framed = pl.DataFrame({
            "cat": cats,
            "item_id": items.astype(np.int64),
            "idx": idxs.astype(np.int32),
            "h": hashes,
            "cand": np.full(len(items), is_cand, dtype=bool),
        })
        for cat_val, sub in framed.partition_by("cat", as_dict=True).items():
            c = int(cat_val[0] if isinstance(cat_val, tuple) else cat_val)
            prev = cat_pools[c]
            merged = sub if prev is None else pl.concat([prev, sub])
            merged = (
                merged.sort(["cand", "h"], descending=[True, False])
                .unique(subset="item_id", keep="first")
                .sort("h")
                .head(pool_limit)
            )
            cat_pools[c] = merged

    for start in range(0, len(files), batch_shards):
        batch = files[start : start + batch_shards]
        raw = pl.read_parquet(
            batch,
            columns=[
                "category_id", "item_id", "item_id__embedding_idx",
                "history__category_id", "history__item_id", "history__item_id__embedding_idx",
            ],
        )
        c_df = (
            raw.select(
                pl.col("category_id").explode().alias("cat"),
                pl.col("item_id").explode().alias("item_id"),
                pl.col("item_id__embedding_idx").explode().alias("idx"),
            )
            .filter(pl.col("idx") >= 0)
            .unique(subset="item_id", keep="first")
        )
        _merge_pairs(c_df, is_cand=True)

        # Include history items for rare categories (such as category 0 absent from candidates).
        h_df = (
            raw.filter(pl.col("history__item_id").list.len() > 0)
            .select(
                pl.col("history__category_id").explode().alias("cat"),
                pl.col("history__item_id").explode().alias("item_id"),
                pl.col("history__item_id__embedding_idx").explode().alias("idx"),
            )
            .filter((pl.col("idx") >= 0) & (pl.col("item_id") != 0))
            .unique(subset="item_id", keep="first")
        )
        _merge_pairs(h_df, is_cand=False)

        if (start // batch_shards + 1) % 4 == 0 or start + batch_shards >= len(files):
            total_now = sum(p.height for p in cat_pools if p is not None)
            logger.info(f"rq-kmeans sample: shards {min(start + batch_shards, len(files))}/{len(files)}, "
                        f"pool={total_now:,} in {time.time() - started:.1f}s")

    # Deduplicate globally across categories (same item_id prefers candidate assignment).
    non_empty = [p for p in cat_pools if p is not None and not p.is_empty()]
    all_df = (
        pl.concat(non_empty)
        .sort(["cand", "h"], descending=[True, False])
        .unique(subset="item_id", keep="first")
    )
    counts = np.zeros(N_CAT_BUCKETS, dtype=np.int64)
    for row in all_df.group_by("cat").len().iter_rows():
        counts[int(row[0])] = int(row[1])
    caps = _waterfill_caps(counts, max_items, min_floor=per_cat_target)

    picked = []
    for c in range(N_CAT_BUCKETS):
        if caps[c] <= 0:
            continue
        sub = all_df.filter(pl.col("cat") == c).sort("h").head(int(caps[c]))
        picked.append(sub.select("idx", "cat"))
    final_df = pl.concat(picked).sort("idx")
    return final_df["idx"].to_numpy(), final_df["cat"].to_numpy()


def fit_and_save_rq_kmeans(
    out_path: Path | None = None,
    *,
    max_items: int = 1_000_000,
    per_cat_target: int = 20_000,
    normalize_residual: bool = False,
    l2_per_category: bool = True,
    seed: int = 42,
    n_init: int = 3,
    max_iter: int = 30,
    train_files: int = 0,
    backend: str = "auto",
    device: str = "cuda",
) -> Path:
    """Sample unique train embeddings, fit 2-level RQ-KMeans, and save artifact .npz."""
    out = out_path or rq_kmeans_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    emb_idx, cats = sample_unique_train_items(
        max_items=max_items, per_cat_target=per_cat_target, seed=seed, train_files=train_files
    )
    # Sequential/sorted block read of train memmap avoids random 4KB page-fault thrashing.
    table = load_embeddings("train")
    vecs = np.empty((len(emb_idx), DIM), dtype=np.float32)
    n_rows = table.shape[0]
    pos = 0
    for s in range(0, n_rows, 2_000_000):
        e = min(s + 2_000_000, n_rows)
        lo = int(np.searchsorted(emb_idx, s, side="left"))
        hi = int(np.searchsorted(emb_idx, e, side="left"))
        if hi > lo:
            block = np.asarray(table[s:e])
            vecs[lo:hi] = block[emb_idx[lo:hi] - s]
            pos += hi - lo
    assert pos == len(emb_idx)

    artifacts = fit_rq_kmeans_from_arrays(
        vecs, cats,
        normalize_residual=normalize_residual,
        l2_per_category=l2_per_category,
        seed=seed,
        n_init=n_init,
        max_iter=max_iter,
        backend=backend,
        device=device,
    )
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        centroids_l1=artifacts["centroids_l1"],
        centroids_l2=artifacts["centroids_l2"],
        global_centroids_l1=artifacts["global_centroids_l1"],
        global_centroids_l2=artifacts["global_centroids_l2"],
        normalize_l1=np.array(artifacts["normalize_l1"]),
        normalize_l1_centroids=np.array(artifacts["normalize_l1_centroids"]),
        normalize_residual=np.array(artifacts["normalize_residual"]),
        l2_per_category=np.array(artifacts["l2_per_category"]),
        seed=np.array(artifacts["seed"], dtype=np.int64),
        n_samples=np.array(artifacts["n_samples"], dtype=np.int64),
        cat_counts=artifacts["cat_counts"],
    )
    tmp.rename(out)
    logger.info(f"Saved RQ-KMeans artifact: {out} (n_samples={artifacts['n_samples']:,})")
    return out


# --- Train code lookup (fast O(1) memmap-free shard lookup) -----------------------------------
@dataclass
class TrainCodeMap:
    """Bit-identical cached encode_sid lookup for train memmap rows."""

    cat0: np.ndarray        # [N_emb] int8 (-1 if unseen)
    p1: np.ndarray          # [N_emb] int16 (-1 if invalid)
    p2: np.ndarray          # [N_emb] int32 (-1 if invalid)
    extra_keys: np.ndarray  # sorted uint64: idx * 55 + cat
    extra_p1: np.ndarray    # int16
    extra_p2: np.ndarray    # int32

    def lookup(self, emb_idx: np.ndarray, cat_bucket: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(emb_idx, dtype=np.int64)
        cat = np.asarray(cat_bucket, dtype=np.int32)
        n = len(idx)
        out_p1 = np.full(n, -1, dtype=np.int32)
        out_p2 = np.full(n, -1, dtype=np.int32)
        valid = idx >= 0
        if not valid.any():
            return out_p1, out_p2

        v_pos = np.flatnonzero(valid)
        v_idx = idx[v_pos]
        v_cat = cat[v_pos]
        primary_cat = self.cat0[v_idx]
        match_primary = primary_cat == v_cat
        if match_primary.any():
            mp_pos = v_pos[match_primary]
            mp_idx = v_idx[match_primary]
            out_p1[mp_pos] = self.p1[mp_idx]
            out_p2[mp_pos] = self.p2[mp_idx]

        need_extra = ~match_primary
        if need_extra.any() and len(self.extra_keys):
            ex_pos = v_pos[need_extra]
            keys = v_idx[need_extra].astype(np.uint64) * np.uint64(N_CAT_BUCKETS) + v_cat[need_extra].astype(np.uint64)
            loc = np.minimum(np.searchsorted(self.extra_keys, keys), len(self.extra_keys) - 1)
            found = self.extra_keys[loc] == keys
            if found.any():
                out_p1[ex_pos[found]] = self.extra_p1[loc[found]]
                out_p2[ex_pos[found]] = self.extra_p2[loc[found]]
        return out_p1, out_p2

    def save(self, folder: Path, fingerprint: str, n_shards: int) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("cat0", "p1", "p2", "extra_keys", "extra_p1", "extra_p2"):
            np.save(folder / f"{name}.npy", getattr(self, name))
        (folder / "_meta.json").write_text(
            json.dumps({"fingerprint": fingerprint, "n_emb": len(self.cat0), "n_shards": n_shards})
        )
        return folder

    @classmethod
    def open(cls, folder: Path) -> "TrainCodeMap":
        return cls(
            cat0=np.load(folder / "cat0.npy", mmap_mode="r"),
            p1=np.load(folder / "p1.npy", mmap_mode="r"),
            p2=np.load(folder / "p2.npy", mmap_mode="r"),
            extra_keys=np.load(folder / "extra_keys.npy", mmap_mode="r"),
            extra_p1=np.load(folder / "extra_p1.npy", mmap_mode="r"),
            extra_p2=np.load(folder / "extra_p2.npy", mmap_mode="r"),
        )


def _artifact_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def ensure_train_code_map(artifacts_path: Path, train_files: int = 0) -> TrainCodeMap:
    """Build or load memmap-backed TrainCodeMap for all train embeddings in ~45s."""
    files = impression_files("train")
    if train_files:
        files = files[:train_files]
    fp = _artifact_fingerprint(artifacts_path)
    cache_dir = artifacts_dir() / "sid1_train_codes"
    meta_file = cache_dir / "_meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if (
            meta.get("fingerprint") == fp
            and int(meta.get("n_shards", 0)) >= len(files)
            and all((cache_dir / f"{n}.npy").exists()
                    for n in ("cat0", "p1", "p2", "extra_keys", "extra_p1", "extra_p2"))
        ):
            return TrainCodeMap.open(cache_dir)

    artifacts = load_sid_artifacts(artifacts_path)
    table = load_embeddings("train")
    n_emb = table.shape[0]
    cat0 = np.full(n_emb, -1, dtype=np.int8)
    extra_parts: list[np.ndarray] = []
    started = time.time()

    def _record(idx: np.ndarray, cat: np.ndarray) -> None:
        ok = idx >= 0
        if not ok.any():
            return
        idx = idx[ok].astype(np.int64)
        cat = bucket_category(cat[ok]).astype(np.int8)
        unseen = cat0[idx] < 0
        if unseen.any():
            cat0[idx[unseen]] = cat[unseen]
        conflict = (cat0[idx] >= 0) & (cat0[idx] != cat)
        if conflict.any():
            keys = idx[conflict].astype(np.uint64) * np.uint64(N_CAT_BUCKETS) + cat[conflict].astype(np.uint64)
            extra_parts.append(np.unique(keys))

    for start in range(0, len(files), 16):
        df = pl.read_parquet(
            files[start : start + 16],
            columns=["category_id", "item_id__embedding_idx", "history__category_id", "history__item_id__embedding_idx"],
        )
        _record(df["item_id__embedding_idx"].explode().to_numpy(), df["category_id"].explode().to_numpy())
        h_df = df.filter(pl.col("history__item_id__embedding_idx").list.len() > 0)
        if h_df.height:
            _record(
                h_df["history__item_id__embedding_idx"].explode().to_numpy(),
                h_df["history__category_id"].explode().to_numpy(),
            )

    extra_keys = np.unique(np.concatenate(extra_parts)) if extra_parts else np.empty(0, dtype=np.uint64)
    p1 = np.full(n_emb, -1, dtype=np.int16)
    p2 = np.full(n_emb, -1, dtype=np.int32)

    # Sequential chunked read over train memmap (~35s for 10.4 GB).
    for s in range(0, n_emb, 2_000_000):
        e = min(s + 2_000_000, n_emb)
        c_slice = cat0[s:e]
        valid = c_slice >= 0
        if not valid.any():
            continue
        block = np.asarray(table[s:e])
        v_pos = np.flatnonzero(valid)
        p1_blk, p2_blk = encode_sid(block[v_pos].astype(np.float32), c_slice[v_pos].astype(np.int32), artifacts)
        p1[s + v_pos] = p1_blk.astype(np.int16)
        p2[s + v_pos] = p2_blk.astype(np.int32)

    extra_p1 = np.full(len(extra_keys), -1, dtype=np.int16)
    extra_p2 = np.full(len(extra_keys), -1, dtype=np.int32)
    if len(extra_keys):
        ex_idx = (extra_keys // np.uint64(N_CAT_BUCKETS)).astype(np.int64)
        ex_cat = (extra_keys % np.uint64(N_CAT_BUCKETS)).astype(np.int32)
        ex_vecs = np.asarray(table[ex_idx], dtype=np.float32)
        ep1, ep2 = encode_sid(ex_vecs, ex_cat, artifacts)
        extra_p1 = ep1.astype(np.int16)
        extra_p2 = ep2.astype(np.int32)

    code_map = TrainCodeMap(cat0=cat0, p1=p1, p2=p2, extra_keys=extra_keys, extra_p1=extra_p1, extra_p2=extra_p2)
    code_map.save(cache_dir, fp, len(files))
    logger.info(f"Built train code map ({n_emb:,} rows, {len(extra_keys):,} multi-cat) in {time.time() - started:.1f}s")
    return TrainCodeMap.open(cache_dir)


# --- Statistics, IQP, and sid_cf tables -------------------------------------------------------
@dataclass
class SidTables:
    p1_ctr: np.ndarray      # [N_P1] float32
    p1_std: np.ndarray      # [N_P1] float32
    p2_ctr: np.ndarray      # [N_P2] float32
    p2_std: np.ndarray      # [N_P2] float32
    p2_pos_mean: np.ndarray # [N_P2] float32
    p2_top10: np.ndarray    # [N_P2] float32
    p2_logn: np.ndarray     # [N_P2] float32
    iqp_cat: np.ndarray     # [55, 11, 55] float32
    iqp_p1: np.ndarray      # [N_P1, N_P1] float32

    def to_parquet(self, path: Path, *, until: str | None = None) -> Path:
        """Persist cluster stats, IQP_cat, and top-128 IQP_p1 into one compact Parquet file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep only populated entries for compact parquet storage (< 8 MB).
        p1_ids = np.arange(N_P1, dtype=np.int32)
        p2_active = np.flatnonzero(np.isfinite(self.p2_pos_mean) | (self.p2_logn > 0)).astype(np.int32)

        # IQP_cat: all 55 * 11 * 55 entries where prob > 0 (or non-uniform entries + full grid; ~33k rows)
        hc, ht, cc = np.meshgrid(
            np.arange(N_CAT_BUCKETS, dtype=np.int16),
            np.arange(N_EVENT_TYPES, dtype=np.int16),
            np.arange(N_CAT_BUCKETS, dtype=np.int16),
            indexing="ij",
        )
        hc_f, ht_f, cc_f = hc.ravel(), ht.ravel(), cc.ravel()
        cat_prob_f = self.iqp_cat.ravel().astype(np.float32)

        # IQP_p1: top-K transitions per h_p1 with prob > 0
        h_list, c_list, p_list = [], [], []
        for h in range(N_P1):
            row = self.iqp_p1[h]
            nz = np.flatnonzero(row > 0)
            if not len(nz):
                continue
            if len(nz) > TOP_P1_TRANSITIONS:
                top_idx = nz[np.argpartition(-row[nz], TOP_P1_TRANSITIONS - 1)[:TOP_P1_TRANSITIONS]]
            else:
                top_idx = nz
            order = top_idx[np.argsort(-row[top_idx])]
            h_list.append(np.full(len(order), h, dtype=np.int32))
            c_list.append(order.astype(np.int32))
            p_list.append(row[order].astype(np.float32))

        h_p1_f = np.concatenate(h_list) if h_list else np.empty(0, dtype=np.int32)
        c_p1_f = np.concatenate(c_list) if c_list else np.empty(0, dtype=np.int32)
        p_p1_f = np.concatenate(p_list) if p_list else np.empty(0, dtype=np.float32)

        def _block(
            kind: str, n: int, *,
            cat=None, h_type=None, cand_cat=None, p1=None, cand_p1=None, p2=None,
            ctr=None, std=None, pos_mean=None, top10=None, logn=None, prob=None,
        ) -> pl.DataFrame:
            return pl.DataFrame({
                "kind": pl.Series([kind] * n, dtype=pl.Utf8),
                "cat": pl.Series(cat if cat is not None else np.full(n, -1, np.int16), dtype=pl.Int16),
                "h_type": pl.Series(h_type if h_type is not None else np.full(n, -1, np.int16), dtype=pl.Int16),
                "cand_cat": pl.Series(cand_cat if cand_cat is not None else np.full(n, -1, np.int16), dtype=pl.Int16),
                "p1": pl.Series(p1 if p1 is not None else np.full(n, -1, np.int32), dtype=pl.Int32),
                "cand_p1": pl.Series(cand_p1 if cand_p1 is not None else np.full(n, -1, np.int32), dtype=pl.Int32),
                "p2": pl.Series(p2 if p2 is not None else np.full(n, -1, np.int32), dtype=pl.Int32),
                "ctr": pl.Series(ctr if ctr is not None else np.full(n, np.nan, np.float32), dtype=pl.Float32),
                "std": pl.Series(std if std is not None else np.full(n, np.nan, np.float32), dtype=pl.Float32),
                "pos_mean": pl.Series(pos_mean if pos_mean is not None else np.full(n, np.nan, np.float32), dtype=pl.Float32),
                "top10": pl.Series(top10 if top10 is not None else np.full(n, np.nan, np.float32), dtype=pl.Float32),
                "logn": pl.Series(logn if logn is not None else np.full(n, np.nan, np.float32), dtype=pl.Float32),
                "prob": pl.Series(prob if prob is not None else np.full(n, np.nan, np.float32), dtype=pl.Float32),
            })

        frames = [
            _block("p1", len(p1_ids), p1=p1_ids, ctr=self.p1_ctr, std=self.p1_std),
            _block(
                "p2", len(p2_active), p2=p2_active,
                ctr=self.p2_ctr[p2_active], std=self.p2_std[p2_active],
                pos_mean=self.p2_pos_mean[p2_active], top10=self.p2_top10[p2_active],
                logn=self.p2_logn[p2_active],
            ),
            _block("iqp_cat", len(hc_f), cat=hc_f, h_type=ht_f, cand_cat=cc_f, prob=cat_prob_f),
            _block("iqp_p1", len(h_p1_f), p1=h_p1_f, cand_p1=c_p1_f, prob=p_p1_f),
        ]
        table = pl.concat(frames)
        tmp = path.with_suffix(".tmp.parquet")
        table.write_parquet(tmp)
        tmp.rename(path)
        return path

    @classmethod
    def from_parquet(cls, path: Path) -> "SidTables":
        df = pl.read_parquet(path)
        p1_df = df.filter(pl.col("kind") == "p1")
        p1_ctr = np.zeros(N_P1, dtype=np.float32)
        p1_std = np.zeros(N_P1, dtype=np.float32)
        idx1 = p1_df["p1"].to_numpy()
        p1_ctr[idx1] = p1_df["ctr"].to_numpy()
        p1_std[idx1] = p1_df["std"].to_numpy()

        # Unseen p2 defaults smoothly to parent p1 prior and n=0.
        p1_of_p2 = np.arange(N_P2, dtype=np.int32) // K2
        p2_ctr = p1_ctr[p1_of_p2].copy()
        p2_std = np.sqrt(p2_ctr * (1.0 - p2_ctr) / (P2_PRIOR_WEIGHT + 1.0)).astype(np.float32)
        p2_pos_mean = np.full(N_P2, np.nan, dtype=np.float32)
        p2_top10 = np.full(N_P2, np.nan, dtype=np.float32)
        p2_logn = np.zeros(N_P2, dtype=np.float32)

        p2_df = df.filter(pl.col("kind") == "p2")
        if p2_df.height:
            idx2 = p2_df["p2"].to_numpy()
            p2_ctr[idx2] = p2_df["ctr"].to_numpy()
            p2_std[idx2] = p2_df["std"].to_numpy()
            p2_pos_mean[idx2] = p2_df["pos_mean"].to_numpy()
            p2_top10[idx2] = p2_df["top10"].to_numpy()
            p2_logn[idx2] = p2_df["logn"].to_numpy()

        iqp_cat = np.full((N_CAT_BUCKETS, N_EVENT_TYPES, N_CAT_BUCKETS), 1.0 / IQP_CAT_PRIOR_WEIGHT, dtype=np.float32)
        ic_df = df.filter(pl.col("kind") == "iqp_cat")
        if ic_df.height:
            iqp_cat[ic_df["cat"].to_numpy(), ic_df["h_type"].to_numpy(), ic_df["cand_cat"].to_numpy()] = (
                ic_df["prob"].to_numpy()
            )

        iqp_p1 = np.zeros((N_P1, N_P1), dtype=np.float32)
        ip_df = df.filter(pl.col("kind") == "iqp_p1")
        if ip_df.height:
            iqp_p1[ip_df["p1"].to_numpy(), ip_df["cand_p1"].to_numpy()] = ip_df["prob"].to_numpy()

        return cls(
            p1_ctr=p1_ctr, p1_std=p1_std, p2_ctr=p2_ctr, p2_std=p2_std,
            p2_pos_mean=p2_pos_mean, p2_top10=p2_top10, p2_logn=p2_logn,
            iqp_cat=iqp_cat, iqp_p1=iqp_p1,
        )


class _SidStatsAccumulator:
    """Streaming sufficient statistics for sid_stats, IQP_cat, and IQP_p1."""

    def __init__(self):
        self.n_feeds = 0
        self.cat_n = np.zeros(N_CAT_BUCKETS, dtype=np.float64)
        self.cat_pos = np.zeros(N_CAT_BUCKETS, dtype=np.float64)
        self.p1_n = np.zeros(N_P1, dtype=np.float64)
        self.p1_pos = np.zeros(N_P1, dtype=np.float64)
        self.p2_n = np.zeros(N_P2, dtype=np.float64)
        self.p2_pos = np.zeros(N_P2, dtype=np.float64)
        self.p2_pos_sum = np.zeros(N_P2, dtype=np.float64)
        self.p2_top10_sum = np.zeros(N_P2, dtype=np.float64)
        self.c_cat = np.zeros((N_CAT_BUCKETS * N_EVENT_TYPES, N_CAT_BUCKETS), dtype=np.float64)
        self.c_p1 = np.zeros((N_P1, N_P1), dtype=np.float64)

    def update(
        self,
        feeds: pl.DataFrame,
        c_p1: np.ndarray,
        c_p2: np.ndarray,
        h_p1: np.ndarray,
    ) -> None:
        if feeds.is_empty():
            return
        self.n_feeds += len(feeds)
        c_len = feeds["item_id"].list.len().to_numpy()
        h_len = feeds["history__item_id"].list.len().to_numpy()

        c_cat = bucket_category(feeds["category_id"].explode().to_numpy())
        target = feeds["target"].explode().to_numpy().astype(np.float64)
        pos = feeds["pos"].explode().to_numpy().astype(np.float64)

        self.cat_n += np.bincount(c_cat, minlength=N_CAT_BUCKETS)
        self.cat_pos += np.bincount(c_cat, weights=target, minlength=N_CAT_BUCKETS)

        ok1 = c_p1 >= 0
        if ok1.any():
            p1_v = c_p1[ok1]
            self.p1_n += np.bincount(p1_v, minlength=N_P1)
            self.p1_pos += np.bincount(p1_v, weights=target[ok1], minlength=N_P1)

        ok2 = c_p2 >= 0
        if ok2.any():
            p2_v = c_p2[ok2]
            self.p2_n += np.bincount(p2_v, minlength=N_P2)
            self.p2_pos += np.bincount(p2_v, weights=target[ok2], minlength=N_P2)
            self.p2_pos_sum += np.bincount(p2_v, weights=pos[ok2], minlength=N_P2)
            self.p2_top10_sum += np.bincount(p2_v, weights=(pos[ok2] < 10).astype(np.float64), minlength=N_P2)

        # Transitions (history -> clicked candidates) using fast sparse/dense outer sums per shard.
        # Polars length columns can be uint64; numpy.repeat needs signed repeat counts.
        c_feed_rep = np.repeat(np.arange(len(c_len), dtype=np.int32),
                              np.asarray(c_len).astype(np.int64, copy=False))
        click_mask = target > 0.5
        if not click_mask.any():
            return
        clicked_feeds = c_feed_rep[click_mask]
        clicked_cats = c_cat[click_mask]
        clicked_p1 = c_p1[click_mask]

        has_hist = h_len > 0
        if not has_hist.any():
            return

        h_nonempty = feeds.filter(pl.col("history__item_id").list.len() > 0)
        h_cat_flat = bucket_category(h_nonempty["history__category_id"].explode().to_numpy())
        h_type_flat = bucket_event_type(h_nonempty["history__event_type"].explode().to_numpy())
        h_ht_flat = h_cat_flat * N_EVENT_TYPES + h_type_flat

        n_feeds = len(c_len)
        h_feed_rep = np.repeat(np.arange(n_feeds, dtype=np.int32),
                              np.asarray(h_len).astype(np.int64, copy=False))

        # Filter to feeds that have both >=1 click and >=1 history event.
        feed_has_click = np.bincount(clicked_feeds, minlength=n_feeds) > 0
        active_mask = feed_has_click & has_hist
        if not active_mask.any():
            return

        # Re-index active feeds to 0..A-1.
        active_id = np.full(n_feeds, -1, dtype=np.int32)
        active_id[active_mask] = np.arange(int(active_mask.sum()), dtype=np.int32)
        n_active = int(active_mask.sum())

        cf_act = active_id[clicked_feeds]
        cf_ok = cf_act >= 0
        hf_act = active_id[h_feed_rep]
        hf_ok = hf_act >= 0

        # IQP_cat: [A, 605]^T @ [A, 55] -> [605, 55]
        h_mat = sp.coo_matrix(
            (np.ones(int(hf_ok.sum()), dtype=np.float64), (hf_act[hf_ok], h_ht_flat[hf_ok])),
            shape=(n_active, N_CAT_BUCKETS * N_EVENT_TYPES),
        ).tocsr()
        c_cat_mat = sp.coo_matrix(
            (np.ones(int(cf_ok.sum()), dtype=np.float64), (cf_act[cf_ok], clicked_cats[cf_ok])),
            shape=(n_active, N_CAT_BUCKETS),
        ).tocsr()
        self.c_cat += (h_mat.T @ c_cat_mat).toarray()

        # IQP_p1: [A, 3520]^T @ [A, 3520] -> [3520, 3520]
        hp_ok = hf_ok & (h_p1 >= 0)
        cp_ok = cf_ok & (clicked_p1 >= 0)
        if hp_ok.any() and cp_ok.any():
            hp_mat = sp.coo_matrix(
                (np.ones(int(hp_ok.sum()), dtype=np.float64), (hf_act[hp_ok], h_p1[hp_ok])),
                shape=(n_active, N_P1),
            ).tocsr()
            cp_mat = sp.coo_matrix(
                (np.ones(int(cp_ok.sum()), dtype=np.float64), (cf_act[cp_ok], clicked_p1[cp_ok])),
                shape=(n_active, N_P1),
            ).tocsr()
            co = (hp_mat.T @ cp_mat).tocoo()
            if co.nnz:
                np.add.at(self.c_p1, (co.row, co.col), co.data)

    def merge(self, other: "_SidStatsAccumulator") -> "_SidStatsAccumulator":
        out = _SidStatsAccumulator()
        out.n_feeds = self.n_feeds + other.n_feeds
        for attr in ("cat_n", "cat_pos", "p1_n", "p1_pos", "p2_n", "p2_pos",
                     "p2_pos_sum", "p2_top10_sum", "c_cat", "c_p1"):
            setattr(out, attr, getattr(self, attr) + getattr(other, attr))
        return out

    def finalize(self, normalize: bool = False) -> SidTables:
        # `sid2` normalises counts to per-million feeds so `until` (76% train) and `full`
        # have comparable p1/p2 std and log-count scales; probabilities are unchanged.
        scale = (1e6 / max(self.n_feeds, 1)) if normalize else 1.0
        p1_n = self.p1_n * scale
        p1_pos = self.p1_pos * scale
        p2_n = self.p2_n * scale
        p2_pos = self.p2_pos * scale
        total_n = float(self.cat_n.sum())
        global_prior = float(self.cat_pos.sum()) / max(total_n, 1.0)
        cat_prior = np.where(
            self.cat_n > 0,
            self.cat_pos / np.maximum(self.cat_n, 1.0),
            global_prior,
        )

        cat_of_p1 = np.arange(N_P1, dtype=np.int32) // K1
        prior_p1 = cat_prior[cat_of_p1]
        p1_ctr = ((p1_pos + P1_PRIOR_WEIGHT * prior_p1) / (p1_n + P1_PRIOR_WEIGHT)).astype(np.float32)
        p1_std = np.sqrt(p1_ctr * (1.0 - p1_ctr) / (p1_n + P1_PRIOR_WEIGHT + 1.0)).astype(np.float32)

        p1_of_p2 = np.arange(N_P2, dtype=np.int32) // K2
        prior_p2 = p1_ctr[p1_of_p2]
        p2_ctr = ((p2_pos + P2_PRIOR_WEIGHT * prior_p2) / (p2_n + P2_PRIOR_WEIGHT)).astype(np.float32)
        p2_std = np.sqrt(p2_ctr * (1.0 - p2_ctr) / (p2_n + P2_PRIOR_WEIGHT + 1.0)).astype(np.float32)

        has_p2 = self.p2_n > 0
        p2_pos_mean = np.where(has_p2, self.p2_pos_sum / np.maximum(self.p2_n, 1.0), np.nan).astype(np.float32)
        p2_top10 = np.where(has_p2, self.p2_top10_sum / np.maximum(self.p2_n, 1.0), np.nan).astype(np.float32)
        p2_logn = np.log1p(p2_n).astype(np.float32)

        c_ht = self.c_cat.sum(axis=1, keepdims=True)
        iqp_cat = ((self.c_cat + IQP_CAT_SMOOTH) / (c_ht + IQP_CAT_PRIOR_WEIGHT)).reshape(
            N_CAT_BUCKETS, N_EVENT_TYPES, N_CAT_BUCKETS
        ).astype(np.float32)

        c_hp1 = self.c_p1.sum(axis=1, keepdims=True)
        iqp_p1 = (self.c_p1 / (c_hp1 + IQP_P1_PRIOR_WEIGHT)).astype(np.float32)

        return SidTables(
            p1_ctr=p1_ctr, p1_std=p1_std,
            p2_ctr=p2_ctr, p2_std=p2_std,
            p2_pos_mean=p2_pos_mean, p2_top10=p2_top10, p2_logn=p2_logn,
            iqp_cat=iqp_cat, iqp_p1=iqp_p1,
        )


def compute_sid_tables(
    feeds: pl.DataFrame,
    table: np.ndarray,
    artifacts: dict,
    *,
    until_ts: int | None = None,
    normalize: bool = False,
) -> SidTables:
    """In-memory stats/IQP builder on a raw feed DataFrame (used by tests and small splits)."""
    acc = _SidStatsAccumulator()
    if until_ts is not None:
        feeds = feeds.filter(pl.col("timestamp") < until_ts)
    if feeds.is_empty():
        return acc.finalize(normalize)

    c_idx = feeds["item_id__embedding_idx"].explode().to_numpy()
    c_cat = feeds["category_id"].explode().to_numpy()
    c_vecs, _ = _gather_local(table, c_idx)
    c_p1, c_p2 = encode_sid(c_vecs, c_cat, artifacts)

    h_nonempty = feeds.filter(pl.col("history__item_id").list.len() > 0)
    if h_nonempty.height:
        h_idx = h_nonempty["history__item_id__embedding_idx"].explode().to_numpy()
        h_cat = h_nonempty["history__category_id"].explode().to_numpy()
        h_vecs, _ = _gather_local(table, h_idx)
        h_p1, _ = encode_sid(h_vecs, h_cat, artifacts)
    else:
        h_p1 = np.empty(0, dtype=np.int32)

    acc.update(feeds, c_p1, c_p2, h_p1)
    return acc.finalize(normalize)


def _gather_local(table: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.asarray(indices, dtype=np.int64)
    present = idx >= 0
    out = np.zeros((len(idx), table.shape[1]), dtype=np.float32)
    if present.any():
        out[present] = table[idx[present]]
    return out, present


def build_sid_stats(
    until: str = "2026-09-15",
    *,
    version: str = "sid1",
    train_files: int = 0,
    artifacts_path: Path | None = None,
) -> tuple[Path, Path]:
    """Build strict temporal holdout (`until`) and `full` sid1 tables in one pass over train."""
    art_path = artifacts_path or rq_kmeans_path(version)
    code_map = ensure_train_code_map(art_path, train_files=train_files)
    until_ts = msk_timestamp(until)
    files = impression_files("train")
    if train_files:
        files = files[:train_files]

    acc_before = _SidStatsAccumulator()
    acc_after = _SidStatsAccumulator()
    started = time.time()
    cols = [
        "timestamp", "category_id", "item_id", "item_id__embedding_idx", "target", "pos",
        "history__category_id", "history__event_type", "history__item_id", "history__item_id__embedding_idx",
    ]
    for i, path in enumerate(files, 1):
        df = pl.read_parquet(path, columns=cols)
        before_mask = df["timestamp"] < until_ts
        for sub, acc in ((df.filter(before_mask), acc_before), (df.filter(~before_mask), acc_after)):
            if sub.is_empty():
                continue
            c_idx = sub["item_id__embedding_idx"].explode().to_numpy()
            c_cat = bucket_category(sub["category_id"].explode().to_numpy())
            c_p1, c_p2 = code_map.lookup(c_idx, c_cat)

            h_sub = sub.filter(pl.col("history__item_id").list.len() > 0)
            if h_sub.height:
                h_idx = h_sub["history__item_id__embedding_idx"].explode().to_numpy()
                h_cat = bucket_category(h_sub["history__category_id"].explode().to_numpy())
                h_p1, _ = code_map.lookup(h_idx, h_cat)
            else:
                h_p1 = np.empty(0, dtype=np.int32)
            acc.update(sub, c_p1, c_p2, h_p1)
        if i % 50 == 0 or i == len(files):
            logger.info(f"sid_stats: {i}/{len(files)} shards in {time.time() - started:.1f}s")

    out_until = sid_stats_path("until", until, version)
    out_full = sid_stats_path("full", until, version)
    normalize = version == "sid2"
    acc_before.finalize(normalize).to_parquet(out_until, until=until)
    acc_before.merge(acc_after).finalize(normalize).to_parquet(out_full, until=None)
    logger.info(f"Saved sid1 tables: {out_until} and {out_full}")
    return out_until, out_full


# --- Per-feed features & shard cache ----------------------------------------------------------
def feed_dm_rk(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Within-feed mean deviation (_dm) and normalized average rank (_rk) in FP32.

    Computed strictly over finite values so a missing entry never poisons valid candidates.
    """
    vals = np.asarray(values, dtype=np.float32)
    n = len(vals)
    dm = np.full(n, np.nan, dtype=np.float32)
    rk = np.full(n, np.nan, dtype=np.float32)
    if n == 0:
        return dm, rk

    finite = np.isfinite(vals)
    k = int(finite.sum())
    if k == 0:
        return dm, rk

    v = vals[finite].astype(np.float64)
    mean = float(v.mean())
    dm[finite] = (v - mean).astype(np.float32)

    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    ranks_sorted = np.empty(k, dtype=np.float64)
    i = 0
    while i < k:
        j = i + 1
        while j < k and sv[j] == sv[i]:
            j += 1
        ranks_sorted[i:j] = (0.5 * ((i + 1) + j)) / k
        i = j
    ranks = np.empty(k, dtype=np.float64)
    ranks[order] = ranks_sorted
    rk[finite] = ranks.astype(np.float32)
    return dm, rk


def _compute_feed_features(
    c_p1: np.ndarray,
    c_p2: np.ndarray,
    c_cat: np.ndarray,
    h_p1: np.ndarray,
    h_cat: np.ndarray,
    h_type: np.ndarray,
    tables: SidTables,
    columns: list[str] | None = None,
) -> dict[str, np.ndarray]:
    m = len(c_p1)
    columns = columns or SID1_COLUMNS
    out = {c: np.full(m, np.nan, dtype=np.float32) for c in columns}
    if m == 0:
        return out

    # 1. Cluster stats (missing vector -> NaN)
    ok_c = c_p1 >= 0
    if ok_c.any():
        p1_v = c_p1[ok_c]
        p2_v = c_p2[ok_c]
        out["sid_p1_ctr"][ok_c] = tables.p1_ctr[p1_v]
        out["sid_p1_std"][ok_c] = tables.p1_std[p1_v]
        out["sid_p2_ctr"][ok_c] = tables.p2_ctr[p2_v]
        out["sid_p2_std"][ok_c] = tables.p2_std[p2_v]
        out["sid_p2_pos_mean"][ok_c] = tables.p2_pos_mean[p2_v]
        out["sid_p2_top10"][ok_c] = tables.p2_top10[p2_v]
        out["sid_p2_logn"][ok_c] = tables.p2_logn[p2_v]

    # 2. IQP_cat & sid_cf (empty history -> 0.0)
    h_len = len(h_cat)
    c_cat_b = bucket_category(c_cat)
    if h_len == 0:
        for col in ("iqp_cat_max", "iqp_cat_mean", "iqp_cat_last",
                    "sid_cf_sum", "sid_cf_max", "sid_cf_rec", "sid_same_p1_cnt"):
            out[col].fill(0.0)
    else:
        h_cat_b = bucket_category(h_cat)
        h_type_b = bucket_event_type(h_type)
        ht_keys = h_cat_b * N_EVENT_TYPES + h_type_b
        p_cat = tables.iqp_cat.reshape(N_CAT_BUCKETS * N_EVENT_TYPES, N_CAT_BUCKETS)[ht_keys][:, c_cat_b]
        out["iqp_cat_max"] = p_cat.max(axis=0).astype(np.float32)
        out["iqp_cat_mean"] = p_cat.mean(axis=0).astype(np.float32)
        out["iqp_cat_last"] = p_cat[0].astype(np.float32)

        out["sid_cf_sum"].fill(0.0)
        out["sid_cf_max"].fill(0.0)
        out["sid_cf_rec"].fill(0.0)
        out["sid_same_p1_cnt"].fill(0.0)

        ok_h = h_p1 >= 0
        if ok_c.any() and ok_h.any():
            c_valid_p1 = c_p1[ok_c]
            h_pos = np.flatnonzero(ok_h)
            h_valid_p1 = h_p1[h_pos]
            powers = _DECAY_POWERS[h_pos] if h_pos[-1] < len(_DECAY_POWERS) else (SID_DECAY ** h_pos.astype(np.float64))

            # Collapse duplicate h_p1 values inside the history for fast O(U * M) aggregation.
            uniq_h, inv = np.unique(h_valid_p1, return_inverse=True)
            cnt_u = np.bincount(inv).astype(np.float64)
            rec_u = np.bincount(inv, weights=powers).astype(np.float64)

            sub = tables.iqp_p1[np.ix_(uniq_h, c_valid_p1)].astype(np.float64)
            out["sid_cf_max"][ok_c] = sub.max(axis=0).astype(np.float32)
            out["sid_cf_sum"][ok_c] = (cnt_u @ sub).astype(np.float32)
            out["sid_cf_rec"][ok_c] = (rec_u @ sub).astype(np.float32)

            # Fraction of all history events sharing the exact same p1 cluster.
            same_counts = np.zeros(len(c_valid_p1), dtype=np.float32)
            match_u = np.searchsorted(uniq_h, c_valid_p1)
            in_bounds = match_u < len(uniq_h)
            if in_bounds.any():
                ib_idx = np.flatnonzero(in_bounds)
                exact = uniq_h[match_u[ib_idx]] == c_valid_p1[ib_idx]
                if exact.any():
                    same_counts[ib_idx[exact]] = (cnt_u[match_u[ib_idx[exact]]] / h_len).astype(np.float32)
            out["sid_same_p1_cnt"][ok_c] = same_counts

    if "sid_cf_mean" in out:
        denom = max(h_len, 1)
        out["sid_cf_mean"] = (out["sid_cf_sum"] / denom).astype(np.float32)
        out["sid_cf_rec_mean"] = (out["sid_cf_rec"] / denom).astype(np.float32)

    # 3. Within-feed context _dm / _rk computed in FP32 over the full feed
    for base in _CONTEXT_BASE_COLS:
        dm, rk = feed_dm_rk(out[base])
        out[f"{base}_dm"] = dm
        out[f"{base}_rk"] = rk

    return out


def shard_features(
    feeds: pl.DataFrame,
    table: np.ndarray | None,
    artifacts: dict | None,
    tables: SidTables,
    from_ts: int | None = None,
    code_map: TrainCodeMap | None = None,
    columns: list[str] | None = None,
) -> pl.DataFrame:
    """Raw feed rows -> one row per candidate with (feed_id, item_id, *SID1_COLUMNS)."""
    c_len = feeds["item_id"].list.len().to_numpy()
    h_len = feeds["history__item_id"].list.len().to_numpy()

    c_cat_all = feeds["category_id"].explode().to_numpy()
    c_idx_all = feeds["item_id__embedding_idx"].explode().to_numpy()
    h_nonempty = feeds.filter(pl.col("history__item_id").list.len() > 0)
    if h_nonempty.height:
        h_cat_all = h_nonempty["history__category_id"].explode().to_numpy()
        h_type_all = h_nonempty["history__event_type"].explode().to_numpy()
        h_idx_all = h_nonempty["history__item_id__embedding_idx"].explode().to_numpy()
    else:
        h_cat_all = np.empty(0, dtype=np.int32)
        h_type_all = np.empty(0, dtype=np.int32)
        h_idx_all = np.empty(0, dtype=np.int32)

    if code_map is not None:
        c_p1_all, c_p2_all = code_map.lookup(c_idx_all, bucket_category(c_cat_all))
        h_p1_all, _ = (
            code_map.lookup(h_idx_all, bucket_category(h_cat_all))
            if len(h_idx_all)
            else (np.empty(0, np.int32), np.empty(0, np.int32))
        )
    else:
        assert table is not None and artifacts is not None
        # Deduplicate (emb_idx, cat_bucket) within the shard to avoid repeated matmuls.
        all_idx = np.concatenate([c_idx_all, h_idx_all]).astype(np.int64)
        all_cat = bucket_category(np.concatenate([c_cat_all, h_cat_all]))
        ok = all_idx >= 0
        p1_flat = np.full(len(all_idx), -1, dtype=np.int32)
        p2_flat = np.full(len(all_idx), -1, dtype=np.int32)
        if ok.any():
            keys = all_idx[ok].astype(np.uint64) * np.uint64(N_CAT_BUCKETS) + all_cat[ok].astype(np.uint64)
            uniq_keys, inv = np.unique(keys, return_inverse=True)
            u_idx = (uniq_keys // np.uint64(N_CAT_BUCKETS)).astype(np.int64)
            u_cat = (uniq_keys % np.uint64(N_CAT_BUCKETS)).astype(np.int32)
            u_vecs, _ = _gather_local(table, u_idx)
            up1, up2 = encode_sid(u_vecs, u_cat, artifacts)
            p1_flat[ok] = up1[inv]
            p2_flat[ok] = up2[inv]
        nc = len(c_idx_all)
        c_p1_all, c_p2_all = p1_flat[:nc], p2_flat[:nc]
        h_p1_all = p1_flat[nc:]

    timestamps = feeds["timestamp"].to_numpy() if "timestamp" in feeds.columns else np.zeros(len(c_len), dtype=np.int64)
    total_c = int(c_len.sum())
    columns = columns or SID1_COLUMNS
    values_by_col = {c: np.full(total_c, np.nan, dtype=np.float32) for c in columns}

    c_off = 0
    h_off = 0
    for i in range(len(c_len)):
        m = int(c_len[i])
        hl = int(h_len[i])
        if from_ts is None or timestamps[i] >= from_ts:
            vals = _compute_feed_features(
                c_p1_all[c_off : c_off + m],
                c_p2_all[c_off : c_off + m],
                c_cat_all[c_off : c_off + m],
                h_p1_all[h_off : h_off + hl],
                h_cat_all[h_off : h_off + hl],
                h_type_all[h_off : h_off + hl],
                tables,
                columns,
            )
            for col in columns:
                values_by_col[col][c_off : c_off + m] = vals[col]
        c_off += m
        h_off += hl

    flat = explode_candidates(feeds.select("feed_id", "item_id")).select("feed_id", "item_id")
    return flat.with_columns([pl.Series(c, values_by_col[c], dtype=pl.Float32) for c in columns])


# --- Multiprocess shard cache builder ---------------------------------------------------------
class _CacheWorker:
    def __init__(self, split: str, artifacts_file: Path, stats_file: Path, code_map_dir: str | None,
                 columns: list[str] | None = None):
        self.columns = columns or SID1_COLUMNS
        self.tables = SidTables.from_parquet(stats_file)
        self.code_map = TrainCodeMap.open(Path(code_map_dir)) if code_map_dir else None
        if self.code_map is None:
            self.artifacts = load_sid_artifacts(artifacts_file)
            # val/test memmaps are 320-600 MB: reading sequentially into RAM avoids random page faults.
            self.table = np.array(load_embeddings(split), copy=True)
        else:
            self.artifacts = None
            self.table = None


_WORKER: _CacheWorker | None = None


def _open_cache_worker(split: str, artifacts_file: str, stats_file: str, code_map_dir: str | None,
                       columns: list[str] | None = None) -> None:
    global _WORKER
    _WORKER = _CacheWorker(split, Path(artifacts_file), Path(stats_file), code_map_dir, columns)


def _cache_job(job: tuple[str, str, int | None]) -> tuple[str, float]:
    source, target, from_ts = job
    started = time.time()
    feeds = pl.read_parquet(
        source,
        columns=[
            "feed_id", "timestamp", "category_id", "item_id", "item_id__embedding_idx",
            "history__category_id", "history__event_type", "history__item_id", "history__item_id__embedding_idx",
        ],
    )
    assert _WORKER is not None
    frame = shard_features(
        feeds, _WORKER.table, _WORKER.artifacts, _WORKER.tables,
        from_ts=from_ts, code_map=_WORKER.code_map, columns=_WORKER.columns,
    )
    tmp = Path(target).with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.rename(target)
    return target, time.time() - started


def build_cache(
    version: str = "sid1",
    until: str = "2026-09-15",
    train_from: str = "2026-09-17",
    train_files: int = 0,
    splits: tuple[str, ...] = ("val", "test", "train"),
    workers: int = 4,
    artifacts_path: Path | None = None,
) -> Path:
    """Build $AVITO_WORK_DIR/features/<version>/<split>/XXXX.parquet shard caches."""
    if train_from < until:
        raise ValueError(f"train_from {train_from} must not precede until {until}")
    art_file = artifacts_path or rq_kmeans_path(version)
    if not art_file.exists():
        raise FileNotFoundError(f"{art_file}: run tools/fit_rq_kmeans.py first")

    for var in _BLAS_VARS:
        os.environ[var] = "1"

    columns = columns_for(version)
    params = {
        "version": version,
        "kind": version,
        "until": until,
        "train_from": train_from,
        "train_files": train_files,
        "columns": columns,
        "decay": SID_DECAY,
    }

    for split in splits:
        kind = "until" if split == "train" else "full"
        stats_file = sid_stats_path(kind, until, version)
        if not stats_file.exists():
            raise FileNotFoundError(f"{stats_file}: run tools/build_sid_stats.py first")

        out = feature_dir(version, split)
        out.mkdir(parents=True, exist_ok=True)
        (out / "_manifest.json").write_text(json.dumps({**params, "split": split}, indent=2))

        files = impression_files(split)
        if split == "train" and train_files:
            files = files[:train_files]
        from_ts = msk_timestamp(train_from) if split == "train" else None
        jobs = [
            (str(f), str(out / f"{i:04d}.parquet"), from_ts)
            for i, f in enumerate(files)
            if not (out / f"{i:04d}.parquet").exists()
        ]
        if not jobs:
            logger.info(f"sid1 {split}: all {len(files)} shards already cached")
            continue

        code_map_dir: str | None = None
        if split == "train":
            ensure_train_code_map(art_file, train_files=train_files)
            code_map_dir = str(artifacts_dir() / "sid1_train_codes")

        started = time.time()
        with mp.get_context("spawn").Pool(
            workers,
            initializer=_open_cache_worker,
            initargs=(split, str(art_file), str(stats_file), code_map_dir, columns),
        ) as pool:
            for done, (_, seconds) in enumerate(pool.imap_unordered(_cache_job, jobs), 1):
                if done % 20 == 0 or done == len(jobs):
                    logger.info(
                        f"sid1 {split}: {done}/{len(jobs)}, last {seconds:.2f}s, total {time.time() - started:.0f}s"
                    )
    return feature_dir(version, "train").parent
