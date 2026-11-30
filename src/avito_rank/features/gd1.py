"""Content-initialized graph diffusion over train co-visitation pairs (H-063).

`E0` is the content vector of an item from the **train** embedding table; embedding
indices are split-local, so the item_id -> train-row map is built once
(`item_emb_idx.parquet`). The bipartite graph comes from train histories only, as in
``features/covis.py``: pairs first seen before ``until`` for the train window, all train
pairs for val/test. With ``A_hat[u, i] = 1 / deg(u)``:

    U1 = A_hat @ E0,    E1 = D_I^{-1} A_hat^T @ U1

``E1_i`` is the mean content of the items viewed by the users of item ``i`` (a 2-hop
item profile). It exists for history items that appeared in train, so ``cos(e0_c, E1_h)``
reaches cold candidates that have no row in the co-visitation table. The row's own user
is not subtracted: E1 is an item profile, not a user-item co-occurrence count, and the
time holdout already prevents labels from later feeds.
"""
import json
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger

from ..core.paths import feature_dir, work_dir
from ..loaders.embeddings import gather, load_embeddings
from ..loaders.reader import explode_candidates, impression_files
from .covis import _lookup, key_items
from .item_stats import msk_timestamp

COLUMNS = [
    "gd1_ch_max", "gd1_ch_mean", "gd1_ch_top5",
    "gd1_hc_max", "gd1_hc_mean",
    "gd1_cc_max", "gd1_cc_mean",
    "gd1_cu_cos", "gd1_shift_cos", "gd1_shift_norm",
]
EPS = 1e-6
TOP = 5


# --- artifacts: item -> train embedding row, E0, E1 -------------------------------------------
def build_emb_map(files: list[Path], keys: np.ndarray, out_path: Path, workers: int = 8) -> Path:
    """item_id -> row in the train embedding memmap, for the key items only."""
    key_frame = pl.DataFrame({"item_id": np.asarray(keys, np.int64)})

    def one(path: Path) -> pl.DataFrame:
        frame = pl.read_parquet(path, columns=["item_id", "item_id__embedding_idx"])
        frame = frame.explode(["item_id", "item_id__embedding_idx"]).rename(
            {"item_id__embedding_idx": "idx"}
        ).filter(pl.col("idx") >= 0)
        return frame.join(key_frame, on="item_id", how="semi")

    started = time.time()
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(one, files))
    mapping = pl.concat(parts).unique(maintain_order=True)
    duplicates = mapping.group_by("item_id").agg(pl.col("idx").n_unique().alias("n")).filter(pl.col("n") > 1)
    if duplicates.height:
        raise ValueError(f"{duplicates.height} items map to several train embedding rows")
    mapping = mapping.select("item_id", "idx").sort("item_id")
    mapping.write_parquet(out_path)
    logger.info(f"gd1 emb map: {mapping.height} items in {time.time() - started:.0f}s")
    return out_path


def build_e0(emb_map_path: Path, items_path: Path, out_path: Path, dim: int = 128,
             table: np.ndarray | None = None) -> Path:
    """Dense float16 item content matrix in the order of `items.npy`; unseen items are zero."""
    mapping = pl.read_parquet(emb_map_path).sort("item_id")
    items = np.load(items_path)
    mapping_items = mapping["item_id"].to_numpy()
    pos = np.minimum(np.searchsorted(items, mapping_items), max(len(items) - 1, 0))
    if len(items) and not np.array_equal(items[pos], mapping_items):
        raise ValueError("item_emb_idx contains items missing from items.npy")
    table = load_embeddings("train") if table is None else table
    idx = mapping["idx"].to_numpy()
    out = np.zeros((len(items), dim), np.float16)
    for start in range(0, len(idx), 1_000_000):
        stop = min(start + 1_000_000, len(idx))
        out[pos[start:stop]] = np.asarray(table[idx[start:stop]], dtype=np.float16)
    np.save(out_path, out)
    logger.info(f"gd1 E0: {out.shape} float16, {out.nbytes / 1e9:.2f} GB, "
                f"{len(idx)}/{len(items)} items with a train vector")
    return out_path


def diffuse(pairs: pl.DataFrame, degrees: pl.DataFrame, e0: np.ndarray, items: np.ndarray,
            until_ts: int | None = None, chunk: int = 1_000_000,
            dtype=np.float32) -> np.ndarray:
    """`E1 = D_I^-1 A_hat^T (A_hat E0)`, A_hat[u, i] = 1 / deg(u).

    pairs: (user_id, item_id, first_ts); degrees: (user_id, deg); e0 rows follow the sorted
    `items` array. Pairs are dropped when the user or the item is outside the table.
    Item chunks keep the peak memory bounded for the 55M-item key set.
    """
    if until_ts is not None:
        pairs = pairs.filter(pl.col("first_ts") < until_ts)
    deg = degrees.filter(pl.col("deg") > 0).sort("user_id")
    users = deg["user_id"].to_numpy()
    deg_values = deg["deg"].to_numpy().astype(np.float64)
    pair_users = pairs["user_id"].to_numpy()
    if len(users):
        user_pos = np.minimum(np.searchsorted(users, pair_users), len(users) - 1)
        user_ok = users[user_pos] == pair_users
    else:
        user_pos = np.zeros(len(pair_users), np.int64)
        user_ok = np.zeros(len(pair_users), bool)
    pair_items = pairs["item_id"].to_numpy()
    if len(items):
        item_pos = np.minimum(np.searchsorted(items, pair_items), len(items) - 1)
        item_ok = items[item_pos] == pair_items
    else:
        item_pos = np.zeros(len(pair_items), np.int64)
        item_ok = np.zeros(len(pair_items), bool)
    keep = user_ok & item_ok
    if not keep.any():
        return np.zeros((len(items), e0.shape[1]), dtype)
    import scipy.sparse as sp

    rows = user_pos[keep].astype(np.int32)
    cols = item_pos[keep].astype(np.int32)
    weights = 1.0 / deg_values[user_pos[keep]]
    a_hat = sp.coo_matrix((weights, (rows, cols)), shape=(len(users), len(items))).tocsr()
    dim = e0.shape[1]
    u1 = np.zeros((len(users), dim), np.float32)
    for start in range(0, len(items), chunk):
        stop = min(start + chunk, len(items))
        u1 += a_hat[:, start:stop] @ np.asarray(e0[start:stop], np.float32)
    item_degree = np.asarray(a_hat.sum(axis=0)).ravel()
    e1 = np.empty((len(items), dim), dtype)
    for start in range(0, len(items), chunk):
        stop = min(start + chunk, len(items))
        part = a_hat[:, start:stop].T @ u1
        part = part / np.maximum(item_degree[start:stop], EPS)[:, None]
        part[item_degree[start:stop] <= 0] = 0.0
        e1[start:stop] = part.astype(dtype)
    return e1


def build_e1(artifact_dir: Path, until: str, dim: int = 128,
             pairs_path: Path | None = None, degrees_path: Path | None = None) -> Path:
    """Build E1_until (pairs before `until`) and E1_full (all train pairs)."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    items = np.load(artifact_dir / "items.npy")
    e0 = np.load(artifact_dir / "E0.npy", mmap_mode="r")
    pairs = pl.read_parquet(pairs_path or artifact_dir / "pairs.parquet",
                            columns=["user_id", "item_id", "first_ts"])
    degrees = pl.read_parquet(degrees_path or artifact_dir / "degrees.parquet").select(
        "user_id", "deg_full", "deg_until"
    )
    until_ts = msk_timestamp(until)
    e1_until = diffuse(pairs, degrees.select("user_id", "deg_until").rename({"deg_until": "deg"}),
                       e0, items, until_ts, dtype=np.float16)
    np.save(artifact_dir / "E1_until.npy", e1_until)
    e1_full = diffuse(pairs, degrees.select("user_id", "deg_full").rename({"deg_full": "deg"}),
                      e0, items, None, dtype=np.float16)
    np.save(artifact_dir / "E1_full.npy", e1_full)
    (artifact_dir / "_params.json").write_text(json.dumps({
        "kind": "gd1", "until": until, "columns": COLUMNS, "weights": "1/deg(u)",
        "items": len(items), "dim": dim,
    }, indent=2))
    return artifact_dir


# --- per-feed features ------------------------------------------------------------------------
def _unit(vectors: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.linalg.norm(vectors, axis=1)
    ok = valid & (norm > EPS)
    out = vectors / np.maximum(norm, EPS)[:, None]
    out[~ok] = 0.0
    return out, ok


def _aggregate(sim: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """max / mean / mean of the top-5 over a candidate x history matrix; NaN where empty."""
    m, h = sim.shape
    count = valid.sum(1)
    if h == 0:
        nan = np.full(m, np.nan, np.float32)
        return nan, nan, nan
    masked = np.where(valid, sim, -np.inf)
    maximum = masked.max(1)
    maximum[count == 0] = np.nan
    mean = np.where(valid, sim, 0.0).sum(1) / np.maximum(count, 1)
    mean[count == 0] = np.nan
    k = min(TOP, h)
    # NumPy sorts NaN to the end; use -inf for invalid cells so [:, -k:] keeps real cosines,
    # then restore NaN before nanmean (fully invalid rows stay NaN).
    top = np.sort(np.where(valid, sim, -np.inf), axis=1)[:, -k:]
    top = np.where(np.isfinite(top), top, np.nan)
    top_count = np.isfinite(top).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        top_mean = np.nansum(top, axis=1) / np.maximum(top_count, 1)
    top_mean[top_count == 0] = np.nan
    return maximum.astype(np.float32), mean.astype(np.float32), top_mean.astype(np.float32)


def shard_features(feeds: pl.DataFrame, table: np.ndarray, e1: np.ndarray, items: np.ndarray,
                   from_ts: int | None = None) -> pl.DataFrame:
    """Raw feed rows -> one row per candidate with the gd1 columns.

    `table` is the split's embedding memmap, `e1` rows follow the sorted `items` array.
    Feeds before `from_ts` get NaN (the train holdout, as in cf1).
    """
    columns: dict[str, list[np.ndarray]] = {c: [] for c in COLUMNS}
    for row in feeds.iter_rows(named=True):
        m = len(row["item_id"])
        values = {c: np.full(m, np.nan, np.float32) for c in COLUMNS}
        if from_ts is not None and row["timestamp"] < from_ts:
            for c in COLUMNS:
                columns[c].append(values[c])
            continue
        cand = np.asarray(row["item_id"], np.int64)
        hist = np.asarray(row["history__item_id"], np.int64)
        e0_c, ok_c = gather(table, np.asarray(row["item_id__embedding_idx"], np.int64))
        e0_h, ok_h = gather(table, np.asarray(row["history__item_id__embedding_idx"], np.int64))
        e0u_c, ok_c = _unit(e0_c, ok_c)
        e0u_h, ok_h = _unit(e0_h, ok_h)
        e1c_pos = _lookup(cand, items)
        e1h_pos = _lookup(hist, items)
        ok_e1c = e1c_pos >= 0
        ok_e1h = e1h_pos >= 0
        e1_c = np.zeros((m, e1.shape[1]), np.float32)
        e1_c[ok_e1c] = e1[e1c_pos[ok_e1c]]
        e1_h = np.zeros((len(hist), e1.shape[1]), np.float32)
        e1_h[ok_e1h] = e1[e1h_pos[ok_e1h]]
        e1u_c, ok_e1c = _unit(e1_c, ok_e1c)
        e1u_h, ok_e1h = _unit(e1_h, ok_e1h)
        if len(hist):
            values["gd1_ch_max"], values["gd1_ch_mean"], values["gd1_ch_top5"] = _aggregate(
                e0u_c @ e1u_h.T, ok_c[:, None] & ok_e1h[None, :])
            values["gd1_hc_max"], values["gd1_hc_mean"], _ = _aggregate(
                e1u_c @ e0u_h.T, ok_e1c[:, None] & ok_h[None, :])
            values["gd1_cc_max"], values["gd1_cc_mean"], _ = _aggregate(
                e1u_c @ e1u_h.T, ok_e1c[:, None] & ok_e1h[None, :])
        user = np.asarray(row["user_embedding"], np.float32)
        user_norm = np.linalg.norm(user)
        user_ok = user_norm > EPS
        user_unit = user / max(user_norm, EPS)
        cu = e1u_c @ user_unit
        cu[~(ok_e1c & user_ok)] = np.nan
        values["gd1_cu_cos"] = cu.astype(np.float32)
        shift_cos = (e0u_c * e1u_c).sum(1)
        shift_cos[~(ok_c & ok_e1c)] = np.nan
        values["gd1_shift_cos"] = shift_cos.astype(np.float32)
        shift_norm = np.linalg.norm(e1_c - e0_c, axis=1)
        shift_norm[~(ok_c & ok_e1c)] = np.nan
        values["gd1_shift_norm"] = shift_norm.astype(np.float32)
        for c in COLUMNS:
            columns[c].append(values[c])
    flat = explode_candidates(feeds.select("feed_id", "user_id", "item_id"))
    return flat.select("feed_id", "item_id").with_columns([
        pl.Series(c, np.concatenate(columns[c]) if columns[c] else [], dtype=pl.Float32) for c in COLUMNS
    ])


class _Worker:
    def __init__(self, artifact: Path, kind: str, split: str):
        self.items = np.load(artifact / "items.npy")
        self.e1 = np.load(artifact / f"E1_{kind}.npy", mmap_mode="r")
        self.table = load_embeddings(split)


_WORKER: _Worker | None = None


def _open_worker(artifact: str, kind: str, split: str) -> None:
    global _WORKER
    _WORKER = _Worker(Path(artifact), kind, split)


def _cache_job(job) -> tuple[str, float]:
    source, target, from_ts = job
    started = time.time()
    feeds = pl.read_parquet(source)
    frame = shard_features(feeds, _WORKER.table, _WORKER.e1, _WORKER.items, from_ts)
    tmp = Path(target).with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.rename(target)
    return target, time.time() - started


def build_cache(version: str, until: str, train_from: str, train_files: int = 0,
                splits=("val", "test", "train"), workers: int = 4,
                artifact_version: str | None = None) -> Path:
    """Feature version `version` from the diffusion artifacts of `artifact_version`."""
    source = work_dir() / "covis" / (artifact_version or version)
    params = {"version": version, "kind": "gd1", "until": until, "train_from": train_from,
              "train_files": train_files, "columns": COLUMNS}
    for split in splits:
        out = feature_dir(version, split)
        out.mkdir(parents=True, exist_ok=True)
        (out / "_manifest.json").write_text(json.dumps({**params, "split": split}, indent=2))
        files = impression_files(split)
        if split == "train" and train_files:
            files = files[:train_files]
        from_ts = msk_timestamp(train_from) if split == "train" else None
        kind = "until" if split == "train" else "full"
        jobs = [(str(f), str(out / f"{i:04d}.parquet"), from_ts) for i, f in enumerate(files)
                if not (out / f"{i:04d}.parquet").exists()]
        if not jobs:
            continue
        started = time.time()
        with mp.get_context("spawn").Pool(workers, initializer=_open_worker,
                                          initargs=(str(source), kind, split)) as pool:
            for done, (_, seconds) in enumerate(pool.imap_unordered(_cache_job, jobs), 1):
                if done % 10 == 0 or done == len(jobs):
                    logger.info(f"gd1 {split}: {done}/{len(jobs)}, last {seconds:.1f}s, "
                                f"total {time.time() - started:.0f}s")
    return feature_dir(version, "train").parent


def gd1_train_from(version: str) -> str | None:
    """First MSK date with gd1 values in the train cache (None: not a gd1 version)."""
    path = feature_dir(version, "train") / "_manifest.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    return manifest["train_from"] if manifest.get("kind") == "gd1" else None
