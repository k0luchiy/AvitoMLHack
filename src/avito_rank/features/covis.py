"""Co-visitation features from train histories (H-023). No labels are used.

Train histories are an interaction log shared across splits by `item_id`: a pair (user, item)
means the item is in the history of at least one of the user's train feeds. For a candidate c
and the unique history items h of a feed, co(c, h) = sum over other users u having both of
1 / deg(u), deg(u) = max number of unique history items in one of u's feeds of the window
(independent of which items the pair table keeps). Counts are per million users of the window.

Time-based holdout, mirroring item statistics (`features/item_stats.py`):

  until matrix  pairs first seen in feeds before `until` (MSK), degrees of those feeds;
                used for train rows from `train_from` (> until) only, other train rows get NaN.
                A clicked candidate enters the history of the user's later feeds, so pairs
                from feeds after a row would leak its label;
  full matrix   pairs of all train feeds; used for val and test rows.

Histories of val/test never enter the pair table. The row's own user is excluded from the
neighbours; whether the candidate is in that user's older train history is a separate
column (`cf_own`). The cache is an extra feature version (`data.extra_feature_versions`),
one parquet per raw shard with keys (feed_id, item_id) and COLUMNS.
"""
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from loguru import logger

from ..core.paths import feature_dir, work_dir
from ..loaders.reader import explode_candidates, impression_files
from .item_stats import msk_timestamp

COLUMNS = ["cf_sum", "cf_rec", "cf_max", "cf_nh", "cf_own"]
DECAY = 0.98          # weight of the history item by the index of its newest occurrence (0 = newest)
MIN_TERM = 1e-3       # one neighbour adds >= 1/256 (histories are capped at 256): smaller is float noise
PARTS = 8             # user partitions of the pair pass (bounded memory)


# --- pair table -----------------------------------------------------------------------------
def shard_pairs(path, keys: pl.Series, until_ts: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One raw train shard -> unique (user_id, item_id, first_ts) for items in `keys`, and per-user
    degrees (max unique history items in a feed: over all feeds and over feeds before until_ts)."""
    df = pl.read_parquet(path, columns=["user_id", "timestamp", "history__item_id"]).filter(pl.col("user_id") != 0)
    degrees = df.group_by("user_id").agg(
        pl.col("history__item_id").list.n_unique().max().alias("deg_full"),
        pl.col("history__item_id").list.n_unique().filter(pl.col("timestamp") < until_ts).max().alias("deg_until"),
    )
    pairs = (
        df.explode("history__item_id").rename({"history__item_id": "item_id"})
        .filter(pl.col("item_id").is_in(keys.implode()) & (pl.col("item_id") != 0))
        .group_by("user_id", "item_id").agg(pl.col("timestamp").min().alias("first_ts"))
    )
    return pairs, degrees


def _pair_job(job):
    batch, paths, keys_path, until_ts, tmp = job
    keys = pl.read_parquet(keys_path)["item_id"]
    pairs, degrees = zip(*(shard_pairs(p, keys, until_ts) for p in paths))
    pairs = pl.concat(pairs)
    for part in range(PARTS):
        pairs.filter(pl.col("user_id") % PARTS == part).write_parquet(Path(tmp) / f"p{part}_{batch:04d}.parquet")
    pl.concat(degrees).write_parquet(Path(tmp) / f"deg_{batch:04d}.parquet")
    return batch


def key_items(train_files: int, train_from_ts: int, splits=("val", "test", "train"), train_start: int = 0) -> pl.Series:
    """Items that can be looked up: candidates and history items of the given splits (train: the window of
    shards [train_start, train_files))."""
    frames = []
    for split in splits:
        files = impression_files(split)
        if split == "train":
            files = files[train_start:train_files]
        scan = pl.scan_parquet(files)
        if split == "train":
            scan = scan.filter(pl.col("timestamp") >= train_from_ts)
        for column in ("item_id", "history__item_id"):
            frames.append(scan.select(pl.col(column).explode().alias("item_id")).unique().collect(engine="streaming"))
    return pl.concat(frames).unique()["item_id"].sort()


def build_pairs(out: Path, train_files: int, until: str, train_from: str, workers: int = 3) -> None:
    """Pass over all raw train shards -> out/pairs.parquet (user_id, item_id, first_ts), out/degrees.parquet."""
    until_ts = msk_timestamp(until)
    tmp = out / "_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    keys = key_items(train_files, msk_timestamp(train_from))
    pl.DataFrame({"item_id": keys}).write_parquet(tmp / "keys.parquet")
    logger.info(f"covis: {len(keys)} key items")
    files = [str(f) for f in impression_files("train")]
    jobs = [(b, files[i:i + 16], str(tmp / "keys.parquet"), until_ts, str(tmp)) for b, i in enumerate(range(0, len(files), 16))]
    started = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for done, _ in enumerate(pool.imap_unordered(_pair_job, jobs), 1):
            if done % 8 == 0 or done == len(jobs):
                logger.info(f"covis pairs: {done}/{len(jobs)} batches, {time.time() - started:.0f}s")
    parts = []
    for part in range(PARTS):
        parts.append(
            pl.scan_parquet(sorted(tmp.glob(f"p{part}_*.parquet")))
            .group_by("user_id", "item_id").agg(pl.col("first_ts").min()).collect(engine="streaming"))
    pl.concat(parts).write_parquet(out / "pairs.parquet")
    del parts
    pl.scan_parquet(sorted(tmp.glob("deg_*.parquet"))).group_by("user_id").agg(
        pl.col("deg_full").max(), pl.col("deg_until").max()).collect().write_parquet(out / "degrees.parquet")
    shutil.rmtree(tmp)


# --- matrix and per-feed features -------------------------------------------------------------
def _lookup(keys: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Position of each key in the sorted `table`, -1 if absent."""
    if not len(table):
        return np.full(len(keys), -1, np.int64)
    pos = np.minimum(np.searchsorted(table, keys), len(table) - 1)
    return np.where(table[pos] == keys, pos, -1)


def _indptr(sorted_keys: np.ndarray, n: int) -> np.ndarray:
    counts = np.bincount(sorted_keys, minlength=n)
    out = np.zeros(n + 1, np.int64 if counts.sum() >= 2**31 else np.int32)
    np.cumsum(counts, out=out[1:])
    return out


class CoVis:
    """Users x items matrix with weights 1/sqrt(deg(u)), so A[:, c].T @ A[:, h] = sum_u 1/deg(u)."""

    def __init__(self, user_id, item_id, degree_user, degree):
        """user_id, item_id: pairs of the window; degree_user, degree: per-user degree of the window."""
        pairs = pl.DataFrame({"user_id": np.asarray(user_id, np.int64), "item_id": np.asarray(item_id, np.int64)})
        degrees = pl.DataFrame({"user_id": np.asarray(degree_user, np.int64), "deg": np.asarray(degree, np.float64)})
        self._fill(pairs, degrees)

    @classmethod
    def from_frames(cls, pairs: pl.DataFrame, degrees: pl.DataFrame) -> "CoVis":
        """pairs: (user_id, item_id) unique; degrees: (user_id, deg). Built from sorted int32 columns
        (no COO and no int64 copies: the train window has ~10^8 pairs)."""
        self = cls.__new__(cls)
        self._fill(pairs, degrees)
        return self

    def _fill(self, pairs: pl.DataFrame, degrees: pl.DataFrame) -> None:
        degrees = degrees.sort("user_id").with_row_index("u")
        self.users = degrees["user_id"].to_numpy()
        weight = (1.0 / np.sqrt(np.maximum(degrees["deg"].to_numpy().astype(np.float64), 1.0))).astype(np.float32)
        self.scale = 1e6 / max(int((degrees["deg"] > 0).sum()), 1)
        frame = pairs.lazy().select(
            pl.col("user_id"), (pl.col("item_id").rank("dense") - 1).cast(pl.Int32).alias("i"), pl.col("item_id"))
        frame = frame.join(degrees.lazy().select("user_id", pl.col("u").cast(pl.Int32)), on="user_id", how="left") \
            .select("u", "i", "item_id").collect()
        if frame["u"].null_count():
            raise ValueError("every pair's user needs a degree")
        self.items = frame.select(pl.col("item_id").unique().sort())["item_id"].to_numpy()
        frame = frame.drop("item_id")
        shape = (len(self.users), len(self.items))
        frame = frame.sort("i", "u")
        rows = frame["u"].to_numpy()
        self.csc = sp.csc_matrix((weight[rows], rows, _indptr(frame["i"].to_numpy(), shape[1])), shape=shape, copy=False)
        del rows
        frame = frame.sort("u", "i")
        cols = frame["i"].to_numpy()
        self.csr = sp.csr_matrix((weight[frame["u"].to_numpy()], cols, _indptr(frame["u"].to_numpy(), shape[0])),
                                 shape=shape, copy=False)

    _ARRAYS = ("users", "items", "csc.data", "csc.indices", "csc.indptr", "csr.data", "csr.indices", "csr.indptr")

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name in self._ARRAYS:
            obj, _, attr = name.rpartition(".")
            np.save(folder / f"{name}.npy", getattr(getattr(self, obj) if obj else self, attr))
        (folder / "scale.json").write_text(json.dumps({"scale": self.scale, "shape": list(self.csc.shape)}))

    @classmethod
    def open(cls, folder: Path) -> "CoVis":
        """Memory-mapped (read-only, shared page cache between worker processes)."""
        a = {name: np.load(folder / f"{name}.npy", mmap_mode="r") for name in cls._ARRAYS}
        meta = json.loads((folder / "scale.json").read_text())
        self = cls.__new__(cls)
        self.users, self.items, self.scale = a["users"], a["items"], meta["scale"]
        shape = tuple(meta["shape"])
        self.csc = sp.csc_matrix((a["csc.data"], a["csc.indices"], a["csc.indptr"]), shape=shape, copy=False)
        self.csr = sp.csr_matrix((a["csr.data"], a["csr.indices"], a["csr.indptr"]), shape=shape, copy=False)
        return self

    def features(self, candidates, history, user_id: int) -> dict[str, np.ndarray]:
        cand = np.asarray(candidates, np.int64)
        m = len(cand)
        out = {c: np.zeros(m, np.float32) for c in COLUMNS}
        cidx = _lookup(cand, self.items)
        ok = cidx >= 0
        own = np.empty(0, np.int64)
        urow = _lookup(np.array([user_id], np.int64), self.users)[0] if user_id != 0 else -1
        if urow >= 0:
            own = self.csr.indices[self.csr.indptr[urow]:self.csr.indptr[urow + 1]]
            self_term = float(self.csr.data[self.csr.indptr[urow]]) ** 2 if len(own) else 0.0
            out["cf_own"][ok] = np.isin(cidx[ok], own)
        hist = np.asarray(history if history is not None else [], np.int64)
        hist_items, first = np.unique(hist, return_index=True)
        keep = hist_items != 0
        hidx = _lookup(hist_items[keep], self.items)
        first = first[keep][hidx >= 0]
        hidx = hidx[hidx >= 0]
        if not ok.any() or not len(hidx):
            return out
        co = (self.csc[:, cidx[ok]].T @ self.csc[:, hidx]).toarray().astype(np.float64)
        if len(own):
            c_own, h_own = np.isin(cidx[ok], own), np.isin(hidx, own)
            co[np.ix_(c_own, h_own)] -= self_term
        co[co < MIN_TERM] = 0.0
        co *= self.scale
        out["cf_sum"][ok] = co.sum(1)
        out["cf_rec"][ok] = co @ (DECAY ** first.astype(np.float64))
        out["cf_max"][ok] = co.max(1)
        out["cf_nh"][ok] = (co > 0).sum(1)
        return out


def load_covis(folder: Path, kind: str, until: str, items: pl.Series | None = None) -> CoVis:
    """kind: "until" (train rows) or "full" (val/test); `items`: keep only pairs of these items."""
    pairs = pl.scan_parquet(folder / "pairs.parquet")
    column = "deg_full"
    if kind == "until":
        pairs = pairs.filter(pl.col("first_ts") < msk_timestamp(until))
        column = "deg_until"
    if items is not None:
        pairs = pairs.filter(pl.col("item_id").is_in(items.implode()))
    pairs = pairs.select("user_id", "item_id").collect(engine="streaming")
    degrees = pl.read_parquet(folder / "degrees.parquet").select("user_id", pl.col(column).alias("deg")) \
        .filter(pl.col("deg").fill_null(0) > 0)
    return CoVis.from_frames(pairs, degrees)


# --- cache ------------------------------------------------------------------------------------
_COVIS: CoVis | None = None  # per worker process, memory-mapped from the saved matrix


def _open_worker(folder: str) -> None:
    global _COVIS
    _COVIS = CoVis.open(Path(folder))


def shard_features(source, covis: CoVis, from_ts: int | None = None) -> pl.DataFrame:
    """Raw shard -> candidate rows (feed_id, item_id, *COLUMNS); feeds before from_ts get NaN."""
    feeds = pl.read_parquet(source, columns=["feed_id", "timestamp", "user_id", "item_id", "history__item_id"])
    columns: dict[str, list] = {c: [] for c in COLUMNS}
    for row in feeds.iter_rows(named=True):
        m = len(row["item_id"])
        if from_ts is not None and row["timestamp"] < from_ts:
            values = {c: np.full(m, np.nan, np.float32) for c in COLUMNS}
        else:
            values = covis.features(row["item_id"], row["history__item_id"], row["user_id"])
        for c in COLUMNS:
            columns[c].append(values[c])
    flat = explode_candidates(feeds.select("feed_id", "timestamp", "user_id", "item_id")).select("feed_id", "item_id")
    return flat.with_columns([pl.Series(c, np.concatenate(columns[c]) if columns[c] else [], dtype=pl.Float32)
                              for c in COLUMNS])


def _cache_job(job) -> tuple[str, float]:
    source, target, from_ts = job
    started = time.time()
    frame = shard_features(source, _COVIS, from_ts)
    tmp = Path(target).with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.rename(target)
    return target, time.time() - started


def _shard_index(target: str) -> int:
    return int(Path(target).stem)


def build_cache(version: str, until: str, train_from: str, train_files: int, splits=("val", "test", "train"),
                workers: int = 3, aged_eval: bool = False, pairs_version: str | None = None) -> Path:
    """Feature version `version` for the given splits; train covers the first `train_files` shards.

    aged_eval: val/test also get pairs of feeds before `until` (as stale as test will be against all of
    train, H-025) — an evaluation-only version, val/test only. pairs_version: reuse the pair table of
    another version built with the same `until` (it holds val/test items)."""
    if train_from < until:
        raise ValueError(f"train_from {train_from} must not precede until {until}")
    if aged_eval and "train" in splits:
        raise ValueError("aged_eval versions are for val/test only; train rows use the normal version")
    pairs_dir = work_dir() / "covis" / version
    params = {"version": version, "kind": "covis", "until": until, "train_from": train_from,
              "train_files": train_files, "columns": COLUMNS, "decay": DECAY}
    if aged_eval:
        params["aged_eval"] = True
    if pairs_version:
        params["pairs_version"] = pairs_version
    pairs_dir.mkdir(parents=True, exist_ok=True)
    params_file = pairs_dir / "_params.json"
    rebuild = not (pairs_dir / "pairs.parquet").exists()
    if params_file.exists():
        previous = json.loads(params_file.read_text())
        if {k: v for k, v in previous.items() if k != "train_files"} != {k: v for k, v in params.items() if k != "train_files"}:
            raise ValueError(f"{pairs_dir} was built with {params_file.read_text()}; use a new version")
        # More train shards: the pair table is rebuilt for a larger item set. Features do not depend on which
        # items the table keeps (only the looked-up ones matter), so shards already built stay valid.
        rebuild = rebuild or previous["train_files"] < train_files
        params["train_files"] = max(previous["train_files"], train_files)
    params_file.write_text(json.dumps(params, indent=2))
    pairs_src = work_dir() / "covis" / (pairs_version or version)
    if pairs_version:
        source = json.loads((pairs_src / "_params.json").read_text())
        if source["until"] != until or not (pairs_src / "pairs.parquet").exists():
            raise ValueError(f"pairs_version {pairs_version}: needs a built pair table with until={until}")
    elif rebuild:
        build_pairs(pairs_dir, params["train_files"], until, train_from, workers)
    for split in splits:
        out = feature_dir(version, split)
        out.mkdir(parents=True, exist_ok=True)
        (out / "_manifest.json").write_text(json.dumps({**params, "split": split}, indent=2))
        files = impression_files(split)[:train_files] if split == "train" else impression_files(split)
        from_ts = msk_timestamp(train_from) if split == "train" else None
        jobs = [(str(f), str(out / f"{i:04d}.parquet"), from_ts) for i, f in enumerate(files)
                if not (out / f"{i:04d}.parquet").exists()]
        if not jobs:
            continue
        kind = "until" if split == "train" or aged_eval else "full"
        served = ("train",) if split == "train" else ("val", "test")
        if split == "train":  # matrix over the items of the shards still to build
            lo, hi = min(_shard_index(j[1]) for j in jobs), max(_shard_index(j[1]) for j in jobs) + 1
            matrix_dir, keys = pairs_dir / f"matrix_until_{lo:04d}-{hi:04d}", (hi, lo)
        else:
            matrix_dir = pairs_dir / ("matrix_until_eval" if aged_eval else f"matrix_{kind}")
            keys = (train_files, 0)
        if not (matrix_dir / "scale.json").exists():
            covis = load_covis(pairs_src, kind, until, key_items(keys[0], msk_timestamp(train_from), served, keys[1]))
            logger.info(f"covis {kind}: matrix {covis.csc.shape}, nnz {covis.csc.nnz}")
            covis.save(matrix_dir)
            del covis
        started = time.time()
        # spawn, not fork: forking after polars started its thread pool can deadlock
        with mp.get_context("spawn").Pool(workers, initializer=_open_worker, initargs=(str(matrix_dir),)) as pool:
            for done, (_, seconds) in enumerate(pool.imap_unordered(_cache_job, jobs), 1):
                if done % 10 == 0 or done == len(jobs):
                    logger.info(f"covis {split}: {done}/{len(jobs)}, last {seconds:.1f}s, total {time.time() - started:.0f}s")
    return feature_dir(version, "train").parent


def covis_train_from(version: str) -> str | None:
    """First MSK date with co-visitation values in a train cache of `version` (None: not a covis version)."""
    path = feature_dir(version, "train") / "_manifest.json"
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    return manifest["train_from"] if manifest.get("kind") == "covis" else None
