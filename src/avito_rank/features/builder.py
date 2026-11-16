"""Feature cache: one output parquet per raw shard, written to
$AVITO_WORK_DIR/features/<version>/<split>/<shard>.parquet together with a manifest.

Existing shards are skipped, so an interrupted build can simply be restarted.
Workers use the "spawn" start method with BLAS pinned to one thread: forked
workers with multithreaded BLAS oversubscribe the CPU and run ~40x slower.
"""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

from loguru import logger

from ..core.paths import feature_dir
from ..loaders.reader import impression_files

_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _process_shard(job: tuple) -> tuple[str, float]:
    split, source, target, block_names, history_cap = job
    if Path(target).exists():
        return target, 0.0
    import numpy as np
    import polars as pl

    from ..core.registry import FEATURES
    from ..loaders.embeddings import load_embeddings
    from ..loaders.reader import explode_candidates
    from . import blocks  # noqa: F401  (registers blocks)
    from .base import FeedContext

    started = time.time()
    table = load_embeddings(split)
    feature_blocks = [FEATURES.get(name)() for name in block_names]
    feeds = pl.read_parquet(source)
    columns: dict[str, list] = {}
    for row in feeds.iter_rows(named=True):
        ctx = FeedContext(row, table, history_cap=history_cap)
        for block in feature_blocks:
            for name, values in block.compute(ctx).items():
                columns.setdefault(name, []).append(np.asarray(values, np.float32))
    flat = explode_candidates(feeds).with_columns(
        [pl.Series(name, np.concatenate(columns[name])) for name in sorted(columns)]  # canonical order
    )
    tmp = Path(target).with_suffix(".tmp")
    flat.write_parquet(tmp)
    tmp.rename(target)  # atomic: a killed worker never leaves a truncated shard
    return target, time.time() - started


def build_features(split: str, version: str, blocks: list[str], max_files: int = 0, workers: int = 8,
                   history_cap: int | None = None) -> Path:
    if history_cap is not None and history_cap < 0:
        raise ValueError(f"history_cap must be non-negative, got {history_cap}")
    out = feature_dir(version, split)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "_manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous["blocks"] != list(blocks):
            raise ValueError(f"{out} was built with blocks {previous['blocks']}; "
                             f"use a new feature version for {blocks}")
        if previous.get("history_cap") != history_cap:
            raise ValueError(f"{out} was built with history_cap={previous.get('history_cap')}; "
                             f"use a new feature version for history_cap={history_cap}")
    manifest.write_text(json.dumps({"version": version, "split": split, "blocks": list(blocks),
                                    "history_cap": history_cap}, indent=2))

    files = impression_files(split)
    if max_files:
        files = files[:max_files]
    jobs = [(split, str(f), str(out / f"{i:04d}.parquet"), list(blocks), history_cap)
            for i, f in enumerate(files)]
    for var in _BLAS_VARS:
        os.environ[var] = "1"
    started = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for done, (path, seconds) in enumerate(pool.imap_unordered(_process_shard, jobs), 1):
            if done % 10 == 0 or done == len(jobs):
                logger.info(f"{split}: {done}/{len(jobs)} shards, last {seconds:.1f}s, total {time.time() - started:.0f}s")
    return out
