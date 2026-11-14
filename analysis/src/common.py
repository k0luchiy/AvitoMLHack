"""Shared helpers for the data analysis scripts.

All paths are resolved from the repository root. The module is deliberately
dependency-light: polars/numpy for data, scipy/sklearn only where needed.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import polars as pl
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "analysis" / "config.yaml"


# --------------------------------------------------------------------------- #
# Config and paths
# --------------------------------------------------------------------------- #
def load_config() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["data_dir"] = (REPO_ROOT / cfg["data_dir"]).resolve()
    cfg["work_dir"] = (REPO_ROOT / cfg["work_dir"]).resolve()
    cfg["output_dir"] = (REPO_ROOT / cfg["output_dir"]).resolve()
    cfg["features_dir"] = cfg["work_dir"] / "features" / cfg["features_version"]
    cfg["runs_dir"] = cfg["work_dir"] / "runs"
    for sub in ("csv", "figures", "report"):
        (cfg["output_dir"] / sub).mkdir(parents=True, exist_ok=True)
    return cfg


def split_files(cfg: dict, split: str, n: int | None = None) -> list[Path]:
    files = sorted((cfg["data_dir"] / split / "impressions").glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(cfg["data_dir"] / split / "impressions")
    return files[:n] if n else files


def feature_files(cfg: dict, split: str, n: int | None = None) -> list[Path]:
    files = sorted((cfg["features_dir"] / split).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"{cfg['features_dir'] / split}: build features first "
            f"(python tools/build_features.py --split {split})"
        )
    return files[:n] if n else files


def scan_raw(cfg: dict, split: str, n: int | None = None) -> pl.LazyFrame:
    return pl.scan_parquet([str(p) for p in split_files(cfg, split, n)])


def scan_features(cfg: dict, split: str, n: int | None = None) -> pl.LazyFrame:
    return pl.scan_parquet([str(p) for p in feature_files(cfg, split, n)])


# --------------------------------------------------------------------------- #
# Raw feed-level statistics
# --------------------------------------------------------------------------- #
def feed_stats(cfg: dict, split: str, n: int | None = None) -> pl.DataFrame:
    """One row per feed with list lengths, positive counts and missing embeddings."""
    lf = scan_raw(cfg, split, n)
    names = lf.collect_schema().names()
    exprs = [
        pl.col("feed_id"),
        pl.col("timestamp"),
        pl.col("user_id"),
        pl.col("item_id").list.len().alias("n_cand"),
        pl.col("history__item_id").list.len().alias("h_len"),
        pl.col("category_id").list.n_unique().alias("n_cat"),
        pl.col("item_id__embedding_idx")
        .list.eval(pl.element() == -1)
        .list.sum()
        .alias("n_missing_item_emb"),
        pl.col("history__item_id__embedding_idx")
        .list.eval(pl.element() == -1)
        .list.sum()
        .alias("n_missing_hist_emb"),
    ]
    if "target" in names:
        exprs.append(pl.col("target").list.sum().alias("n_pos"))
    return lf.select(exprs).collect(engine="streaming")


def candidate_sample(
    cfg: dict,
    split: str,
    n_files: int | None = None,
    n: int | None = None,
    columns: Iterable[str] | None = None,
    seed: int | None = None,
) -> pl.DataFrame:
    """Explode candidate arrays and optionally sample rows."""
    lf = scan_raw(cfg, split, n_files)
    names = lf.collect_schema().names()
    wanted = list(columns or ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5"])
    wanted = [c for c in wanted if c in names]
    df = lf.select("feed_id", *wanted).explode(wanted).collect(engine="streaming")
    if n and df.height > n:
        df = df.sample(n=n, seed=seed or cfg["seed"], shuffle=True)
    return df


# --------------------------------------------------------------------------- #
# Feature cache
# --------------------------------------------------------------------------- #
def load_features(
    cfg: dict,
    split: str,
    n_files: int | None = None,
    columns: Iterable[str] | None = None,
) -> pl.DataFrame:
    lf = scan_features(cfg, split, n_files)
    if columns:
        lf = lf.select(list(columns))
    return lf.collect(engine="streaming")


def feature_schema(cfg: dict, split: str) -> dict:
    return scan_features(cfg, split).collect_schema()


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_ci(
    values: np.ndarray,
    stat=np.mean,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draws[i] = stat(rng.choice(values, size=len(values), replace=True))
    return (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


def bootstrap_group_mean(
    df: pl.DataFrame,
    value_col: str,
    group_col: str = "feed_id",
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Mean over groups (each feed has equal weight), with a group bootstrap CI."""
    g = df.group_by(group_col).agg(pl.col(value_col).mean().alias("v")).sort(group_col)
    vals = g["v"].to_numpy()
    mean = float(vals.mean()) if len(vals) else float("nan")
    lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
    return mean, lo, hi


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    e = np.histogram(expected, bins=qs)[0] / len(expected)
    a = np.histogram(actual, bins=qs)[0] / len(actual)
    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import chi2_contingency

    a = np.asarray(a)
    b = np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=float)
    np.add.at(table, (ai, bi), 1)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.sum()
    return float(math.sqrt(chi2 / (n * (min(table.shape) - 1)))) if n else 0.0


def vif_table(df: pl.DataFrame, columns: list[str], sample: int = 100_000, seed: int = 42) -> pl.DataFrame:
    from sklearn.linear_model import LinearRegression

    if df.height > sample:
        df = df.sample(n=sample, seed=seed, shuffle=True)
    X = df.select(columns).to_numpy().astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    rows = []
    for i, col in enumerate(columns):
        y = X[:, i]
        Xo = np.delete(X, i, axis=1)
        r2 = LinearRegression().fit(Xo, y).score(Xo, y)
        vif = 1.0 / max(1.0 - r2, 1e-12)
        rows.append({"feature": col, "vif": float(vif), "r2": float(r2)})
    return pl.DataFrame(rows).sort("vif", descending=True)


# --------------------------------------------------------------------------- #
# Ranking metrics
# --------------------------------------------------------------------------- #
def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int | None = None) -> float:
    """NDCG with binary gains and pessimistic ties (label 0 before label 1)."""
    y_true = np.asarray(y_true).astype(float)
    y_score = np.asarray(y_score).astype(float)
    order = np.lexsort((y_true, -y_score))
    if k is not None:
        order = order[:k]
    y = y_true[order]
    discounts = 1.0 / np.log2(np.arange(2, len(y) + 2))
    dcg = float(np.dot(y, discounts))
    ideal = np.sort(y_true)[::-1]
    if k is not None:
        ideal = ideal[:k]
    discounts = 1.0 / np.log2(np.arange(2, len(ideal) + 2))
    idcg = float(np.dot(ideal, discounts))
    return dcg / idcg if idcg > 0 else 1.0


def per_feed_ndcg(
    df: pl.DataFrame,
    score_col: str = "score",
    target_col: str = "target",
    feed_col: str = "feed_id",
    k: int | None = None,
) -> pl.DataFrame:
    rows = []
    for feed, part in df.group_by(feed_col, maintain_order=True):
        feed_id = feed[0] if isinstance(feed, tuple) else feed
        y = part[target_col].to_numpy()
        s = part[score_col].to_numpy()
        rows.append(
            {
                "feed_id": feed_id,
                "ndcg": ndcg_at_k(y, s, k=k),
                "n_cand": len(part),
                "n_pos": int(y.sum()),
            }
        )
    return pl.DataFrame(rows)


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #
def save_csv(df: pl.DataFrame, cfg: dict, name: str) -> Path:
    path = cfg["output_dir"] / "csv" / name
    df.write_csv(path)
    print(f"csv: {path.relative_to(REPO_ROOT)} ({df.height} rows)")
    return path


def save_json(obj, cfg: dict, name: str) -> Path:
    path = cfg["output_dir"] / "csv" / name
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"json: {path.relative_to(REPO_ROOT)}")
    return path


def read_frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    _, fm, _ = text.split("---", 2)
    return yaml.safe_load(fm) or {}
