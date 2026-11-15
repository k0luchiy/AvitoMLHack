"""User x category statistics from the user's own train impressions (H-012). Uses labels, never val/test.

32% of val users have impressions in train, including impressions without a click — negative feedback that
the history (actions only) does not have. Per (user, category of the candidate): impressions, a CTR smoothed
towards the user's CTR, its lift over the user's CTR and the category's share of the user's impressions.
Within a feed the user is fixed, so only the category-dependent part matters for ranking.

Time holdout as item statistics (`features/item_stats.py`): until_<date>.parquet from train feeds before
<date> for train rows from a later date, full.parquet from all train for val/test. `user_id = 0` (unknown) is
not used. Counts are per million feeds of the window, so windows of different length are comparable.
"""
from pathlib import Path

import polars as pl

from ..core.paths import work_dir
from ..loaders.reader import impression_files
from .item_stats import msk_timestamp

COLUMNS = ["uc_n", "uc_ctr", "uc_lift", "uc_share", "u_n"]
USER_PRIOR = 20.0      # pseudo-impressions pulling the user's CTR to the global CTR
CATEGORY_PRIOR = 10.0  # pseudo-impressions pulling the user x category CTR to the user's CTR


def compute_user_cat_stats(feeds: pl.LazyFrame) -> pl.DataFrame:
    """feeds: raw train rows (user_id, category_id and target as lists) -> one row per (user_id, category_id)."""
    feeds = feeds.filter(pl.col("user_id") != 0)
    n_feeds = feeds.select(pl.len()).collect(engine="streaming").item()
    per_million = 1e6 / max(n_feeds, 1)
    uc = (
        feeds.select("user_id", "category_id", "target").explode("category_id", "target")
        .group_by("user_id", "category_id")
        .agg(pl.len().cast(pl.Float64).alias("_n"), pl.col("target").cast(pl.Float64).sum().alias("_k"))
        .collect(engine="streaming")
    )
    prior = uc["_k"].sum() / max(uc["_n"].sum(), 1.0)
    user = uc.group_by("user_id").agg(pl.col("_n").sum().alias("_un"), pl.col("_k").sum().alias("_uk"))
    return (
        uc.join(user, on="user_id")
        .with_columns(((pl.col("_uk") + USER_PRIOR * prior) / (pl.col("_un") + USER_PRIOR)).alias("_uctr"))
        .with_columns(((pl.col("_k") + CATEGORY_PRIOR * pl.col("_uctr")) / (pl.col("_n") + CATEGORY_PRIOR)).alias("_ucctr"))
        .select(
            "user_id", "category_id",
            (pl.col("_n") * per_million).cast(pl.Float32).alias("uc_n"),
            pl.col("_ucctr").cast(pl.Float32).alias("uc_ctr"),
            (pl.col("_ucctr") / pl.col("_uctr")).cast(pl.Float32).alias("uc_lift"),
            (pl.col("_n") / pl.col("_un")).cast(pl.Float32).alias("uc_share"),
            (pl.col("_un") * per_million).cast(pl.Float32).alias("u_n"),
        )
    )


def build_user_cat_stats(until: str) -> Path:
    out = work_dir() / "user_cat_stats"
    out.mkdir(parents=True, exist_ok=True)
    feeds = pl.scan_parquet(impression_files("train"))
    compute_user_cat_stats(feeds.filter(pl.col("timestamp") < msk_timestamp(until))).write_parquet(out / f"until_{until}.parquet")
    compute_user_cat_stats(feeds).write_parquet(out / "full.parquet")
    return out


def user_cat_stats_table(kind: str, until: str | None = None) -> pl.DataFrame:
    name = "full.parquet" if kind == "full" else f"until_{until}.parquet"
    path = work_dir() / "user_cat_stats" / name
    if not path.exists():
        raise FileNotFoundError(f"{path}: run tools/build_user_cat_stats.py first")
    return pl.read_parquet(path)
