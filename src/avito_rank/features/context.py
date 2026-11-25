"""In-feed context features (computed at load time, not cached): rank percentile and
deviation from the feed mean for selected columns, feed size, category share in feed.
Ranking metrics only compare candidates within a feed, so relative features matter.

`add_context_gaps` (H-059) adds `x - max(x)` within the feed or within
`(feed_id, category_id)`: how far a candidate is from the leader of its category in
the current feed, as opposed to its rank/mean over the whole feed.
"""
import polars as pl

DEFAULT_COLUMNS = ["f1", "f2", "f3", "f4", "f5", "dot", "cos", "h_max", "h_max8", "h_wmean", "h_top5", "h_centroid",
                   "h_centroid16", "h_mean", "cat_frac", "cat_wcnt", "cc_mean", "h_max_t1", "h_max_t2", "h_max_t3"]
GAP_SCOPES = ("category", "feed", "both")


def add_context(frame: pl.DataFrame, columns: list[str] | None = None) -> pl.DataFrame:
    columns = DEFAULT_COLUMNS if columns is None else columns
    size = pl.len().over("feed_id")
    exprs = [size.cast(pl.Float32).alias("feed_size")]
    for c in columns:
        exprs.append((pl.col(c).rank("average").over("feed_id") / size).cast(pl.Float32).alias(f"{c}_rk"))
        exprs.append((pl.col(c) - pl.col(c).mean().over("feed_id")).cast(pl.Float32).alias(f"{c}_dm"))
    exprs.append((pl.len().over(["feed_id", "category_id"]) / size).cast(pl.Float32).alias("cat_share_feed"))
    return frame.with_columns(exprs)


def add_context_gaps(frame: pl.DataFrame, columns: list[str], scope: str = "category") -> pl.DataFrame:
    """`x - max(x)` over the full feed or over (feed, category); missing values stay missing.

    Computed before negative sampling, so every candidate of the feed is in the window.
    A single valid candidate (or a tie for the maximum) gets a gap of 0.
    """
    if scope not in GAP_SCOPES:
        raise ValueError(f"context_gap_scope must be one of {GAP_SCOPES}, got {scope!r}")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"context_gap_columns missing from the table: {missing}")
    exprs = []
    for c in columns:
        # NaN is missing (empty history, uncovered co-visitation), not a value.
        value = pl.when(pl.col(c).is_nan()).then(None).otherwise(pl.col(c))
        if scope in ("category", "both"):
            exprs.append((value - value.max().over(["feed_id", "category_id"])).cast(pl.Float32).alias(f"{c}_gapcat"))
        if scope in ("feed", "both"):
            exprs.append((value - value.max().over("feed_id")).cast(pl.Float32).alias(f"{c}_gapfeed"))
    return frame.with_columns(exprs)
