"""In-feed context features (computed at load time, not cached): rank percentile and
deviation from the feed mean for selected columns, feed size, category share in feed.
Ranking metrics only compare candidates within a feed, so relative features matter."""
import polars as pl

DEFAULT_COLUMNS = ["f1", "f2", "f3", "f4", "f5", "dot", "cos", "h_max", "h_max8", "h_wmean", "h_top5", "h_centroid",
                   "h_centroid16", "h_mean", "cat_frac", "cat_wcnt", "cc_mean", "h_max_t1", "h_max_t2", "h_max_t3"]


def add_context(frame: pl.DataFrame, columns: list[str] | None = None) -> pl.DataFrame:
    columns = DEFAULT_COLUMNS if columns is None else columns
    size = pl.len().over("feed_id")
    exprs = [size.cast(pl.Float32).alias("feed_size")]
    for c in columns:
        exprs.append((pl.col(c).rank("average").over("feed_id") / size).cast(pl.Float32).alias(f"{c}_rk"))
        exprs.append((pl.col(c) - pl.col(c).mean().over("feed_id")).cast(pl.Float32).alias(f"{c}_dm"))
    exprs.append((pl.len().over(["feed_id", "category_id"]) / size).cast(pl.Float32).alias("cat_share_feed"))
    return frame.with_columns(exprs)
