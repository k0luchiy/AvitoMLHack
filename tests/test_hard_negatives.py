"""H-016: train negatives = up to N hardest (in-feed rank of similarity columns) + random up to the limit."""
import numpy as np
import polars as pl
import pytest

from avito_rank.features.tabular import load_table


def write(folder):
    rows = []
    # feed 1: 30 candidates, 1 positive; feed 2: 6 candidates (all negatives kept); feed 3: no hardness values
    for feed, size in ((1, 30), (2, 6), (3, 30)):
        for i in range(size):
            h = None if feed == 3 else float(i)
            rows.append({"feed_id": feed, "timestamp": 0, "user_id": feed, "item_id": feed * 100 + i,
                         "category_id": 1, "h_max": h, "cos": h, "f1": float(-i), "target": int(i == 3)})
    frame = pl.DataFrame(rows).with_columns(pl.col("target").cast(pl.Int8), pl.col("category_id").cast(pl.Int8),
                                            pl.col("h_max", "cos").cast(pl.Float32))
    folder.mkdir(parents=True)
    frame.sample(fraction=1.0, shuffle=True, seed=3).sort("feed_id", maintain_order=True).write_parquet(folder / "0000.parquet")


CFG = {"feature_version": "t", "context": True, "context_columns": ["h_max", "cos", "f1"], "neg_per_feed": 10,
       "neg_hard_per_feed": 4}


def test_hard_plus_random_negatives(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    write(tmp_path / "features" / "t" / "train")
    frame = load_table("train", CFG, seed=0).frame
    neg = frame.filter(pl.col("target") == 0)
    sizes = dict(neg.group_by("feed_id").len().iter_rows())
    assert sizes == {1: 10, 2: 5, 3: 10}  # same total limit; small feed keeps all; no hardness -> random fill
    assert frame.filter(pl.col("target") == 1).height == 3
    items = set(neg.filter(pl.col("feed_id") == 1)["item_id"].to_list())
    assert {129, 128, 127, 126} <= items  # the 4 most similar negatives are always taken
    # deterministic for a seed, different random part for another seed
    again = load_table("train", CFG, seed=0).frame
    assert again["item_id"].to_list() == frame["item_id"].to_list()
    other = set(load_table("train", CFG, seed=5).frame.filter(pl.col("feed_id") == 1)["item_id"].to_list())
    assert {129, 128, 127, 126} <= other
    # context features are computed on the full feed, before sampling
    full = load_table("train", {**CFG, "neg_per_feed": 0}, seed=0).frame
    keyed = full.join(frame.select("feed_id", "item_id"), on=["feed_id", "item_id"], how="semi").sort("feed_id", "item_id")
    cols = ["h_max_rk", "cos_rk", "f1_rk", "feed_size"]
    assert np.allclose(keyed.select(cols).to_numpy(), frame.sort("feed_id", "item_id").select(cols).to_numpy(), equal_nan=True)


def test_hard_negatives_exclusive_with_viewed(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    write(tmp_path / "features" / "t" / "train")
    with pytest.raises(ValueError):
        load_table("train", {**CFG, "neg_viewed_margin": 3}, seed=0)
