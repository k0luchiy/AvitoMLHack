"""H-020: train negatives only from the viewed part of the feed (pos <= last click + margin)."""
import numpy as np
import polars as pl

from avito_rank.features.tabular import load_table


def write(folder, with_pos):
    rows = []
    for feed, clicks in ((1, {2}), (2, {0, 5}), (3, {30}), (4, {35})):
        for pos in range(40):
            rows.append({"feed_id": feed, "timestamp": 0, "user_id": feed, "item_id": feed * 100 + pos,
                         "category_id": 1, "f1": float(pos), "target": int(pos in clicks), "pos": pos})
    frame = pl.DataFrame(rows).with_columns(pl.col("target").cast(pl.Int8), pl.col("category_id").cast(pl.Int8), pl.col("pos").cast(pl.Int16))
    frame = frame.sample(fraction=1.0, shuffle=True, seed=7).sort("feed_id", maintain_order=True)  # rows not in pos order
    if not with_pos:
        frame = frame.drop("pos")
    folder.mkdir(parents=True)
    frame.write_parquet(folder / "0000.parquet")


def test_negatives_come_only_from_the_viewed_part(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    write(tmp_path / "features" / "t" / "train", with_pos=True)
    write(tmp_path / "features" / "t" / "val", with_pos=False)
    cfg = {"feature_version": "t", "context": True, "context_columns": ["f1"], "neg_per_feed": 5,
           "neg_viewed_margin": 3}
    table = load_table("train", cfg, seed=0)
    frame = table.frame
    last = frame.filter(pl.col("target") == 1).group_by("feed_id").agg(pl.col("pos").max().alias("last"))
    neg = frame.filter(pl.col("target") == 0).join(last, on="feed_id")
    assert (neg["pos"] <= neg["last"] + 3).all()
    sizes = dict(neg.group_by("feed_id").len().iter_rows())
    assert sizes == {1: 5, 2: 5, 3: 5, 4: 5}
    # feed 1: only positions 0..5 qualify (5 negatives), so all of them are kept
    assert sorted(neg.filter(pl.col("feed_id") == 1)["pos"].to_list()) == [0, 1, 3, 4, 5]
    assert frame.filter(pl.col("target") == 1).height == 5
    assert "pos" not in table.features
    # context features are computed on the full feed, before sampling
    full = load_table("train", {**cfg, "neg_per_feed": 0, "neg_viewed_margin": None}, seed=0)
    ctx = [c for c in table.features if c != "f1"]
    keyed = full.frame.join(frame.select("feed_id", "item_id"), on=["feed_id", "item_id"], how="semi")
    assert np.allclose(keyed.sort("feed_id", "item_id").select(ctx).to_numpy(),
                       frame.sort("feed_id", "item_id").select(ctx).to_numpy(), equal_nan=True)
    # val ignores the option (no pos there)
    assert load_table("val", cfg).frame.height == 160
