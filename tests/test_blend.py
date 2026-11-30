"""Blend of finished experiments (H-018): in-feed z-scores, fixed weights, no fitting on val."""
import numpy as np
import polars as pl
import pytest

from avito_rank.core.config import Config
from avito_rank.metrics import ndcg
from avito_rank.training import train
from avito_rank.training.blend import blend_scores, feed_zscore

FEEDS, SIZE = 60, 10


def write_member(work, exp_id, score, split="val"):
    folder = work / "runs" / exp_id
    folder.mkdir(parents=True, exist_ok=True)
    n = FEEDS * SIZE
    pl.DataFrame({"feed_id": np.repeat(np.arange(FEEDS), SIZE).astype(np.int32),
                  "item_id": np.arange(n, dtype=np.int32), "score": score}).write_parquet(folder / f"{split}_pred.parquet")


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    rng = np.random.default_rng(0)
    n = FEEDS * SIZE
    relevance = rng.normal(size=n)
    target = (relevance + rng.normal(scale=0.7, size=n) > 1.0).astype(np.int8)
    folder = tmp_path / "features" / "t" / "val"
    folder.mkdir(parents=True)
    feed = np.repeat(np.arange(FEEDS), SIZE).astype(np.int32)
    pl.DataFrame({"feed_id": feed, "item_id": np.arange(n, dtype=np.int32), "target": target,
                  "hist_len": np.full(n, 10, np.int16)}).write_parquet(folder / "0000.parquet")
    # Two members on very different scales, each with its own noise.
    write_member(tmp_path, "E-a", 1000.0 * (relevance + rng.normal(scale=0.8, size=n)))
    write_member(tmp_path, "E-b", 0.001 * (relevance + rng.normal(scale=0.8, size=n)))
    return tmp_path


def test_feed_zscore_is_standardised_inside_the_feed_and_zero_for_constant_feeds():
    frame = pl.DataFrame({"feed_id": [1, 1, 1, 2, 2], "s": [1.0, 2.0, 3.0, 5.0, 5.0]})
    z = frame.select(feed_zscore(pl.col("s")))["s"].to_numpy()
    assert np.allclose(z[:3], [-1.2247449, 0.0, 1.2247449]) and np.allclose(z[3:], 0.0)


def test_blend_is_scale_free_and_has_no_ties_where_rank_mean_has(work):
    scores = blend_scores("val", {"members": ["E-a", "E-b"]})
    a = pl.read_parquet(work / "runs" / "E-a" / "val_pred.parquet")
    b = pl.read_parquet(work / "runs" / "E-b" / "val_pred.parquet")
    za = a.select(feed_zscore(pl.col("score")))["score"].to_numpy()
    zb = b.select(feed_zscore(pl.col("score")))["score"].to_numpy()
    assert np.allclose(scores["score"].to_numpy(), (za + zb) / 2)
    ranks = (a.select(pl.col("score").rank().over("feed_id"))["score"]
             + b.select(pl.col("score").rank().over("feed_id"))["score"])
    rank_ties = pl.DataFrame({"f": a["feed_id"], "r": ranks}).group_by("f", "r").len()["len"].max()
    blend_ties = scores.group_by("feed_id", "score").len()["len"].max()
    assert rank_ties > 1 and blend_ties == 1


def test_weights_are_normalised_and_validated(work):
    only_a = blend_scores("val", {"members": ["E-a", "E-b"], "weights": [3.0, 0.0]})
    a = pl.read_parquet(work / "runs" / "E-a" / "val_pred.parquet")
    assert np.allclose(only_a["score"].to_numpy(), a.select(feed_zscore(pl.col("score")))["score"].to_numpy())
    for bad in ({"members": ["E-a"]}, {"members": ["E-a", "E-a"]}, {"members": ["E-a", "E-b"], "weights": [1.0]},
                {"members": ["E-a", "E-b"], "weights": [-1.0, 2.0]}):
        with pytest.raises(ValueError):
            blend_scores("val", bad)
    with pytest.raises(FileNotFoundError):
        blend_scores("test", {"members": ["E-a", "E-b"]})


def test_members_must_score_the_same_rows(work):
    short = pl.read_parquet(work / "runs" / "E-b" / "val_pred.parquet").head(FEEDS * SIZE - 1)
    short.write_parquet(work / "runs" / "E-b" / "val_pred.parquet")
    with pytest.raises(ValueError, match="rows"):
        blend_scores("val", {"members": ["E-a", "E-b"]})


def test_train_blend_writes_a_regular_run(work):
    cfg = Config({
        "_path": str(work / "config.py"), "update_readme": False,
        "experiment": {"id": "E-blend", "seed": 1, "baseline": "E-a"},
        "data": {"feature_version": "t"},
        "blend": {"members": ["E-a", "E-b"], "weights": None},
        "hooks": [{"type": "logger"}],
    })
    results = train(cfg)
    run = work / "runs" / "E-blend"
    pred = pl.read_parquet(run / "val_pred.parquet")
    assert pred.height == FEEDS * SIZE and (run / "model" / "model.json").exists()
    val = pl.read_parquet(work / "features" / "t" / "val" / "0000.parquet")
    expected = ndcg(val["feed_id"].to_numpy(), blend_scores("val", cfg.blend)["score"].to_numpy(), val["target"].to_numpy())
    assert results["val"]["ndcg"] == pytest.approx(expected)
    assert results["train"]["members"] == ["E-a", "E-b"] and "vs_baseline" in results


def test_blend_report_lists_members_instead_of_train_size(tmp_path):
    from avito_rank.training.report import render
    results = {"experiment": "E-blend", "finished": "2026-11-13T00:00:00", "git": {"commit": "abc", "dirty": False},
               "val": {"ndcg": 0.5, "ndcg_at_10": 0.4, "ndcg_at_30": 0.45}, "best_step": 0, "n_features": 2,
               "train_time_sec": 1, "train": {"members": ["E-a", "E-b"], "weights": [0.5, 0.5]},
               "slices": {}}
    text = render(results, tmp_path)
    assert "`E-a` (0.5), `E-b` (0.5)" in text and "лент / строк" not in text


def test_blend_scores_reads_custom_pred_name_for_aged_val(work):
    write_member(work, "E-a", np.ones(FEEDS * SIZE), split="val_aged_dummy")
    # Write val_aged.parquet explicitly for both members.
    n = FEEDS * SIZE
    feed = np.repeat(np.arange(FEEDS), SIZE).astype(np.int32)
    item = np.arange(n, dtype=np.int32)
    pl.DataFrame({"feed_id": feed, "item_id": item, "score": np.arange(n, dtype=np.float64)}).write_parquet(
        work / "runs" / "E-a" / "val_aged.parquet"
    )
    pl.DataFrame({"feed_id": feed, "item_id": item, "score": np.arange(n, dtype=np.float64) * 2.0}).write_parquet(
        work / "runs" / "E-b" / "val_aged.parquet"
    )
    aged = blend_scores("val", {"members": ["E-a", "E-b"]}, pred_name="val_aged.parquet")
    orig = blend_scores("val", {"members": ["E-a", "E-b"]})
    assert not np.allclose(aged["score"].to_numpy(), orig["score"].to_numpy())
