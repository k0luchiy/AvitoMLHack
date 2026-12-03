from collections import Counter

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.features.item_stats import msk_timestamp
from avito_rank.loaders.embeddings import load_embeddings
from avito_rank.training.same_item import SameItemTrainFeeds, matched_exposures, same_item_pairwise_loss

from test_nn_ranker import write_split


def test_pair_matching_requires_common_support_and_global_item_cap():
    rows = pl.DataFrame(
        # Positives 10 and 12 exchange their negatives. Positive 19 cannot get a true pair.
        [(10, 1, 7, 0, 1), (11, 2, 7, 0, 0), (12, 3, 8, 1, 1),
         (14, 5, 8, 0, 0), (13, 1, 7, 0, 0), (19, 4, 9, 0, 1)],
        schema=["feed_id", "user_id", "item_id", "candidate", "target"], orient="row",
    ).with_columns(pl.lit(0).alias("size_bin"), pl.lit(0).alias("position_bin"),
                   pl.lit(5).alias("category_id"), pl.lit(1).alias("day"))
    popularity = pl.DataFrame({"item_id": [7, 8, 9], "popularity": [1, 1, 1]})
    counts = Counter()
    pairs = matched_exposures(rows, popularity, 7, 1, counts)
    assert sorted(pairs.tolist()) == [[[10, 0], [11, 0], [14, 0]], [[12, 1], [14, 0], [11, 0]]]
    assert counts == {7: 1, 8: 1}
    assert matched_exposures(rows, popularity, 7, 1, counts).shape == (0, 3, 2)


def test_pair_loss_excludes_padding_is_feed_shift_invariant_and_has_gradients():
    scores = torch.tensor([[0.0, 1.0, 3.0, -torch.inf], [7.0, 7.0, 8.0, float("nan")]],
                          requires_grad=True)
    batch = {
        "c_pad": torch.tensor([[False] * 3 + [True]] * 2),
        "pair_indices": torch.tensor([[0, 2, 1, 0]]),
    }
    loss = same_item_pairwise_loss(scores, batch, std_floor=1e-6)
    assert 0 < loss < np.log(2)
    shifted = same_item_pairwise_loss(scores + torch.tensor([[5.0], [100.0]]), batch, std_floor=1e-6)
    torch.testing.assert_close(loss, shifted)
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    assert torch.count_nonzero(scores.grad[:, -1]) == 0
    flat = torch.ones_like(scores, requires_grad=True)
    same_item_pairwise_loss(flat, batch, std_floor=1e-6).backward()
    assert torch.isfinite(flat.grad).all()


def test_both_arms_stream_identical_real_feeds(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path))
    load_embeddings.cache_clear()
    write_split(tmp_path, "train", 6, 1)
    paths = sorted((tmp_path / "train" / "impressions").glob("*.parquet"))
    start = msk_timestamp("2026-09-17")
    chosen = [([7, 17], [1, 0]), ([7, 88], [0, 1]), ([8, 18], [1, 0]),
              ([8, 99], [0, 1]), ([7, 71], [0, 1]), ([8, 81], [0, 1])]
    for shard, path in enumerate(paths):
        rows = pl.read_parquet(path)
        items, targets = zip(*chosen[3 * shard:3 * shard + 3])
        rows.with_columns(
            # A train row before the cutoff would create a bogus same-item negative.
            pl.Series("timestamp", [start] * 3 if shard == 0 else [start, start - 1, start - 1]),
            pl.Series("item_id", items, dtype=pl.List(pl.Int32)),
            pl.Series("target", targets, dtype=pl.List(pl.Int8)),
            pl.Series("pos", [[0, 1]] * 3, dtype=pl.List(pl.Int16)),
            pl.Series("category_id", [[5, 5]] * 3, dtype=pl.List(pl.Int8)),
            pl.col("user_id") + 1,
            *(pl.col(c).list.head(2) for c in ["f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]),
        ).write_parquet(path)
    cfg = dict(task="same_item_pairwise", pair_seed=42, train_from="2026-09-17",
               timezone="Europe/Moscow", position_bin_width=10, feed_size_upper_bounds=[20, 50, 100, 300],
               popularity_bucket_base=2, max_pairs_per_positive=1, max_pairs_per_item=8,
               score_normalization="feed_zscore", score_std_floor=1e-6, shards_per_pool=16)
    batches = []
    streams = []
    for mode in ("same_item", "shuffled_item"):
        stream = SameItemTrainFeeds(paths, 6, 42, auxiliary={**cfg, "pair_mode": mode},
                                    data_cfg={"train_from": cfg["train_from"]})
        streams.append(stream)
        batches.append(next(iter(stream))[0])
    for key, left in batches[0].items():
        if key != "pair_indices":
            np.testing.assert_equal(left, batches[1][key])
    assert sorted(batches[0]["pair_indices"].tolist()) == [[0, 0, 1, 0], [2, 0, 3, 0]]
    assert sorted(batches[1]["pair_indices"].tolist()) == [[0, 0, 3, 0], [2, 0, 1, 0]]
    assert sorted(streams[0].plans[0][1][:, :, 0].tolist()) == [[10000, 10001, 10003], [10002, 10003, 10001]]
    load_embeddings.cache_clear()
