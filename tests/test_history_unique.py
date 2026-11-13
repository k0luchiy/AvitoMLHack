import numpy as np

from avito_rank.core.registry import FEATURES
from avito_rank.features import blocks  # noqa: F401
from avito_rank.features.base import FeedContext

TABLE = np.random.default_rng(2).integers(-127, 127, (64, 128)).astype(np.int8)


def row(items, emb, m=4):
    h = len(items)
    return {"item_id__embedding_idx": list(range(m)), "category_id": [1] * m, "user_embedding": [1] * 128,
            "history__item_id": items, "history__item_id__embedding_idx": emb,
            "history__event_type": [1] * h, "history__event_source": [1] * h, "history__category_id": [1] * h}


def compute(r):
    return FEATURES.get("history_unique")().compute(FeedContext(r, TABLE)), FeedContext(r, TABLE)


def test_repeated_item_counts_once_with_its_newest_position():
    # item 7 at indices 0, 2, 4 (same embedding row 10); item 8 at 1; item 9 at 3
    out, ctx = compute(row([7, 8, 7, 9, 7], [10, 11, 10, 12, 10]))
    unique = [0, 1, 3]
    assert out["u_n"][0] == 3
    assert np.allclose(out["u_mean"], ctx.sim[:, unique].mean(1))
    assert np.allclose(out["u_top5"], ctx.sim[:, unique].mean(1))  # fewer than 5 items: mean of all
    best = ctx.sim[:, unique].argmax(1)
    assert np.array_equal(out["u_argmax_pos"], np.array(unique)[best])
    assert np.array_equal(out["u_argmax_reps"], np.array([3, 1, 1])[best])
    assert len(out) == 8 and all(len(v) == 4 for v in out.values())


def test_unknown_item_ids_are_not_merged_and_missing_embeddings_are_skipped():
    out, ctx = compute(row([0, 0, 5, 6], [10, 11, -1, 12]))
    assert out["u_n"][0] == 3  # two separate unknown events + item 6; item 5 has no embedding
    assert np.allclose(out["u_mean"], ctx.sim[:, [0, 1, 3]].mean(1))


def test_empty_history_and_no_embeddings():
    for items, emb in (([], []), ([3, 4], [-1, -1])):
        out, _ = compute(row(items, emb))
        assert out["u_n"][0] == 0 and np.isnan(out["u_top5"]).all() and np.isnan(out["u_argmax_pos"]).all()
