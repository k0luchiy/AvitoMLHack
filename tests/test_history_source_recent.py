import numpy as np

from avito_rank.core.registry import FEATURES
from avito_rank.features import blocks  # noqa: F401
from avito_rank.features.base import FeedContext

TABLE = np.random.default_rng(1).integers(-127, 127, (64, 128)).astype(np.int8)


def row(sources, emb=None, m=5):
    h = len(sources)
    return {
        "item_id__embedding_idx": list(range(m)), "category_id": [1] * m,
        "user_embedding": [1] * 128,
        "history__item_id__embedding_idx": emb if emb is not None else list(range(10, 10 + h)),
        "history__event_type": [1] * h, "history__event_source": sources, "history__category_id": [1] * h,
    }


def compute(r):
    return FEATURES.get("history_source_recent")().compute(FeedContext(r, TABLE))


def test_windows_are_taken_within_the_source_in_history_order():
    sources = [0, 1, 2, 1, 1, 0, 1, 1, 1]  # source-1 events at overall indices 1, 3, 4, 6, 7, 8
    ctx = FeedContext(row(sources), TABLE)
    out = compute(row(sources))
    first4 = [1, 3, 4, 6]
    assert np.allclose(out["s1_max4"], ctx.sim[:, first4].max(1))
    assert np.allclose(out["s1_mean4"], ctx.sim[:, first4].mean(1))
    assert np.allclose(out["s1_max16"], ctx.sim[:, [1, 3, 4, 6, 7, 8]].max(1))
    assert out["s1_last_pos"][0] == 1 and out["s1_cnt16"][0] == 6 and out["s1_cnt64"][0] == 6
    assert all(len(v) == 5 for v in out.values()) and len(out) == 8


def test_events_without_embedding_are_counted_but_not_used_for_similarity():
    sources = [1, 1, 0]
    out = compute(row(sources, emb=[-1, 11, 12]))
    ctx = FeedContext(row(sources, emb=[-1, 11, 12]), TABLE)
    assert np.allclose(out["s1_max4"], ctx.sim[:, [1]].max(1))
    assert out["s1_cnt16"][0] == 2 and out["s1_last_pos"][0] == 0


def test_absent_source_and_empty_history():
    for sources in ([0, 2, 3], []):
        out = compute(row(sources))
        assert np.isnan(out["s1_max4"]).all() and np.isnan(out["s1_cent16"]).all()
        assert out["s1_cnt64"][0] == 0 and out["s1_last_pos"][0] == 300
