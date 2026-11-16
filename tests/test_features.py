import numpy as np

from avito_rank.core.registry import FEATURES
from avito_rank.features import blocks  # noqa: F401
from avito_rank.features.base import FeedContext


def make_row(m=6, h=10, seed=0, empty_history=False):
    rng = np.random.default_rng(seed)
    h = 0 if empty_history else h
    return {
        "item_id__embedding_idx": [0, 1, 2, -1, 4, 5][:m],
        "category_id": rng.integers(1, 4, m).tolist(),
        "user_embedding": rng.integers(-100, 100, 128).tolist(),
        "history__item_id__embedding_idx": ([6, 7, -1] + list(range(8, 8 + h)))[:h],
        "history__item_id": ([6, 7, -1] + list(range(8, 8 + h)))[:h],
        "history__event_type": rng.integers(1, 11, h).tolist(),
        "history__event_source": rng.integers(0, 6, h).tolist(),
        "history__category_id": rng.integers(1, 4, h).tolist(),
    }


TABLE = np.random.default_rng(42).integers(-127, 127, (32, 128)).astype(np.int8)


def test_all_blocks_return_candidate_length_columns():
    for empty in (False, True):
        ctx = FeedContext(make_row(empty_history=empty), TABLE)
        names = set()
        for name in ["user_item", "candidate_set", "history_similarity", "history_category"]:
            out = FEATURES.get(name)().compute(ctx)
            assert all(len(v) == ctx.m for v in out.values()), name
            assert not names & out.keys(), f"duplicate columns in {name}"
            names |= out.keys()
        assert len(names) == 65


def test_missing_embedding_is_flagged_and_not_last_row():
    ctx = FeedContext(make_row(), TABLE)
    out = FEATURES.get("user_item")().compute(ctx)
    assert out["emb_missing"].tolist() == [0, 0, 0, 1, 0, 0]
    assert out["dot"][3] == 0.0


def test_history_without_embedding_never_wins_max():
    ctx = FeedContext(make_row(), TABLE)
    sim = ctx.sim
    assert (sim[:, 2] == -2.0).all()  # history event 2 has index -1
    out = FEATURES.get("history_similarity")().compute(ctx)
    assert (out["h_argmax_pos"] != 2).all()


def test_history_cap_truncates_every_history_view():
    ctx = FeedContext(make_row(h=10), TABLE, history_cap=3)
    assert ctx.h == 3
    assert ctx.hist_present.shape == (3,)
    assert ctx.event_type.shape == (3,)
    assert ctx.event_source.shape == (3,)
    assert ctx.hist_categories.shape == (3,)
    assert ctx.history_item_ids.shape == (3,)
    assert ctx.sim.shape == (ctx.m, 3)

    sim = FEATURES.get("history_similarity")().compute(ctx)
    assert (sim["hist_len"] == 3).all()
    assert sum(int(sim[f"h_cnt_t{t}"][0]) for t in range(1, 11)) == 3

    unique = FEATURES.get("history_unique")().compute(ctx)
    assert 0 <= unique["u_n"][0] <= 3


def test_history_cap_above_length_is_noop():
    ctx = FeedContext(make_row(h=10), TABLE, history_cap=100)
    assert ctx.h == 10
    assert ctx.sim.shape == (ctx.m, 10)
