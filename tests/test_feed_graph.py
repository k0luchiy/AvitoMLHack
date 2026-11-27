import torch

from avito_rank.core.config import Config
from avito_rank.nn.feed_graph import FeedGraphRanker
from avito_rank.training.nn import build_model, nn_config


def make_batch(b=2, c=5, h=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    c_pad = torch.zeros(b, c, dtype=torch.bool)
    c_pad[1, 3:] = True
    h_pad = torch.zeros(b, h, dtype=torch.bool)
    h_pad[1, 4:] = True
    return {
        "c_emb": torch.randn(b, c, 128, generator=g),
        "h_emb": torch.randn(b, h, 128, generator=g),
        "user": torch.randn(b, 128, generator=g),
        "category": torch.randint(0, 54, (b, c), generator=g),
        "h_category": torch.randint(0, 54, (b, h), generator=g),
        "h_type": torch.randint(1, 11, (b, h), generator=g),
        "h_source": torch.randint(0, 6, (b, h), generator=g),
        "c_missing": torch.zeros(b, c),
        "h_missing": torch.zeros(b, h),
        "c_pad": c_pad,
        "h_pad": h_pad,
        "floats": torch.randn(b, c, 5, generator=g),
    }


def test_feed_graph_forward_is_finite_and_permutation_equivariant():
    batch = make_batch()
    model = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0)
    model.eval()
    scores = model(batch)
    assert scores.shape == (2, 5)
    assert torch.isfinite(scores).all()

    perm = torch.tensor([3, 0, 4, 1, 2])
    moved = {k: v.clone() for k, v in batch.items()}
    for key in ("c_emb", "category", "c_missing", "c_pad", "floats"):
        moved[key] = batch[key][:, perm]
    scores_moved = model(moved)
    torch.testing.assert_close(scores_moved[0], scores[0][perm], rtol=1e-5, atol=1e-5)


def test_feed_graph_pointwise_and_no_candidate_attention():
    batch = make_batch()
    for kwargs in ({"pointwise": True}, {"candidate_attention": False}):
        model = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0, **kwargs)
        model.eval()
        scores = model(batch)
        assert scores.shape == (2, 5) and torch.isfinite(scores).all()


def test_feed_graph_tabular_branch():
    batch = make_batch()
    batch["tabular"] = torch.randn(2, 5, 3)
    model = FeedGraphRanker(width=16, layers=1, heads=2, dropout=0.0, tabular_features=3)
    model.eval()
    assert torch.isfinite(model(batch)).all()


def test_feed_graph_log1p_tabular_is_finite_and_starts_as_noop():
    batch = make_batch()
    batch["tabular"] = torch.randn(2, 5, 3) * 1e6
    batch["tabular"][0, 0, 0] = float("nan")
    model = FeedGraphRanker(width=16, layers=1, heads=2, dropout=0.0,
                            tabular_features=3, tabular_norm="log1p")
    model.eval()
    with torch.no_grad():
        scores = model(batch)
        zeroed = {k: v.clone() for k, v in batch.items()}
        zeroed["tabular"] = torch.zeros_like(batch["tabular"])
        noop_scores = model(zeroed)
    assert torch.isfinite(scores).all()
    # The output layer is zero-initialised: heavy tails and NaNs cannot move the score at init.
    torch.testing.assert_close(scores, noop_scores, rtol=1e-6, atol=1e-6)


def test_feed_graph_rejects_bad_tabular_norm():
    try:
        FeedGraphRanker(width=16, layers=1, heads=2, tabular_features=3, tabular_norm="ple")
    except ValueError as error:
        assert "tabular_norm" in str(error)
    else:
        raise AssertionError("expected a ValueError")


def test_feed_graph_rejects_bad_head_width():
    try:
        FeedGraphRanker(width=10, heads=4)
    except ValueError as error:
        assert "divisible" in str(error)
    else:
        raise AssertionError("expected a ValueError")


def test_feed_graph_config_and_build():
    params = nn_config(Config(nn=dict(arch="feed_graph", width=16, layers=1, heads=2)))
    assert params["arch"] == "feed_graph"
    assert params["attention_budget"] == 1_000_000
    model = build_model({"arch": "feed_graph", "width": 16, "layers": 1, "heads": 2,
                         "dropout": 0.0, "pointwise": False, "candidate_attention": True,
                         "tabular_features": 0, "tabular_norm": "log1p"})
    assert isinstance(model, FeedGraphRanker)
    assert model.tabular_norm == "log1p"
