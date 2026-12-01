import json

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.core.config import Config  # noqa: E402
from avito_rank.loaders.embeddings import load_embeddings  # noqa: E402
from avito_rank.nn.components import N_NUMERIC_FEATURES, compute_feed_numeric_features  # noqa: E402
from avito_rank.nn.feed_graph import CANDIDATE, FeedGraphRanker  # noqa: E402
from avito_rank.training import train  # noqa: E402
from avito_rank.training.nn import build_model, nn_config, optimizer_for, predict_nn  # noqa: E402


def make_batch(b=2, c=5, h=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    c_pad = torch.zeros(b, c, dtype=torch.bool)
    h_pad = torch.zeros(b, h, dtype=torch.bool)
    if b > 1:
        c_pad[1, min(3, c):] = True
        h_pad[1, min(4, h):] = True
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


def _permute_candidates(batch: dict, perm: torch.Tensor) -> dict:
    moved = {k: v.clone() for k, v in batch.items()}
    for key in ("c_emb", "category", "c_missing", "c_pad", "floats", "tabular"):
        if key in moved:
            moved[key] = batch[key][:, perm]
    return moved


def test_feed_graph_forward_is_finite_and_permutation_equivariant():
    batch = make_batch()
    model = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0)
    model.eval()
    scores = model(batch)
    assert scores.shape == (2, 5)
    assert torch.isfinite(scores).all()

    perm = torch.tensor([3, 0, 4, 1, 2])
    scores_moved = model(_permute_candidates(batch, perm))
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
    with pytest.raises(ValueError, match="tabular_norm"):
        FeedGraphRanker(width=16, layers=1, heads=2, tabular_features=3, tabular_norm="ple")


def test_feed_graph_structural_dropout_and_window_keep_scores_finite():
    batch = make_batch()
    model = FeedGraphRanker(
        width=16, layers=2, heads=2, dropout=0.0,
        history_node_dropout=0.5, graph_edge_dropout=0.5, graph_cat_dropout=0.5,
        history_window=3, history_self_attention=False, cat_to_history=False,
    )
    model.train()
    for _ in range(5):
        assert torch.isfinite(model(batch)).all()
    model.eval()
    first, second = model(batch), model(batch)
    torch.testing.assert_close(first, second)

    # p=1.0 drops every history node / edge / hub, but the fallback keeps the graph usable.
    extreme = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0,
                              history_node_dropout=1.0, graph_edge_dropout=1.0, graph_cat_dropout=1.0)
    extreme.train()
    assert torch.isfinite(extreme(batch)).all()


def test_feed_graph_history_window_masks_only_older_events():
    batch = make_batch()
    full = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0)
    wide = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0, history_window=10_000)
    wide.load_state_dict(full.state_dict())
    narrow = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0, history_window=1)
    narrow.load_state_dict(full.state_dict())
    full.eval(), wide.eval(), narrow.eval()
    torch.testing.assert_close(full(batch), wide(batch), rtol=1e-6, atol=1e-6)
    assert not torch.allclose(full(batch), narrow(batch))


def test_feed_graph_structure_config_validation():
    for bad in ({"history_node_dropout": 1.5}, {"graph_edge_dropout": -0.1},
                {"graph_cat_dropout": 1.01}, {"history_window": 0}):
        with pytest.raises(ValueError):
            nn_config(Config({"nn": {"arch": "feed_graph", **bad}}))
    params = nn_config(Config({"nn": {"arch": "feed_graph", "history_window": 64,
                                      "history_self_attention": False, "cat_to_history": False}}))
    assert params["history_window"] == 64
    assert params["history_self_attention"] is False and params["cat_to_history"] is False
    with pytest.raises(ValueError, match="solo_transformer"):
        nn_config(Config({"nn": {"arch": "solo_transformer", "history_window": 64}}))


def test_feed_graph_rejects_bad_head_width():
    with pytest.raises(ValueError, match="divisible"):
        FeedGraphRanker(width=10, heads=4)


def test_feed_graph_config_and_build():
    params = nn_config(Config(nn=dict(arch="feed_graph", width=16, layers=1, heads=2)))
    assert params["arch"] == "feed_graph"
    assert params["attention_budget"] == 1_000_000
    assert params["typed_edge_bias"] is False
    assert params["modern_block"] is False
    assert params["fix_init"] is False
    assert params["use_numeric_ple"] is False
    assert params["collab_row_dropout"] == 0.0
    model = build_model({"arch": "feed_graph", "width": 16, "layers": 1, "heads": 2,
                         "dropout": 0.0, "pointwise": False, "candidate_attention": True,
                         "tabular_features": 0, "tabular_norm": "log1p"})
    assert isinstance(model, FeedGraphRanker)
    assert model.tabular_norm == "log1p"


def test_feed_graph_backbone_lr_mult_configures_two_groups():
    cfg = Config({"nn": dict(arch="feed_graph", width=16, layers=1, heads=2,
                             use_tabular=True, backbone_lr_mult=0.2)})
    params = nn_config(cfg)
    assert params["backbone_lr_mult"] == 0.2
    model = build_model({k: v for k, v in params.items() if k != "arch"})
    opt = optimizer_for(model, params, True)
    assert len(opt.param_groups) == 2
    assert round(opt.param_groups[1]["lr"], 6) == round(params["lr"] * 0.2, 6)


def test_feed_graph_legacy_v1_checkpoint_compatibility():
    legacy_params = {"arch": "feed_graph", "width": 16, "layers": 2, "heads": 2, "dropout": 0.0,
                     "pointwise": False, "candidate_attention": True, "tabular_features": 3,
                     "tabular_norm": "none"}
    model = build_model(legacy_params)
    state = model.state_dict()
    assert "item.bias" in state and "user.bias" in state
    assert state["layers.0.bias_cos"].shape == (2,)
    assert "layers.0.bias_recency" not in state
    reloaded = build_model(legacy_params)
    reloaded.load_state_dict(state, strict=True)


def test_feed_graph_unknown_categories_do_not_activate_category_zero():
    batch = make_batch(b=2, c=3, h=2)
    batch["category"] = torch.tensor([[-1, 0, 100], [-2, 55, 99]])
    batch["h_category"] = torch.tensor([[-5, 0], [-1, 54]])
    c_hot = FeedGraphRanker._one_hot(batch["category"], ~batch["c_pad"])
    h_hot = FeedGraphRanker._one_hot(batch["h_category"], ~batch["h_pad"])
    # Unknown category -1 (index 0 in batch[0]) must NOT match category 0 (index 1) or cat_token[0].
    assert c_hot[0, 0].sum().item() == 0.0
    assert h_hot[0, 0].sum().item() == 0.0
    assert (c_hot[0, 0] * h_hot[0, 1]).sum().item() == 0.0
    assert (c_hot[0, 1] * h_hot[0, 1]).sum().item() == 1.0
    # Feed 1 only has invalid categories (-2, 55, 99, -1, 54) -> cat_present must be all False!
    assert ((h_hot.sum(1) + c_hot.sum(1)) > 0)[1].any().item() is False

    model = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0,
                            typed_edge_bias=True, modern_block=True, use_numeric_ple=True)
    out = model(batch)
    assert out.shape == (2, 3) and torch.isfinite(out).all()


def test_feed_graph_pointwise_modes_negative_logits_and_max_length():
    # Force strongly negative attention scores so legacy silu/sum(silu) would blow up.
    for mode in ("hstu", True, "softplus"):
        model = FeedGraphRanker(width=16, layers=2, heads=2, dropout=0.0, pointwise=mode,
                                typed_edge_bias=True, modern_block=True).train()
        with torch.no_grad():
            for layer in model.layers:
                layer.qkv.bias.zero_()
                layer.qkv.weight.zero_()
                layer.bias_cos.fill_(-5.0)
                layer.bias_cat.fill_(-5.0)
        batch = make_batch(b=2, c=4, h=3)
        batch["category"].fill_(1)
        batch["h_category"].fill_(1)
        out = model(batch)
        assert out.shape == (2, 4) and torch.isfinite(out).all()
        out.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Stress check at N=300, H=256 (max feed size) without NaN or explosion.
    big = make_batch(b=1, c=300, h=256, seed=7)
    for mode in ("hstu", "softplus"):
        model = FeedGraphRanker(width=16, layers=1, heads=2, dropout=0.0, pointwise=mode).eval()
        with torch.no_grad():
            out = model(big)
        assert out.shape == (1, 300) and torch.isfinite(out).all()


def test_feed_graph_v2_plus_flags_ple_invariants_and_no_candidate_leakage():
    torch.manual_seed(0)
    batch = make_batch(b=2, c=5, h=5)
    batch["tabular"] = torch.randn(2, 5, 3) * 1e4
    batch["tabular"][0, 0, 1] = float("nan")
    batch["tabular"][1, 1, 2] = float("inf")
    model = FeedGraphRanker(
        width=16, layers=2, heads=2, dropout=0.0, tabular_features=3, tabular_norm="log1p",
        typed_edge_bias=True, modern_block=True, fix_init=True, collab_row_dropout=0.5,
        use_numeric_ple=True,
    )
    assert model.item.bias is None and model.user.bias is None
    assert model.numeric is not None
    assert model.numeric.edges.shape == (N_NUMERIC_FEATURES, 17)
    assert abs(model.item.weight.std().item() - 0.25) < 0.05
    assert abs(model.category.weight.std().item() - 0.05) < 0.01

    model.train()
    out = model(batch)
    assert out.shape == (2, 5) and torch.isfinite(out).all()
    out.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Eval mode: permutation equivariance over C, invariance to padding, zero C -> U/H leakage.
    model.eval()
    with torch.no_grad():
        scores = model(batch)
        perm = torch.tensor([3, 0, 4, 1, 2])
        scores_perm = model(_permute_candidates(batch, perm))
        torch.testing.assert_close(scores_perm[0], scores[0][perm], rtol=1e-5, atol=1e-5)

        extra_pad = {k: v.clone() for k, v in batch.items()}
        extra_pad["c_pad"] = torch.cat([batch["c_pad"], torch.ones(2, 2, dtype=torch.bool)], dim=1)
        for key in ("c_emb", "category", "c_missing", "floats", "tabular"):
            extra_pad[key] = torch.cat([batch[key], torch.zeros(2, 2, *batch[key].shape[2:], dtype=batch[key].dtype)], dim=1)
        scores_padded = model(extra_pad)
        torch.testing.assert_close(scores_padded[:, :5], scores, rtol=1e-5, atol=1e-5)

        # Verify U and H hidden states in the last GraphLayer do not depend on candidates C.
        captured = []
        handle = model.layers[-1].register_forward_hook(lambda _m, _in, out_t: captured.append(out_t.clone()))
        try:
            model(batch)
            changed_c = {k: v.clone() for k, v in batch.items()}
            changed_c["c_emb"].normal_()
            changed_c["floats"].fill_(99.0)
            model(changed_c)
        finally:
            handle.remove()
        h_len = batch["h_pad"].shape[1]
        torch.testing.assert_close(captured[0][:, :1 + h_len], captured[1][:, :1 + h_len], rtol=1e-5, atol=1e-5)


def test_feed_numeric_features_edge_cases_and_history_zero():
    batch = make_batch(b=2, c=4, h=3)
    batch["h_pad"][1].fill_(True)  # feed 1 has empty history (history=0)
    batch["category"][0] = torch.tensor([1, 1, -1, 2])
    batch["h_source"][0] = torch.tensor([1, 0, 1])
    numeric, skip = compute_feed_numeric_features(batch)
    assert numeric.shape == (2, 4, N_NUMERIC_FEATURES)
    assert skip.shape == (2, 4, 10)
    assert torch.isfinite(numeric).all() and torch.isfinite(skip).all()
    # Feed 1 has c_pad=[F, F, F, T] and empty history: valid_user=1 on 0..2, valid_hist=0, has_s1=0
    assert numeric[1, :, -4].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert (numeric[1, :, -3] == 0.0).all()  # valid_hist
    assert (numeric[1, :, -2] == 0.0).all()  # has_s1
    # Unknown category (-1) gets cat_share_feed == 0 and gapcat == 0
    assert numeric[0, 2, 14].item() == 0.0


def test_feed_graph_h074_pretrain_init_weights_ema_and_no_decay(tmp_path, monkeypatch):
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 12, 11)
    write_split(tmp_path / "competition", "val", 8, 12)

    # Check optimizer_for sets weight_decay=0 on 1D params, embeddings, and typed edge biases.
    probe = FeedGraphRanker(width=16, layers=1, heads=2, typed_edge_bias=True, fix_init=True)
    opt = optimizer_for(probe, {"lr": 1e-3, "weight_decay": 0.05, "betas": (0.9, 0.98)}, no_decay_mode=True)
    assert opt.param_groups[1]["weight_decay"] == 0
    no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert id(probe.category.weight) in no_decay_ids
    assert id(probe.layers[0].bias_cos) in no_decay_ids

    # Build v1 cache for finetune with TabularEncoder.
    for split in ("train", "val"):
        cache_dir = tmp_path / "work" / "features" / "v1" / split
        cache_dir.mkdir(parents=True)
        for i, path in enumerate(sorted((tmp_path / "competition" / split / "impressions").glob("*.parquet"))):
            (pl.read_parquet(path).select("feed_id", "item_id").explode("item_id")
             .with_columns((pl.col("item_id").cast(pl.Float32) / 1000).alias("h_max"))
             .write_parquet(cache_dir / f"{i:04d}.parquet"))

    pre_cfg = Config({
        "_path": str(tmp_path / "pre.py"), "update_readme": False,
        "experiment": {"id": "E-test-fg-pre", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1"},
        "nn": {"arch": "feed_graph", "width": 16, "layers": 1, "heads": 2,
               "max_steps": 2, "eval_every": 2, "warmup": 1, "batch_feeds": 4,
               "workers": 0, "device": "cpu", "dropout": 0.0, "eval_batch_feeds": 4,
               "typed_edge_bias": True, "modern_block": True, "fix_init": True,
               "use_numeric_ple": True, "use_tabular": False},
        "hooks": [],
    })
    train(pre_cfg)
    pre_dir = tmp_path / "work" / "runs" / "E-test-fg-pre" / "model"
    assert (pre_dir / "model.pt").exists()

    fine_cfg = Config({
        "_path": str(tmp_path / "fine.py"), "update_readme": False,
        "experiment": {"id": "E-test-fg-fine", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1"},
        "nn": {"arch": "feed_graph", "width": 16, "layers": 1, "heads": 2,
               "max_steps": 2, "eval_every": 2, "warmup": 1, "batch_feeds": 4,
               "workers": 0, "device": "cpu", "dropout": 0.0, "eval_batch_feeds": 4,
               "typed_edge_bias": True, "modern_block": True, "fix_init": True,
               "use_numeric_ple": True, "use_tabular": True, "tabular_norm": "log1p",
               "tabular_columns": ["h_max"], "collab_row_dropout": 0.2,
               "init_weights": str(pre_dir / "model.pt")},
        "hooks": [],
    })
    train(fine_cfg)
    fine_run = tmp_path / "work" / "runs" / "E-test-fg-fine"
    meta = json.loads((fine_run / "model" / "model.json").read_text())
    assert meta["params"]["tabular_features"] == 1
    assert meta["params"]["use_numeric_ple"] is True
    expected = pl.read_parquet(fine_run / "val_pred.parquet")
    actual = predict_nn(fine_run / "model", "val", device="cpu")
    joined = expected.join(actual.rename({"score": "again"}), on=["feed_id", "item_id"], validate="1:1")
    np.testing.assert_allclose(joined["score"].to_numpy(), joined["again"].to_numpy(), atol=1e-5)
    load_embeddings.cache_clear()
