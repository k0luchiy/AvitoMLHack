"""Synthetic coverage of the mono-transformer and its short-term memory."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from avito_rank.nn.mono_transformer import MonoTransformerRanker
from avito_rank.nn.neuromorphic import NeuromorphicSTM, SpikeFn


def batch(batch_size=2, candidates=4, history=5):
    generator = torch.Generator().manual_seed(27)
    return {
        "user": torch.randn(batch_size, 128, generator=generator),
        "floats": torch.randn(batch_size, candidates, 5, generator=generator),
        "category": torch.randint(2, 10, (batch_size, candidates), generator=generator),
        "c_emb": torch.randn(batch_size, candidates, 128, generator=generator),
        "c_missing": torch.zeros(batch_size, candidates),
        "c_pad": torch.zeros(batch_size, candidates, dtype=torch.bool),
        "h_emb": torch.randn(batch_size, history, 128, generator=generator),
        "h_category": torch.randint(2, 10, (batch_size, history), generator=generator),
        "h_type": torch.randint(1, 10, (batch_size, history), generator=generator),
        "h_source": torch.randint(0, 10, (batch_size, history), generator=generator),
        "h_missing": torch.zeros(batch_size, history),
        "h_pad": torch.zeros(batch_size, history, dtype=torch.bool),
    }


def padded_batch(original, extra_candidates=3, extra_history=4):
    result = {}
    for key, value in original.items():
        extra = extra_candidates if key.startswith("c_") or key in ("floats", "category") else (
            extra_history if key.startswith("h_") else 0
        )
        if not extra:
            result[key] = value.clone()
            continue
        shape = list(value.shape)
        shape[1] = extra
        pad = torch.zeros(shape, dtype=value.dtype)
        if key in ("c_pad", "h_pad"):
            pad.fill_(True)
        result[key] = torch.cat([value, pad], dim=1)
    return result


@pytest.mark.parametrize("use_neuromorphic", [False, True])
@pytest.mark.parametrize("history", [0, 4])
def test_empty_history_and_missing_embeddings_are_finite(use_neuromorphic, history):
    torch.manual_seed(1)
    model = MonoTransformerRanker(width=16, layers=1, heads=2, dropout=0,
                                  use_neuromorphic=use_neuromorphic)
    inputs = batch(history=history)
    inputs["h_missing"].fill_(1)
    inputs["h_emb"].zero_()
    inputs["c_missing"].fill_(1)
    inputs["c_emb"].zero_()
    scores = model(inputs)
    assert torch.isfinite(scores).all()
    scores.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("use_neuromorphic", [False, True])
def test_padding_and_candidate_permutation(use_neuromorphic):
    torch.manual_seed(8)
    model = MonoTransformerRanker(width=16, layers=1, heads=2, dropout=0, top_k_events=3,
                                  use_neuromorphic=use_neuromorphic).eval()
    inputs = batch()
    indices = torch.tensor([2, 0, 3, 1])
    permuted = {key: value[:, indices] if key.startswith("c_") or key in ("floats", "category")
                else value for key, value in inputs.items()}
    with torch.no_grad():
        scores = model(inputs)
        with_padding = padded_batch(inputs)
        # Interleave masked slots without changing the order of valid history.
        slots = torch.tensor([0, 5, 1, 2, 6, 3, 4, 7, 8])
        with_padding = {key: val[:, slots] if key.startswith("h_") else val for key, val in with_padding.items()}
        padded = model(with_padding)
        reordered = model(permuted)
    torch.testing.assert_close(scores, padded[:, :scores.shape[1]], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(scores[:, indices], reordered, atol=1e-5, rtol=1e-5)


def test_optional_branches_preserve_initial_shared_weights():
    torch.manual_seed(102)
    raw = MonoTransformerRanker(width=16, layers=1, heads=2, use_neuromorphic=False)
    after_raw = torch.rand(1)
    torch.manual_seed(102)
    hybrid = MonoTransformerRanker(width=16, layers=1, heads=2, tabular_features=2)
    for name, value in raw.state_dict().items():
        torch.testing.assert_close(hybrid.state_dict()[name], value, atol=0, rtol=0)
    torch.testing.assert_close(torch.rand(1), after_raw, atol=0, rtol=0)


def test_stm_padding_and_chronological_order():
    torch.manual_seed(3)
    stm = NeuromorphicSTM(width=8, slots=2, soft_reset=False).eval()
    # Equal drive and constant decay make recency observable in the final membrane.
    with torch.no_grad():
        stm.input_projection.weight.copy_(torch.eye(8))
        stm.input_projection.bias.zero_()
        stm.log_tau_base.fill_(torch.logit(torch.tensor(0.6)))
        stm.slot_projection.weight.zero_()
        stm.slot_projection.bias.zero_()
        stm.slot_projection.weight[:8, :8].copy_(torch.eye(8))
    event = torch.ones(1, 1, 8)
    zero = torch.zeros_like(event)
    mask = torch.zeros(1, 2, dtype=torch.bool)
    recent, _ = stm(torch.cat([event, zero], 1), mask)
    older, _ = stm(torch.cat([zero, event], 1), mask)
    assert recent[0, 0].norm() > older[0, 0].norm()
    padded, _ = stm(torch.cat([event, zero, zero], 1), torch.tensor([[False, False, True]]))
    torch.testing.assert_close(recent, padded)


def test_surrogate_spike_and_stm_gradients():
    x = torch.tensor([-2.0, 0.0, 2.0], requires_grad=True)
    SpikeFn.apply(x).sum().backward()
    assert (x.grad > 0).all()
    torch.manual_seed(2)
    stm = NeuromorphicSTM(width=8, slots=2, top_k_events=2)
    with torch.no_grad():
        stm.log_threshold.fill_(-5)
        stm.input_projection.bias.fill_(2)
    events = torch.randn(2, 4, 8, requires_grad=True)
    tokens, _ = stm(events, torch.zeros(2, 4, dtype=torch.bool))
    tokens.square().sum().backward()
    for name, parameter in stm.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_stm_event_selection_with_tied_salience_is_invariant_to_padding():
    stm = NeuromorphicSTM(width=4, slots=2, top_k_events=2)
    with torch.no_grad():
        stm.input_projection.weight.zero_()
        stm.input_projection.bias.zero_()
    events = torch.arange(20, dtype=torch.float32).reshape(1, 5, 4)
    original, _ = stm(events, torch.zeros(1, 5, dtype=torch.bool))
    padded = torch.cat([events, torch.full((1, 1, 4), torch.nan)], 1)
    padded, _ = stm(padded, torch.tensor([[False] * 5 + [True]]))
    torch.testing.assert_close(original, padded)


def test_mlflow_accepts_nn_configuration():
    from avito_rank.tracking.mlflow_logger import params_for

    params = params_for({"experiment": {"seed": 4}, "data": {"feature_version": "v1"},
                         "nn": {"arch": "mono_neuromorphic", "width": 16, "lr": 0.001}})
    assert params["seed"] == 4
    assert params["feature_set"] == "v1"
    assert "model" in params


def test_positive_only_listmle_ignores_negative_order():
    from avito_rank import losses  # noqa: F401
    from avito_rank.core.registry import LOSSES

    loss = LOSSES.build({"type": "listmle_pos"})
    scores = torch.tensor([[2.0, -1.0, 0.5, 4.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    padding = torch.tensor([[False, False, False, True]])
    expected = torch.logsumexp(scores[0, :3], dim=0) - scores[0, 0]
    torch.testing.assert_close(loss(scores, target, padding), expected)
    loss(scores, target, padding).backward()
    assert scores.grad[0, 3] == 0


def test_train_type1_cap_preserves_other_events_and_order(tmp_path, monkeypatch):
    import polars as pl

    from avito_rank.loaders.embeddings import load_embeddings
    from avito_rank.nn.data import read_feeds
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path))
    load_embeddings.cache_clear()
    write_split(tmp_path, "train", feeds=8, seed=5)
    paths = sorted((tmp_path / "train" / "impressions").glob("*.parquet"))
    # Set known event types while retaining all event arrays and their original order.
    for path in paths:
        frame = pl.read_parquet(path)
        types = [[1 if index % 3 != 1 else 2 for index in range(len(events))]
                 for events in frame["history__event_type"].to_list()]
        frame.with_columns(pl.Series("history__event_type", types, dtype=pl.List(pl.Int8))).write_parquet(path)
    original = read_feeds(paths, "train")
    capped = read_feeds(paths, "train", train_cap_t1=2)
    for feed in range(len(original)):
        src = slice(original.h_off[feed], original.h_off[feed + 1])
        dst = slice(capped.h_off[feed], capped.h_off[feed + 1])
        types = original.h_type[src]
        keep = (types != 1) | (np.cumsum(types == 1) <= 2)
        for field in ("h_type", "h_source", "h_category"):
            np.testing.assert_array_equal(getattr(capped, field)[dst], getattr(original, field)[src][keep])
        np.testing.assert_array_equal(capped.table[capped.h_emb[dst]], original.table[original.h_emb[src][keep]])
    write_split(tmp_path, "val", feeds=4, seed=6)
    val_paths = sorted((tmp_path / "val" / "impressions").glob("*.parquet"))
    val_original = read_feeds(val_paths, "val")
    val_with_cap = read_feeds(val_paths, "val", train_cap_t1=0)
    np.testing.assert_array_equal(val_original.h_type, val_with_cap.h_type)
    np.testing.assert_array_equal(val_original.h_off, val_with_cap.h_off)
    load_embeddings.cache_clear()


@pytest.mark.parametrize("hybrid,astrocyte", [(False, False), (True, False), (False, True)])
def test_mono_train_save_load_and_predict(tmp_path, monkeypatch, hybrid, astrocyte):
    import polars as pl

    from avito_rank.core.config import Config
    from avito_rank.loaders.embeddings import load_embeddings
    from avito_rank.training import train
    from avito_rank.training.nn import predict_nn
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 12, 1)
    write_split(tmp_path / "competition", "val", 8, 2)
    if hybrid:
        for split in ("train", "val"):
            cache_dir = tmp_path / "work" / "features" / "v1" / split
            cache_dir.mkdir(parents=True)
            for path in sorted((tmp_path / "competition" / split / "impressions").glob("*.parquet")):
                (pl.read_parquet(path).select("feed_id", "item_id").explode("item_id")
                 .with_columns((pl.col("item_id").cast(pl.Float32) / 1000).alias("h_max"))
                 .reverse().write_parquet(cache_dir / path.name))
    cfg = Config({
        "_path": str(tmp_path / "config.py"), "update_readme": False,
        "experiment": {"id": "E-test-mono", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1"},
        "nn": {"arch": "mono_neuromorphic", "width": 16, "layers": 1, "heads": 2,
               "max_steps": 1, "eval_every": 1, "warmup": 1, "batch_feeds": 4,
               "workers": int(hybrid), "device": "cpu", "dropout": 0, "eval_batch_feeds": 4,
               "use_tabular": hybrid, "tabular_columns": ["h_max"] if hybrid else None,
               "use_astrocyte": astrocyte},
        "hooks": [],
    })
    train(cfg)
    run = tmp_path / "work" / "runs" / "E-test-mono"
    import json

    metadata = json.loads((run / "model" / "model.json").read_text())
    assert metadata["params"]["numeric_bins"]
    assert metadata["params"]["use_astrocyte"] == astrocyte
    expected = pl.read_parquet(run / "val_pred.parquet")
    actual = predict_nn(run / "model", "val", device="cpu")
    joined = expected.join(actual.rename({"score": "again"}), on=["feed_id", "item_id"], validate="1:1")
    assert joined.height == expected.height == actual.height
    np.testing.assert_array_equal(joined["score"].to_numpy(), joined["again"].to_numpy())
    load_embeddings.cache_clear()


def test_hybrid_cache_join_preserves_keys_and_detects_missing_rows(tmp_path, monkeypatch):
    import polars as pl

    from avito_rank.loaders.embeddings import load_embeddings
    from avito_rank.nn import data as nn_data
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path))
    load_embeddings.cache_clear()
    write_split(tmp_path, "val", feeds=4, seed=7)
    paths = sorted((tmp_path / "val" / "impressions").glob("*.parquet"))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(nn_data, "feature_dir", lambda version, split: cache_dir)
    monkeypatch.setattr(nn_data, "covis_train_from", lambda version: "2026-09-17")
    expected = []
    for path in paths:
        raw = pl.read_parquet(path).select("feed_id", "item_id").explode("item_id")
        raw = raw.with_columns((pl.col("item_id").cast(pl.Float32) / 100).alias("cf_sum"))
        expected.extend(raw["cf_sum"].to_list())
        raw.reverse().write_parquet(cache_dir / path.name)
    block = nn_data.read_feeds(paths, "val", data_cfg={"feature_version": "v1", "extra_feature_versions": ["cf1"]},
                               tabular_columns=["cf_sum"])
    np.testing.assert_allclose(block.tabular[:, 0], expected)
    one_cache = cache_dir / paths[0].name
    pl.read_parquet(one_cache).slice(1).write_parquet(one_cache)
    with pytest.raises(ValueError, match="missing"):
        nn_data.read_feeds(paths, "val", data_cfg={"feature_version": "v1", "extra_feature_versions": ["cf1"]},
                               tabular_columns=["cf_sum"])
    load_embeddings.cache_clear()


def test_hybrid_rejects_leaking_columns_and_time_windows(monkeypatch):
    from avito_rank.nn import data as nn_data

    monkeypatch.setattr(nn_data, "covis_train_from", lambda version: "2026-09-17")
    with pytest.raises(ValueError, match="unsupported"):
        nn_data.validate_tabular_config({}, ["it_ctr_debiased"])
    with pytest.raises(ValueError, match="train_from"):
        nn_data.validate_tabular_config({"item_stats": True, "item_stats_until": "2026-09-15",
                                        "train_from": "2026-09-14"}, ["it_n"])
    with pytest.raises(ValueError, match="train_from"):
        nn_data.validate_tabular_config({"extra_feature_versions": ["cf1"], "train_from": "2026-09-16"},
                                        ["cf_sum"])


def test_astrocyte_neutral_padding_and_gradients():
    torch.manual_seed(31)
    plain = NeuromorphicSTM(width=8, slots=2)
    torch.manual_seed(31)
    astro = NeuromorphicSTM(width=8, slots=2, use_astrocyte=True)
    events = torch.randn(2, 5, 8)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    expected, _ = plain(events, mask)
    actual, _ = astro(events, mask)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    with torch.no_grad():
        astro.astro_strength.fill_(0.7)
    actual, _ = astro(events, mask)
    assert not torch.allclose(actual, expected)
    padded, _ = astro(torch.cat([events, torch.zeros(2, 3, 8)], dim=1),
                      torch.cat([mask, torch.ones(2, 3, dtype=torch.bool)], dim=1))
    torch.testing.assert_close(actual, padded)
    actual.square().sum().backward()
    for parameter in (astro.astro_strength, astro.astro_logit_decay):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad)
        assert parameter.grad.abs() > 0


def test_astrocyte_requires_neuromorphic_memory():
    with pytest.raises(ValueError, match="requires use_neuromorphic"):
        MonoTransformerRanker(use_neuromorphic=False, use_astrocyte=True)
