"""Neural ranker (H-006): feed tensors from raw shards, model, streaming training with full-val selection."""
import json

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.core.config import Config  # noqa: E402
from avito_rank.loaders.embeddings import load_embeddings  # noqa: E402
from avito_rank.nn.data import _deduplicate_cache, collate, feed_batches, read_feeds  # noqa: E402
from avito_rank.nn.model import NNRanker  # noqa: E402
from avito_rank.training.nn import nn_config  # noqa: E402

N_ITEMS = 400


def write_split(root, split, feeds, seed, with_target=True):
    """Raw shards like the competition: one row per feed, candidates and history as lists.
    Relevance = closeness of the item vector to the user's taste vector (also seen in history)."""
    rng = np.random.default_rng(seed)
    items = rng.normal(size=(N_ITEMS, 128))
    table = np.clip(np.round(items / np.abs(items).max() * 127), -127, 127).astype(np.int8)
    folder = root / split
    (folder / "impressions").mkdir(parents=True)
    (folder / "item_embeddings").mkdir()
    mm = np.memmap(folder / "item_embeddings" / "data.memmap", mode="w+", dtype=np.int8, shape=table.shape)
    mm[:] = table
    mm.flush()
    (folder / "item_embeddings" / "data.meta").write_text(
        json.dumps({"dtype": "int8", "shape": list(table.shape), "order": "C"}))
    rows = []
    for feed in range(feeds):
        taste = rng.normal(size=128)
        n = int(rng.integers(5, 25))
        cand = rng.choice(N_ITEMS, n, replace=False)
        rel = items[cand] @ taste
        target = (rel >= np.sort(rel)[-2]).astype(np.int8)  # top-2 are clicked
        emb_idx = cand.astype(np.int32)
        emb_idx[rng.random(n) < 0.05] = -1
        h = 0 if feed % 7 == 0 else int(rng.integers(1, 40))  # some empty histories
        hist = np.argsort(-(items @ taste))[:h] if h else np.array([], dtype=np.int64)
        h_idx = hist.astype(np.int32)
        if h:
            h_idx[rng.random(h) < 0.2] = -1
        row = {
            "feed_id": feed + seed * 10000, "timestamp": 0, "user_id": feed,
            "category_id": rng.integers(2, 50, n).astype(np.int8).tolist(),
            **{f"f{i}": rng.random(n).astype(np.float32).tolist() for i in range(1, 6)},
            "item_id__embedding_idx": emb_idx.tolist(), "item_id": (cand + 1000).astype(np.int32).tolist(),
            "user_embedding": np.clip(taste * 40, -127, 127).astype(np.int8).tolist(),
            "history__item_id": (hist + 1000).astype(np.int32).tolist(),
            "history__category_id": rng.integers(2, 50, h).astype(np.int8).tolist(),
            "history__event_type": rng.integers(1, 11, h).astype(np.int8).tolist(),
            "history__event_source": rng.integers(0, 20, h).astype(np.int8).tolist(),
            "history__item_id__embedding_idx": h_idx.tolist(),
        }
        if with_target:
            row["target"] = target.tolist()
        rows.append(row)
    half = len(rows) // 2
    for k, chunk in enumerate((rows[:half], rows[half:])):
        pl.DataFrame(chunk, schema_overrides={
            "category_id": pl.List(pl.Int8), "target": pl.List(pl.Int8), "user_embedding": pl.List(pl.Int8),
            "history__category_id": pl.List(pl.Int8), "history__event_type": pl.List(pl.Int8),
            "history__event_source": pl.List(pl.Int8), "history__item_id": pl.List(pl.Int32),
            "history__item_id__embedding_idx": pl.List(pl.Int32), "item_id": pl.List(pl.Int32),
            "item_id__embedding_idx": pl.List(pl.Int32), "feed_id": pl.Int32,
        } if with_target else None).write_parquet(folder / "impressions" / f"part-{k:05d}.parquet")
    return table


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    tables = {split: write_split(tmp_path / "competition", split, feeds, seed)
              for split, feeds, seed in (("train", 300, 1), ("val", 80, 2))}
    yield tmp_path, tables
    load_embeddings.cache_clear()


def test_read_feeds_maps_embeddings_and_keeps_empty_histories(data):
    root, tables = data
    path = sorted((root / "competition" / "val" / "impressions").glob("*.parquet"))
    block = read_feeds(path, "val")
    raw = pl.concat([pl.read_parquet(p) for p in path])
    assert len(block) == raw.height and block.c_off[-1] == raw["item_id"].list.len().sum()
    assert (np.diff(block.h_off) == raw["history__item_id"].list.len().to_numpy()).all()
    assert np.diff(block.h_off).min() == 0
    idx = raw["item_id__embedding_idx"].explode().to_numpy()
    assert (block.c_emb[idx < 0] == 0).all()
    assert np.array_equal(block.table[block.c_emb[idx >= 0]], tables["val"][idx[idx >= 0]])
    assert not block.table[0].any()


def test_collate_pads_and_keeps_every_positive_when_sampling(data):
    root, _ = data
    block = read_feeds(sorted((root / "competition" / "train" / "impressions").glob("*.parquet")), "train")
    feeds = np.arange(8)
    full = collate(block, feeds)
    assert full["c_pad"].shape == (8, block.sizes[:8].max())
    assert ((~full["c_pad"]).sum(1) == block.sizes[:8]).all()
    sampled = collate(block, feeds, neg_per_feed=2, rng=np.random.default_rng(0))
    assert ((~sampled["c_pad"]).sum(1) <= 4).all()
    assert sampled["target"].sum() == full["target"].sum()


def test_model_handles_empty_history_and_padding(data):
    root, _ = data
    block = read_feeds(sorted((root / "competition" / "val" / "impressions").glob("*.parquet")), "val")
    empty = np.flatnonzero(np.diff(block.h_off) == 0)[:2]
    batch = collate(block, np.r_[empty, 1, 2])
    model = NNRanker(width=32, layers=1, heads=2).eval()
    with torch.no_grad():
        scores = model({k: torch.as_tensor(v) for k, v in batch.items() if k != "rows"})
    assert scores.shape == batch["c_pad"].shape and torch.isfinite(scores).all()
    only_empty = collate(block, empty)
    with torch.no_grad():
        assert torch.isfinite(model({k: torch.as_tensor(v) for k, v in only_empty.items() if k != "rows"})).all()


def test_train_windows_use_window_specific_stats_and_covis(tmp_path, monkeypatch):
    import json

    from avito_rank.features.item_stats import msk_timestamp

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 40, 7)
    paths = sorted((tmp_path / "competition" / "train" / "impressions").glob("*.parquet"))
    assert len(paths) == 2
    for path, date in zip(paths, ("2026-09-14", "2026-09-18")):
        pl.read_parquet(path).with_columns(pl.lit(msk_timestamp(date)).alias("timestamp")).write_parquet(path)
    early = np.unique(np.concatenate(pl.read_parquet(paths[0])["item_id"].to_list())).astype(np.int32)
    late = np.unique(np.concatenate(pl.read_parquet(paths[1])["item_id"].to_list())).astype(np.int32)

    stats_dir = tmp_path / "work" / "item_stats"
    stats_dir.mkdir(parents=True)
    pl.DataFrame({"item_id": early, "it_n": np.full(len(early), 11.0, np.float32)}).write_parquet(
        stats_dir / "until_2026-09-11.parquet")
    pl.DataFrame({"item_id": late, "it_n": np.full(len(late), 22.0, np.float32)}).write_parquet(
        stats_dir / "until_2026-09-15.parquet")
    pl.DataFrame({"item_id": np.concatenate([early, late]), "it_n": np.zeros(len(early) + len(late), np.float32)}
                 ).write_parquet(stats_dir / "full.parquet")

    for version, first, value in (("cf1_w1", "2026-09-13", 10.0), ("cf1", "2026-09-17", 20.0)):
        folder = tmp_path / "work" / "features" / version / "train"
        folder.mkdir(parents=True)
        (folder / "_manifest.json").write_text(json.dumps({"kind": "covis", "train_from": first}))
        for index, path in enumerate(paths):
            keys = pl.read_parquet(path).select("feed_id", "item_id").explode("item_id")
            keys.with_columns(pl.lit(value, dtype=pl.Float32).alias("cf_sum")).write_parquet(
                folder / f"{index:04d}.parquet")

    cfg = {
        "feature_version": "v1", "item_stats": True,
        "train_windows": [
            {"train_from": "2026-09-13", "train_until": "2026-09-17", "item_stats_until": "2026-09-11",
             "extra_feature_versions": ["cf1_w1"]},
            {"train_from": "2026-09-17", "item_stats_until": "2026-09-15", "extra_feature_versions": ["cf1"]},
        ],
    }
    block = read_feeds(paths, "train", data_cfg=cfg, tabular_columns=["it_n", "cf_sum"])
    assert len(block) == 40
    first = block.c_off[:-1]
    np.testing.assert_allclose(block.tabular[first[:20], 0], 11.0)
    np.testing.assert_allclose(block.tabular[first[20:], 0], 22.0)
    np.testing.assert_allclose(block.tabular[first[:20], 1], 10.0)
    np.testing.assert_allclose(block.tabular[first[20:], 1], 20.0)
    # Every candidate row stays tied to its own window: early rows never see late stats and vice versa.
    assert set(block.tabular[:, 0].tolist()) == {11.0, 22.0} and set(block.tabular[:, 1].tolist()) == {10.0, 20.0}
    assert np.array_equal(block.tabular[:, 0] == 11.0, block.tabular[:, 1] == 10.0)

    # A single global window keeps the old behaviour: only the late shard survives.
    single = read_feeds(paths, "train", data_cfg={"feature_version": "v1", "train_from": "2026-09-17"},
                        tabular_columns=None)
    assert len(single) == 20

    from avito_rank.nn.data import train_windows
    with pytest.raises(ValueError, match="overlap"):
        train_windows({"train_windows": [{"train_from": "2026-09-13", "train_until": "2026-09-18"},
                                         {"train_from": "2026-09-17"}]})
    with pytest.raises(ValueError, match="train_from"):
        read_feeds(paths, "train", tabular_columns=["it_n"],
                   data_cfg={"feature_version": "v1", "item_stats": True, "train_windows": [
                       {"train_from": "2026-09-13", "train_until": "2026-09-17",
                        "item_stats_until": "2026-09-15", "extra_feature_versions": []}]})
    load_embeddings.cache_clear()


def test_train_nn_selects_on_full_val_and_predicts(data):
    from avito_rank.training import train
    from avito_rank.training.nn import predict_nn

    root, _ = data
    cfg = Config({
        "_path": str(root / "config.py"), "update_readme": False,
        "experiment": {"id": "E-test-nn", "seed": 1, "baseline": ""},
        "data": {"feature_version": "unused"},
        "nn": {"width": 32, "layers": 1, "heads": 2, "max_steps": 60, "eval_every": 20, "warmup": 5,
               "batch_feeds": 16, "workers": 0, "device": "cpu", "lr": 3e-3},
        "hooks": [{"type": "logger"}],
    })
    results = train(cfg)
    run = root / "work" / "runs" / "E-test-nn"
    pred = pl.read_parquet(run / "val_pred.parquet")
    raw = pl.concat([pl.read_parquet(p) for p in sorted((root / "competition" / "val" / "impressions").glob("*"))])
    assert pred.height == raw["item_id"].list.len().sum()
    assert results["best_step"] in (20, 40, 60) and results["val"]["ndcg"] > 0.6  # random is far lower
    again = predict_nn(run / "model", "val", device="cpu")
    joined = pred.join(again.rename({"score": "again"}), on=["feed_id", "item_id"])
    assert joined.height == pred.height
    assert np.allclose(joined["score"].to_numpy(), joined["again"].to_numpy(), atol=1e-4)


def test_multitask_head_returns_scores_and_probability_logits(data):
    root, _ = data
    block = read_feeds(sorted((root / "competition" / "val" / "impressions").glob("*")), "val")
    batch = collate(block, np.arange(4))
    model = NNRanker(width=32, layers=1, heads=2, multitask=True).eval()
    with torch.no_grad():
        scores, probability = model({k: torch.as_tensor(v) for k, v in batch.items() if k != "rows"}, return_prob=True)
    assert scores.shape == batch["c_pad"].shape
    assert probability.shape == batch["c_pad"].shape
    assert torch.isfinite(scores).all() and torch.isfinite(probability).all()


def test_hybrid_features_map_raw_shards_to_cache_numbers(data):
    root, _ = data
    raw = sorted((root / "competition" / "val" / "impressions").glob("*.parquet"))
    cache = root / "work" / "features" / "t" / "val"
    cache.mkdir(parents=True, exist_ok=True)
    for k, path in enumerate(raw):
        feeds = pl.read_parquet(path).explode(["item_id", "f1"])
        feeds.select("feed_id", "item_id", "f1").write_parquet(cache / f"{k:04d}.parquet")
    block = read_feeds(raw, "val", data_cfg={"feature_version": "t"}, tabular_columns=["f1"])
    assert block.tabular is not None
    assert block.tabular.shape == (len(block.item_id), 1)


def test_duplicate_cache_rows_are_collapsed_only_when_exact(tmp_path):
    cache = pl.DataFrame({
        "feed_id": [1, 1, 1, 2],
        "item_id": [10, 10, 20, 30],
        "cf_sum": [0.5, 0.5, 0.1, 0.2],
    })
    out = _deduplicate_cache(cache, tmp_path)
    assert out.height == 3
    assert out.filter(pl.col("feed_id") == 1)["item_id"].to_list() == [10, 20]

    conflicting = pl.DataFrame({
        "feed_id": [1, 1], "item_id": [10, 10], "cf_sum": [0.5, 0.7],
    })
    with pytest.raises(ValueError, match="different features"):
        _deduplicate_cache(conflicting, tmp_path)
def test_nn_config_filters_and_warns_mono_only_keys_for_decoder():
    from loguru import logger
    from avito_rank.training.nn import MONO_ONLY_DEFAULTS, nn_config

    messages = []
    sink = logger.add(messages.append, level="WARNING")
    try:
        resolved = nn_config(Config({"nn": {"arch": "decoder", "history_sees_candidates": True, "ema": 0.99}}))
    finally:
        logger.remove(sink)
    assert not (set(resolved) & set(MONO_ONLY_DEFAULTS))
    assert any("history_sees_candidates" in m and "ema" in m for m in messages)
    with pytest.raises(ValueError, match="mono_neuromorphic, feed_graph or decoupled"):
        nn_config(Config({"nn": {"arch": "decoder", "use_tabular": True}}))
    with pytest.raises(ValueError, match="decoder"):
        nn_config(Config({"nn": {"arch": "decoder", "modern_block": True}}))
    with pytest.raises(ValueError, match="mono_neuromorphic"):
        nn_config(Config({"nn": {"arch": "mono_neuromorphic", "typed_edge_bias": True}}))
    with pytest.raises(ValueError, match="unknown keys"):
        nn_config(Config({"nn": {"arch": "mono_neuromorphic", "use_astrocyte": True}}))


def test_modality_dropout_only_drops_non_empty_history_in_train_mode(data):
    root, _ = data
    block = read_feeds(sorted((root / "competition" / "val" / "impressions").glob("*")), "val")
    empty_idx = int(np.flatnonzero(np.diff(block.h_off) == 0)[0])
    non_empty_idx = int(np.flatnonzero(np.diff(block.h_off) > 0)[0])
    batch = collate(block, np.array([empty_idx, non_empty_idx]))
    tensors = {k: torch.as_tensor(v) for k, v in batch.items() if k != "rows"}

    zeroed = {k: v.clone() for k, v in tensors.items()}
    zeroed["floats"][1] = 0.0
    zeroed["user"][1] = 0.0
    zeroed_empty = {k: v.clone() for k, v in tensors.items()}
    zeroed_empty["floats"][0] = 0.0
    zeroed_empty["user"][0] = 0.0

    model = NNRanker(width=32, layers=1, heads=2, dropout=0.0, modality_dropout=1.0)
    model.train()
    with torch.no_grad():
        dropped = model(tensors)
        expected_non_empty = model(zeroed, modality_dropout=0.0)
        changed_empty = model(zeroed_empty, modality_dropout=0.0)
    torch.testing.assert_close(dropped[1], expected_non_empty[1], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dropped[0], expected_non_empty[0], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(dropped[0], changed_empty[0], atol=1e-5)

    model.eval()
    with torch.no_grad():
        eval_out = model(tensors)
        eval_clean = model(tensors, modality_dropout=0.0)
    torch.testing.assert_close(eval_out, eval_clean, atol=0.0, rtol=0.0)


def test_modality_dropout_schedule_and_validation():
    from avito_rank.training.nn import modality_dropout_prob, nn_config

    assert modality_dropout_prob(1, 100, 0.25, None, 0.5) == 0.25
    assert modality_dropout_prob(100, 100, 0.25, None, 0.5) == 0.25
    assert modality_dropout_prob(1, 192, 0.5, 0.0, 0.5) == pytest.approx(0.5)
    assert modality_dropout_prob(96, 192, 0.5, 0.0, 0.5) == pytest.approx(0.0)
    assert modality_dropout_prob(192, 192, 0.5, 0.0, 0.5) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="modality_dropout"):
        nn_config(Config({"nn": {"modality_dropout": 1.2}}))
    with pytest.raises(ValueError, match="decoder"):
        nn_config(Config({"nn": {"arch": "mono_neuromorphic", "modality_dropout": 0.25}}))

def test_feed_batches_attention_budget_is_per_feed(data):
    root, _ = data
    block = read_feeds(sorted((root / "competition" / "train" / "impressions").glob("*.parquet")), "train")
    order = np.arange(min(12, len(block)))
    assert [len(batch) for batch in feed_batches(block, order, 4, 10**9)] == [4, 4, 4]
    # A one-element budget cannot fit a whole feed, so every feed travels alone.
    assert [len(batch) for batch in feed_batches(block, order, 4, 1)] == [1] * 12


def test_train_feeds_buffer_feeds_buckets_batches(data):
    from avito_rank.training.nn import TrainFeeds

    root, _ = data
    paths = sorted((root / "competition" / "train" / "impressions").glob("*.parquet"))
    stream = TrainFeeds(paths, batch_feeds=4, neg_per_feed=0, seed=0, data_cfg={},
                        attention_budget=10**9, full_batches_only=False, buffer_feeds=8)
    stream_iter = iter(stream)
    for _ in range(4):
        loaded = next(stream_iter)
        assert len(loaded) == 1
        assert len(loaded[0]["c_pad"]) <= 4


def test_buffer_feeds_must_cover_a_batch():
    params = nn_config(Config({"nn": {"arch": "solo_transformer", "batch_feeds": 4, "buffer_feeds": 8}}))
    assert params["buffer_feeds"] == 8
    with pytest.raises(ValueError, match="buffer_feeds"):
        nn_config(Config({"nn": {"arch": "solo_transformer", "batch_feeds": 8, "buffer_feeds": 4}}))


@pytest.mark.parametrize("arch", ["decoder", "mono_neuromorphic", "feed_graph", "solo_transformer"])
@pytest.mark.parametrize("enabled", [False, True])
def test_disentangled_config_rejects_other_architectures(arch, enabled):
    with pytest.raises(ValueError, match="disentangled_tabular"):
        nn_config(Config({"nn": {"arch": arch, "disentangled_tabular": enabled}}))


@pytest.mark.parametrize("key,value", [
    ("cf_dropout", 0.0), ("it_dropout", 0.0), ("gd1_dropout", 0.0),
    ("nonzero_cf_coverage", False), ("mask_cf_on_empty_hist", False), ("aux_content_weight", 0.0),
    ("num_intents", 0), ("hybrid_hstu", False), ("hstu_min_denom", 1.0),
    ("empty_hist_prob", 0.0), ("hist_event_dropout", 0.0),
])
def test_decoupled_config_rejects_incompatible_explicit_keys(key, value):
    with pytest.raises(ValueError, match=key):
        nn_config(Config({"nn": {"arch": "decoupled", key: value}}))


@pytest.mark.parametrize("options", [
    {"collab_row_dropout": 0.1},
    {"use_tabular": True, "tabular_norm": "none"},
    {"cf_dropout": -0.1}, {"it_dropout": 1.1}, {"gd1_dropout": float("nan")},
])
def test_decoupled_disentangled_config_rejects_invalid_options(options):
    with pytest.raises(ValueError):
        nn_config(Config({"nn": {"arch": "decoupled", "disentangled_tabular": True, **options}}))


def test_decoupled_config_accepts_disentangled_and_legacy_settings():
    legacy = nn_config(Config({"nn": {"arch": "decoupled", "modality_dropout": 0.25}}))
    assert legacy["disentangled_tabular"] is False
    params = nn_config(Config({"nn": {
        "arch": "decoupled", "disentangled_tabular": True, "use_tabular": True,
        "tabular_norm": "log1p", "cf_dropout": 0.35, "it_dropout": 0.2,
        "gd1_dropout": 0.25, "nonzero_cf_coverage": True, "mask_cf_on_empty_hist": True,
        "aux_content_weight": 0.2, "modality_dropout": 0.25,
        "modality_dropout_end": 0.0, "modality_dropout_decay_frac": 0.5,
    }}))
    assert params["disentangled_tabular"] is True
    assert params["mask_cf_on_empty_hist"] is True
    assert params["modality_dropout_end"] == 0.0


def test_decoupled_optimizer_separates_streams_and_no_decay():
    from avito_rank.nn.decoupled import DecoupledTransformerRanker
    from avito_rank.training.nn import _COLLAB_PREFIXES, optimizer_for

    model = DecoupledTransformerRanker(
        width=16, heads=2, enc_layers=1, cross_layers=1, set_layers=1,
        disentangled_tabular=True, tabular_columns=("it_n", "cf_sum"),
    )
    opt = optimizer_for(model, {"lr": 0.001, "weight_decay": 0.05, "betas": (0.9, 0.98),
                                "backbone_lr_mult": 0.2}, no_decay_mode=True)
    assert len(opt.param_groups) == 4
    groups = {id(parameter): group for group in opt.param_groups for parameter in group["params"]}
    for name, parameter in model.named_parameters():
        group = groups[id(parameter)]
        assert group["lr"] == pytest.approx(0.001 if name.startswith(_COLLAB_PREFIXES) else 0.0002)
    for parameter in (model.collab_set.bias_cos, model.collab_set.bias_cat):
        assert groups[id(parameter)]["weight_decay"] == 0.0


@pytest.mark.parametrize("tabular_features", [0, 2])
def test_decoupled_loads_legacy_model_params_and_state(tabular_features):
    from avito_rank.training.nn import build_model

    params = {"arch": "decoupled", "width": 16, "heads": 2, "enc_layers": 1,
              "cross_layers": 1, "set_layers": 1, "tabular_features": tabular_features,
              "tabular_norm": "log1p"}
    original = build_model(params)
    restored = build_model(params)
    result = restored.load_state_dict(original.state_dict(), strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == []
    assert restored.disentangled_tabular is False


def test_decoupled_train_two_phase_and_predict(tmp_path, monkeypatch):
    from avito_rank.features.item_stats import msk_timestamp
    from avito_rank.training import train
    from avito_rank.training.nn import predict_nn

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 12, 61)
    write_split(tmp_path / "competition", "val", 8, 62)
    for path in (tmp_path / "competition" / "train" / "impressions").glob("*.parquet"):
        pl.read_parquet(path).with_columns(pl.lit(msk_timestamp("2026-09-18")).alias("timestamp")).write_parquet(path)
    for split in ("train", "val"):
        cache = tmp_path / "work" / "features" / "cf1" / split
        cache.mkdir(parents=True)
        if split == "train":
            (cache / "_manifest.json").write_text(json.dumps({"kind": "covis", "train_from": "2026-09-17"}))
        paths = sorted((tmp_path / "competition" / split / "impressions").glob("*.parquet"))
        for index, path in enumerate(paths):
            (pl.read_parquet(path).select("feed_id", "item_id").explode("item_id")
             .with_columns((pl.col("item_id").cast(pl.Float32) / 2000).alias("cf_sum"))
             .write_parquet(cache / f"{index:04d}.parquet"))

    common = {"arch": "decoupled", "width": 16, "heads": 2, "dropout": 0.0,
              "enc_layers": 1, "cross_layers": 1, "set_layers": 1, "pair_metrics": 2,
              "pair_proj_dim": 8, "pair_gates": 2, "disentangled_tabular": True,
              "max_steps": 2, "eval_every": 2, "warmup": 1, "batch_feeds": 4,
              "eval_batch_feeds": 4, "workers": 0, "device": "cpu",
              "modality_dropout": 0.25, "use_numeric_ple": False}

    def config(name, options):
        return Config({"_path": str(tmp_path / f"{name}.py"), "update_readme": False,
                       "experiment": {"id": name, "seed": 1, "baseline": ""},
                       "data": {"feature_version": "v1", "train_from": "2026-09-17",
                                "extra_feature_versions": ["cf1"]},
                       "nn": {**common, **options}, "hooks": []})

    train(config("E-test-decv2-pre", {"use_tabular": False}))
    pre_dir = tmp_path / "work" / "runs" / "E-test-decv2-pre" / "model"
    assert (pre_dir / "model.pt").exists()
    train(config("E-test-decv2-fine", {"use_tabular": True, "tabular_norm": "log1p",
                 "tabular_columns": ["cf_sum"], "init_weights": str(pre_dir / "model.pt"),
                 "mask_cf_on_empty_hist": True, "nonzero_cf_coverage": True, "backbone_lr_mult": 0.2}))
    fine_run = tmp_path / "work" / "runs" / "E-test-decv2-fine"
    meta = json.loads((fine_run / "model" / "model.json").read_text())
    assert meta["params"]["disentangled_tabular"] is True
    assert meta["params"]["tabular_columns"] == ["cf_sum"]
    expected = pl.read_parquet(fine_run / "val_pred.parquet")
    actual = predict_nn(fine_run / "model", "val", device="cpu")
    joined = expected.join(actual.rename({"score": "again"}), on=["feed_id", "item_id"], validate="1:1")
    assert joined.height == expected.height
    np.testing.assert_allclose(joined["score"].to_numpy(), joined["again"].to_numpy(), atol=1e-5)
    load_embeddings.cache_clear()

