"""Unit tests for HistorySASRec, chronological ordering, InfoNCE, feature export and leakage guards."""
import json

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.features.item_stats import msk_timestamp  # noqa: E402
from avito_rank.features.tabular import load_table  # noqa: E402
from avito_rank.loaders.embeddings import load_embeddings  # noqa: E402
from avito_rank.seq.data import PreSplitHistoryStream, collate_history_rows, prepare_oldest_first  # noqa: E402
from avito_rank.seq.export import SEQ_COLUMNS, export_sasrec_features  # noqa: E402
from avito_rank.seq.sasrec import HistorySASRec  # noqa: E402
from avito_rank.seq.trainer import NegativeRingBuffer, compute_all_position_infonce, train_sasrec  # noqa: E402


def _write_split_with_timestamps(root, split, feeds, seed, ts_fn):
    rng = np.random.default_rng(seed)
    n_items = 120
    items = rng.normal(size=(n_items, 128))
    table = np.clip(np.round(items / np.abs(items).max() * 127), -127, 127).astype(np.int8)
    folder = root / split
    (folder / "impressions").mkdir(parents=True, exist_ok=True)
    (folder / "item_embeddings").mkdir(exist_ok=True)
    mm = np.memmap(folder / "item_embeddings" / "data.memmap", mode="w+", dtype=np.int8, shape=table.shape)
    mm[:] = table
    mm.flush()
    (folder / "item_embeddings" / "data.meta").write_text(
        json.dumps({"dtype": "int8", "shape": list(table.shape), "order": "C"})
    )

    rows = []
    for feed in range(feeds):
        taste = rng.normal(size=128)
        n = int(rng.integers(5, 16))
        cand = rng.choice(n_items, n, replace=False)
        rel = items[cand] @ taste
        target = (rel >= np.sort(rel)[-1]).astype(np.int8)
        emb_idx = cand.astype(np.int32)
        emb_idx[0] = -1  # verify missing candidate embedding handling
        h = 0 if feed % 6 == 0 else int(rng.integers(3, 18))
        hist = rng.choice(n_items, h, replace=True) if h else np.array([], dtype=np.int64)
        h_idx = hist.astype(np.int32)
        if h >= 2:
            h_idx[1] = -1
        rows.append({
            "feed_id": feed + seed * 1000,
            "timestamp": int(ts_fn(feed)),
            "user_id": feed + 1,
            "category_id": rng.integers(2, 20, n).astype(np.int8).tolist(),
            **{f"f{i}": rng.random(n).astype(np.float32).tolist() for i in range(1, 6)},
            "item_id__embedding_idx": emb_idx.tolist(),
            "item_id": (cand + 1000).astype(np.int32).tolist(),
            "user_embedding": np.clip(taste * 40, -127, 127).astype(np.int8).tolist(),
            "history__item_id": (hist + 1000).astype(np.int32).tolist(),
            "history__category_id": rng.integers(2, 20, h).astype(np.int8).tolist(),
            "history__event_type": rng.integers(1, 11, h).astype(np.int8).tolist(),
            "history__event_source": rng.integers(0, 6, h).astype(np.int8).tolist(),
            "history__item_id__embedding_idx": h_idx.tolist(),
            "target": target.tolist(),
        })
    pl.DataFrame(rows, schema_overrides={
        "category_id": pl.List(pl.Int8), "target": pl.List(pl.Int8), "user_embedding": pl.List(pl.Int8),
        "history__category_id": pl.List(pl.Int8), "history__event_type": pl.List(pl.Int8),
        "history__event_source": pl.List(pl.Int8), "history__item_id": pl.List(pl.Int32),
        "history__item_id__embedding_idx": pl.List(pl.Int32), "item_id": pl.List(pl.Int32),
        "item_id__embedding_idx": pl.List(pl.Int32), "feed_id": pl.Int32, "timestamp": pl.Int32,
        "user_id": pl.Int32,
    }).write_parquet(folder / "impressions" / "part-00000.parquet")


def test_prepare_oldest_first_slices_newest_and_reverses():
    # Newest-first input: newest=100, older=200, oldest=300
    ids, cats, types, srcs, idx = prepare_oldest_first(
        [100, 200, 300], [1, 2, 3], [4, 5, 6], [0, 1, 2], [10, 20, 30], max_len=2
    )
    np.testing.assert_array_equal(ids, [200, 100])
    np.testing.assert_array_equal(cats, [2, 1])
    np.testing.assert_array_equal(types, [5, 4])
    np.testing.assert_array_equal(srcs, [1, 0])
    np.testing.assert_array_equal(idx, [20, 10])


def test_history_sasrec_causality_padding_and_empty_history():
    torch.manual_seed(7)
    model = HistorySASRec(max_len=16, d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0).eval()
    h_emb = torch.randn(2, 6, 128)
    h_miss = torch.zeros(2, 6)
    h_cat = torch.randint(1, 20, (2, 6))
    h_type = torch.randint(1, 11, (2, 6))
    h_src = torch.randint(0, 6, (2, 6))

    with torch.no_grad():
        vec_a, cat_a = model.encode_sequence(h_emb, h_miss, h_cat, h_type, h_src)
        h_emb_future = h_emb.clone()
        h_emb_future[:, 3:] = torch.randn(2, 3, 128)
        vec_b, cat_b = model.encode_sequence(h_emb_future, h_miss, h_cat, h_type, h_src)
    # Causal invariance: future edits at >= 3 must not alter states at positions 0..2.
    torch.testing.assert_close(vec_a[:, :3], vec_b[:, :3], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(cat_a[:, :3], cat_b[:, :3], atol=1e-6, rtol=1e-6)

    # Empty history returns zero vectors cleanly; active prefix matches encode_sequence at length-1.
    with torch.no_grad():
        last_vec, last_cat = model.encode_last(
            h_emb, h_miss, h_cat, h_type, h_src, torch.tensor([0, 3])
        )
    assert torch.all(last_vec[0] == 0)
    assert torch.all(last_cat[0] == 0)
    torch.testing.assert_close(last_vec[1], vec_a[1, 2], atol=1e-6, rtol=1e-6)


def test_repeat_window_mask_and_infonce_false_negative_masking():
    rng = np.random.default_rng(1)
    table = rng.normal(size=(50, 128)).astype(np.float32)
    rows = [
        # Oldest-first: [10, 20, 10, 30] -> at t=1 target=10 repeats t=0 within window; t=2 target=30 valid.
        (np.array([10, 20, 10, 30], np.int32), np.array([1, 2, 1, 3], np.int16),
         np.array([1, 1, 1, 1], np.int16), np.array([0, 0, 0, 0], np.int16), np.array([1, 2, 1, 3], np.int32)),
        (np.array([40, 41], np.int32), np.array([4, 5], np.int16),
         np.array([1, 1], np.int16), np.array([0, 0], np.int16), np.array([4, -1], np.int32)),
    ]
    batch = collate_history_rows(rows, table, repeat_window=8)
    expected = np.array([[True, False, True], [False, False, False]])
    np.testing.assert_array_equal(batch["valid_target"], expected)

    model = HistorySASRec(max_len=8, d_model=32, n_heads=2, n_layers=1, d_ff=64, dropout=0.0, use_item_adapter=True)
    ring = NegativeRingBuffer(capacity=16)
    loss, stats = compute_all_position_infonce(model, batch, ring, torch.device("cpu"), amp=False, rng=rng)
    assert torch.isfinite(loss)
    assert stats["queries"] == 2
    assert ring.size > 0
    loss.backward()
    # False-negative masking must not poison the learned temperature or any other gradient.
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_pre_split_stream_train_export_and_tabular_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()

    t_pre = msk_timestamp("2026-09-10") + 100
    t_post = msk_timestamp("2026-09-17") + 100
    t_val = msk_timestamp("2026-09-22") + 100
    _write_split_with_timestamps(
        tmp_path / "competition", "train", 20, seed=1, ts_fn=lambda i: t_pre if i < 12 else t_post
    )
    _write_split_with_timestamps(tmp_path / "competition", "val", 8, seed=2, ts_fn=lambda i: t_val)
    _write_split_with_timestamps(tmp_path / "competition", "test", 8, seed=3, ts_fn=lambda i: t_val + 86400)

    # PreSplitHistoryStream strictly reads timestamp < 2026-09-17
    stream = PreSplitHistoryStream(
        sorted((tmp_path / "competition" / "train" / "impressions").glob("*.parquet")),
        batch_feeds=4, max_len=16, until="2026-09-17", infinite=False,
    )
    batches = list(stream)
    assert sum(len(b["lengths"]) for b in batches) <= 12

    model_dir = tmp_path / "work" / "seq" / "sasrec_test"
    meta = train_sasrec(
        model_dir, max_steps=4, eval_every=2, batch_feeds=4, max_len=16,
        d_model=32, n_heads=2, n_layers=1, d_ff=64, workers=0, device="cpu", amp=False,
        max_in_batch_neg=16, max_queue_neg=16, queue_capacity=64,
    )
    assert meta["best_step"] in (2, 4)

    export_sasrec_features(
        model_dir, version="seq_sasrec_v1", splits=("train", "val", "test"),
        train_files=1, train_from="2026-09-17", batch_feeds=4, device="cpu", amp=False,
    )
    # Prepare minimal v1 feature cache matching raw rows so load_table joins seq_sasrec_v1
    for split in ("train", "val", "test"):
        v1_dir = tmp_path / "work" / "features" / "v1" / split
        v1_dir.mkdir(parents=True, exist_ok=True)
        raw = pl.read_parquet(tmp_path / "competition" / split / "impressions" / "part-00000.parquet")
        base_cols = ["feed_id", "timestamp", "user_id", "item_id", "category_id", "f1", "target"]
        exploded = raw.select(base_cols).explode(["item_id", "category_id", "f1", "target"])
        exploded.write_parquet(v1_dir / "0000.parquet")

    train_seq = pl.read_parquet(tmp_path / "work" / "features" / "seq_sasrec_v1" / "train" / "0000.parquet")
    assert set(SEQ_COLUMNS).issubset(train_seq.columns)
    raw_train = pl.read_parquet(tmp_path / "competition" / "train" / "impressions" / "part-00000.parquet")
    pre_feeds = set(raw_train.filter(pl.col("timestamp") < t_post)["feed_id"].to_list())
    pre_scores = train_seq.filter(pl.col("feed_id").is_in(pre_feeds))["seq_cos"]
    assert not pre_scores.is_finite().fill_null(False).any()

    with pytest.raises(ValueError, match="train_from"):
        load_table("train", {
            "feature_version": "v1",
            "extra_feature_versions": ["seq_sasrec_v1"],
            "train_from": "2026-09-16",
            "context": False,
        })

    tbl = load_table("train", {
        "feature_version": "v1",
        "extra_feature_versions": ["seq_sasrec_v1"],
        "train_from": "2026-09-17",
        "context": False,
    })
    assert all(c in tbl.features for c in SEQ_COLUMNS)
    load_embeddings.cache_clear()
