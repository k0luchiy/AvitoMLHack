import json

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.core.config import Config  # noqa: E402
from avito_rank.features.item_stats import msk_timestamp  # noqa: E402
from avito_rank.training import history_revisit as revisit  # noqa: E402
from avito_rank.training.nn import build_model, train_nn  # noqa: E402


def _history(items):
    return np.array([[item, item, 1, 2, 3] for item in reversed(items)], dtype=np.int32)


def test_examples_only_see_old_preceding_events():
    history = _history([1, 2, 3, 3, 4, 3, 6, 7, 8])
    examples = dict(revisit.return_examples(history, min_prefix=2, lookahead=3, max_prefix=2))
    assert examples[3].label
    assert not examples[4].label
    assert 6 not in examples  # incomplete lookahead
    assert examples[3].history[:, 0].tolist() == [2, 1]
    immediate = _history([1, 2, 3, 3, 0, 3, 6])
    assert not dict(revisit.return_examples(immediate, 2, 3, 2))[3].label


def test_category_shuffle_keeps_rates():
    true = np.array([1, 0, 0, 1, 1, 0], dtype=bool)
    cats = np.array([2, 2, 2, 3, 3, 3])
    copy = true.copy()
    shuffled = revisit.shuffle_labels(true, cats, seed=9)
    np.testing.assert_array_equal(true, copy)
    for cat in np.unique(cats):
        assert shuffled[cats == cat].sum() == true[cats == cat].sum()
    np.testing.assert_array_equal(shuffled, revisit.shuffle_labels(true, cats, seed=9))


def test_cpu_run_excludes_future_and_exports_compatible_solo(tmp_path, monkeypatch):
    seed = 42
    start = msk_timestamp("2026-09-16")
    cutoff = msk_timestamp("2026-09-17")
    train_user = next(u for u in range(1, 100) if not revisit.heldout_user(u, seed, 0.5))
    hold_user = next(u for u in range(1, 100) if revisit.heldout_user(u, seed, 0.5))

    def row(user, day, items):
        return {"user_id": user, "timestamp": day, **dict(zip(revisit._HISTORY, _history(items).T.tolist()))}

    rows = [row(u, start, [1, 2, 3, 4, 3, 6, 7]) for u in (train_user, hold_user)]
    rows.append(rows[0].copy())  # deduplication by user-item
    rows.append(row(train_user, cutoff, [1, 2, 8, 9, 8, 10, 11]))  # excluded
    shard = tmp_path / "train.parquet"
    pl.DataFrame(rows).write_parquet(shard)
    work = tmp_path / "work"
    monkeypatch.setenv("AVITO_WORK_DIR", str(work))
    monkeypatch.setattr(revisit, "impression_files", lambda split: [shard] if split == "train" else [])
    table = np.random.default_rng(seed).integers(-127, 127, size=(12, 128), dtype=np.int8)
    monkeypatch.setattr(revisit, "load_embeddings", lambda split: table)
    source = tmp_path / "initial"
    source.mkdir()
    params = dict(arch="solo_transformer", width=8, heads=2, enc_layers=1,
                  cross_layers=0, set_layers=0, num_intents=0, use_numeric_ple=False, dropout=0.0)
    model = build_model(params)
    torch.save(model.state_dict(), source / "model.pt")
    (source / "model.json").write_text(json.dumps({"params": params}))
    cfg = Config(
        experiment={"id": "revisit-cpu", "seed": seed},
        data={"train_from": "2026-09-16", "train_until": "2026-09-17"},
        nn=dict(init_weights=str(source), max_steps=1, batch_feeds=2, lr=0.01, train_files=0, device="cpu"),
        auxiliary=dict(task="history_revisit", min_prefix_events=2, lookahead_events=2, max_prefix_events=4,
                       user_holdout_fraction=0.5, label_shuffle=None, user_embedding="zero",
                       transfer_modules=["encoder", "item"], require_distinct_intervening_item=True,
                       deduplicate_overlapping_user_histories=True),
    )
    results = train_nn(cfg)
    assert results["train_examples"] == results["holdout_examples"] == 2
    assert results["holdout_positives"] == 1
    assert np.isfinite(results["holdout_logloss"])
    out = work / "runs" / cfg.experiment.id / "model"
    checkpoint = torch.load(out / "model.pt", weights_only=True)
    assert json.loads((out / "model.json").read_text())["params"] == params
    assert any(not torch.equal(weight, checkpoint[key]) for key, weight in model.state_dict().items()
               if key.startswith(("encoder.", "item.")))
    for key, weight in model.state_dict().items():
        if not key.startswith(("encoder.", "item.")):
            assert torch.equal(weight, checkpoint[key])
    model.load_state_dict(checkpoint)
