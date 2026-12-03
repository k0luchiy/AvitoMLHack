"""Exercise auxiliary Solo training through the ordinary train entry point."""

import json

import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.core.config import Config
from avito_rank.features.item_stats import msk_timestamp
from avito_rank.loaders.embeddings import load_embeddings
from avito_rank.training import train
from avito_rank.training.nn import predict_nn

from test_nn_ranker import write_split


@pytest.fixture
def auxiliary_data(tmp_path, monkeypatch):
    data = tmp_path / "competition"
    work = tmp_path / "work"
    monkeypatch.setenv("AVITO_DATA_DIR", str(data))
    monkeypatch.setenv("AVITO_WORK_DIR", str(work))
    load_embeddings.cache_clear()
    write_split(data, "train", 40, 1)
    write_split(data, "val", 8, 2)
    yield data, work
    load_embeddings.cache_clear()


def solo_config(task, **options):
    return Config({
        "_path": "unused/config.py",
        "update_readme": False,
        "experiment": {"id": task, "seed": 42},
        "data": {"feature_version": "v1"},
        "hooks": [],
        "checkpoint": {"save_every": 1},
        "nn": {
            "arch": "solo_transformer",
            "width": 16,
            "heads": 2,
            "enc_layers": 1,
            "cross_layers": 1,
            "set_layers": 1,
            "batch_feeds": 6,
            "eval_batch_feeds": 6,
            "max_steps": 1,
            "eval_every": 1,
            "warmup": 1,
            "workers": 0,
            "device": "cpu",
            "dropout": 0,
            "use_numeric_ple": False,
        },
        "auxiliary": {"task": task, **options},
    })


def check_export(work, run, expected_steps=1):
    folder = work / "runs" / run
    model = folder / "model"
    weights = torch.load(model / "model.pt", map_location="cpu", weights_only=True)
    assert not any(key.startswith("f123_head.") for key in weights)
    assert json.loads((model / "model.json").read_text())["params"]["arch"] == "solo_transformer"
    assert (folder / "checkpoints" / f"step_{expected_steps:09}.pt").is_file()
    predicted = predict_nn(model, "val", device="cpu")
    assert predicted.height == pl.read_parquet(folder / "val_pred.parquet").height


def test_masked_auxiliary_trains_exports_and_resumes(auxiliary_data):
    _, work = auxiliary_data
    cfg = solo_config(
        "masked_f123",
        fields=["f1", "f2", "f3"],
        target="within_feed_percentile",
        loss="mse",
        feed_mask_probability=1.0,
        loss_weight=0.1,
        holdout={"unit": "user_id", "fraction": 0.4, "seed": 42},
    )
    first = train(cfg)
    assert first["train"]["restoration"]["valid_count"] > 0
    check_export(work, "masked_f123")
    checkpoint = work / "runs/masked_f123/checkpoints/step_000000001.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert "f123_head.weight" in state["model"]
    cfg.checkpoint.resume_from = str(checkpoint)
    cfg.nn.max_steps = 2
    cfg.experiment.id = "masked_resumed"
    resumed = train(cfg)
    assert resumed["best_step"] == 2
    check_export(work, "masked_resumed", 2)


@pytest.mark.parametrize("pair_mode", ["same_item", "shuffled_item"])
def test_same_item_auxiliary_trains_and_exports(auxiliary_data, pair_mode):
    data, work = auxiliary_data
    for path in (data / "train/impressions").glob("*.parquet"):
        old = pl.read_parquet(path)
        rows = old.to_dicts()
        for index, row in enumerate(rows):
            row["item_id"] = list(range(1000, 1000 + len(row["item_id"])))
            row["category_id"] = [1] * len(row["item_id"])
            row["pos"] = list(range(len(row["item_id"])))
            row["target"] = [int(j == index % 4) for j in range(len(row["item_id"]))]
        pl.DataFrame(rows, schema_overrides={**old.schema, "pos": pl.List(pl.Int16)}).write_parquet(path)
    cfg = solo_config(
        "same_item_pairwise",
        pair_mode=pair_mode,
        loss_weight=0.1,
        pair_seed=42,
        train_from="1969-12-31",
        timezone="Europe/Moscow",
        position_bin_width=10,
        feed_size_upper_bounds=[20, 50, 100, 300],
        popularity_bucket_base=2,
        max_pairs_per_positive=1,
        max_pairs_per_item=8,
        score_normalization="feed_zscore",
        score_std_floor=1e-6,
    )
    cfg.data.train_from = cfg.auxiliary.train_from
    result = train(cfg)
    assert result["train"]["feeds"] > 0
    check_export(work, "same_item_pairwise")


def test_masked_and_revisit_handoff_to_solo_finetune_with_ple(auxiliary_data):
    data, work = auxiliary_data
    masked_pre = solo_config(
        "masked_f123",
        fields=["f1", "f2", "f3"],
        target="within_feed_percentile",
        loss="mse",
        feed_mask_probability=0.5,
        loss_weight=0.1,
        holdout={"unit": "user_id", "fraction": 0.4, "seed": 42},
    )
    masked_pre.nn.use_numeric_ple = True
    masked_pre.experiment.id = "masked_ple_pre"
    train(masked_pre)
    check_export(work, "masked_ple_pre")

    masked_ft = solo_config("masked_f123")
    masked_ft.pop("auxiliary")
    masked_ft.experiment.id = "masked_ple_ft"
    masked_ft.nn.use_numeric_ple = True
    masked_ft.nn.init_weights = "masked_ple_pre"
    assert train(masked_ft)["best_step"] == 1
    check_export(work, "masked_ple_ft")

    for path in (data / "train/impressions").glob("*.parquet"):
        old = pl.read_parquet(path)
        rows = old.to_dicts()
        for row in rows:
            # Newest-first history containing repeated item 1005 with an intervening item 1006.
            row["history__item_id"] = [1008, 1007, 1005, 1006, 1005, 1004, 1003, 1002]
            row["history__item_id__embedding_idx"] = [8, 7, 5, 6, 5, 4, 3, 2]
            row["history__category_id"] = [5] * 8
            row["history__event_type"] = [1] * 8
            row["history__event_source"] = [1] * 8
        pl.DataFrame(rows, schema=old.schema).write_parquet(path)

    revisit_pre = Config({
        "_path": "unused/config.py",
        "update_readme": False,
        "experiment": {"id": "revisit_ple_pre", "seed": 42},
        "data": {"train_from": "1969-12-31", "train_until": "2026-09-17"},
        "nn": {
            "init_weights": "masked_ple_pre",
            "max_steps": 1,
            "batch_feeds": 4,
            "lr": 1e-4,
            "train_files": 0,
            "device": "cuda",
        },
        "auxiliary": {
            "task": "history_revisit",
            "min_prefix_events": 2,
            "max_prefix_events": 4,
            "lookahead_events": 2,
            "require_distinct_intervening_item": True,
            "deduplicate_overlapping_user_histories": True,
            "label_shuffle": None,
            "user_holdout_fraction": 0.4,
            "max_train_examples": 64,
            "max_holdout_examples": 32,
            "batch_examples": 4,
            "user_embedding": "zero",
            "transfer_modules": ["encoder", "item"],
        },
    })
    # Also ensure non-positive timestamps stay within [1969-12-31, 2026-09-17) and device falls back safely.
    assert msk_timestamp("2026-09-17") > 0
    revisit_res = train(revisit_pre)
    assert revisit_res["train_examples"] >= 1 and revisit_res["holdout_examples"] >= 1

    revisit_ft = solo_config("revisit_ple_ft")
    revisit_ft.pop("auxiliary")
    revisit_ft.nn.use_numeric_ple = True
    revisit_ft.nn.init_weights = "revisit_ple_pre"
    assert train(revisit_ft)["best_step"] == 1
    check_export(work, "revisit_ple_ft")


def test_auxiliary_validation_guards(auxiliary_data):
    _, work = auxiliary_data
    bad_task = solo_config("unknown_aux")
    with pytest.raises(ValueError, match="Unsupported nn auxiliary task"):
        train(bad_task)

    bad_cv = solo_config(
        "masked_f123",
        fields=["f1", "f2", "f3"],
        target="within_feed_percentile",
        loss="mse",
        feed_mask_probability=0.5,
        loss_weight=0.1,
        holdout={"unit": "user_id", "fraction": 0.4, "seed": 42},
    )
    bad_cv.nn.val_cv_folds = 5
    with pytest.raises(ValueError, match="auxiliary tasks require"):
        train(bad_cv)

    base = solo_config(
        "masked_f123",
        fields=["f1", "f2", "f3"],
        target="within_feed_percentile",
        loss="mse",
        feed_mask_probability=1.0,
        loss_weight=0.1,
        holdout={"unit": "user_id", "fraction": 0.4, "seed": 42},
    )
    base.experiment.id = "aux_guard_base"
    train(base)
    mismatch = solo_config(
        "masked_f123",
        fields=["f1", "f2", "f3"],
        target="within_feed_percentile",
        loss="mse",
        feed_mask_probability=0.5,
        loss_weight=0.1,
        holdout={"unit": "user_id", "fraction": 0.4, "seed": 42},
    )
    mismatch.checkpoint.resume_from = str(work / "runs/aux_guard_base/checkpoints/step_000000001.pt")
    mismatch.nn.max_steps = 2
    with pytest.raises(ValueError, match="different auxiliary tasks or settings"):
        train(mismatch)
