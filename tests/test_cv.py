import json
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from avito_rank.core.config import Config
from avito_rank.core.paths import REPO_ROOT
from avito_rank.features.tabular import load_table
from avito_rank.models import load_model
from avito_rank.predictors import predict_split
from avito_rank.training import train
from avito_rank.training.cv import _FoldRecorder, group_sizes, user_folds


def test_user_folds_keep_users_together_and_are_deterministic():
    users = np.array([5, 3, 5, 9, 3, 1, 9, 9])
    folds = user_folds(users, 3, seed=0)
    for u in np.unique(users):
        assert len(set(folds[users == u])) == 1
    assert (folds == user_folds(users, 3, seed=0)).all()
    assert set(folds) <= {0, 1, 2}


def test_group_sizes():
    assert group_sizes(np.array([1, 1, 2, 3, 3, 3])).tolist() == [2, 1, 3]


def make_val(folder, feeds=80, size=12, seed=0):
    rng = np.random.default_rng(seed)
    n = feeds * size
    f1 = rng.normal(size=n)
    target = (f1 + rng.normal(scale=0.5, size=n) > 1.2).astype(np.int8)
    feed = np.repeat(np.arange(feeds), size)
    target[np.arange(feeds) * size] = 1  # every feed has a positive
    folder.mkdir(parents=True)
    pl.DataFrame({
        "feed_id": feed, "timestamp": np.zeros(n, np.int32), "user_id": feed % 17, "item_id": np.arange(n),
        "category_id": rng.integers(1, 4, n).astype(np.int8), "f1": f1.astype(np.float32),
        "f2": rng.normal(size=n).astype(np.float32), "target": target,
    }).write_parquet(folder / "0000.parquet")


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    make_val(tmp_path / "features" / "t" / "val")
    return tmp_path


def cv_config(tmp_path, **data):
    return Config({
        "_path": str(tmp_path / "config.py"), "update_readme": False,
        "experiment": {"id": "E-test-cv", "seed": 1, "baseline": ""},
        "data": {"feature_version": "t", "context": False, **data},
        "cv": {"folds": 3, "seed": 0},
        "model": {"type": "lgbm_ranker", "num_boost_round": 40, "eval_every": 10,
                  "params": {"objective": "lambdarank", "num_leaves": 7, "min_data_in_leaf": 5, "learning_rate": 0.1,
                             "num_threads": 1, "seed": 1}},
        "hooks": [{"type": "logger"}],
    })


def test_cv_run_scores_every_val_row_out_of_fold_and_saves_an_ensemble(work):
    cfg = cv_config(work)
    results = train(cfg)
    run = work / "runs" / "E-test-cv"
    pred = pl.read_parquet(run / "val_pred.parquet")
    assert pred.height == 80 * 12 and pred["score"].is_not_null().all()
    assert results["train"]["folds"] == 3 and results["best_step"] in (10, 20, 30, 40)
    assert results["val"]["ndcg"] > 0.6  # f1 is informative
    model = load_model(run / "model")
    assert type(model).__name__ == "FoldEnsemble" and len(model.models) == 3
    X = load_table("val", cfg.data).X
    np.testing.assert_allclose(predict_split(run / "model", "val", cfg.data)["score"], model.predict(X))


def test_stacked_scores_join_for_val_and_refuse_train(work):
    train(cv_config(work))
    table = load_table("val", {"feature_version": "t", "context": False, "stack_from": ["E-test-cv"]})
    assert "stack__E-test-cv" in table.features and table.frame["stack__E-test-cv"].is_not_null().all()
    with pytest.raises(ValueError, match="no out-of-sample"):
        load_table("train", {"feature_version": "t", "context": False, "stack_from": ["E-test-cv"]})


def test_fold_recorder_adds_base_score_to_correction():
    recorder = _FoldRecorder(np.zeros((2, 1)), base=np.array([10.0, 20.0], np.float32))
    recorder.evaluate(5, lambda _: np.array([1.0, 2.0], np.float32))
    assert recorder.preds[5].tolist() == [11.0, 22.0]


@pytest.fixture
def stage2(work):
    v1 = work / "features" / "t"
    val = pl.read_parquet(v1 / "val" / "0000.parquet")
    test = val.drop("target").with_columns(pl.col("feed_id", "item_id") + 1000)
    (v1 / "test").mkdir()
    test.write_parquet(v1 / "test" / "0000.parquet")
    base = work / "runs" / "E-test-base"
    base.mkdir(parents=True)
    for split, frame, weight in [("val", val, 3), ("test", test, -4)]:
        scores = frame.select("feed_id", "item_id",
                              (weight * pl.col("f1").cast(pl.Float64) + pl.col("item_id") * 1e-9).alias("score"))
        scores.reverse().write_parquet(base / f"{split}_pred.parquet")
    cfg = cv_config(work)
    cfg.cv.init_from = "E-test-base"
    train(cfg)
    return cfg, work / "runs" / cfg.experiment.id / "model", base


@pytest.mark.parametrize("legacy", [False, True])
def test_stage2_adds_base_by_key_after_reload(stage2, legacy):
    cfg, model_dir, _ = stage2
    meta_path = model_dir / "model.json"
    meta = json.loads(meta_path.read_text())
    assert meta["init_from"] == cfg.cv.init_from
    if legacy:
        del meta["init_from"]
        meta_path.write_text(json.dumps(meta))
    else:
        # New models are readable even if only the model directory was copied.
        (model_dir.parent / "config.json").unlink()
    model = load_model(model_dir)
    for split, weight in [("val", 3), ("test", -4)]:
        table = load_table(split, cfg.data)
        correction = model.predict(table.X)
        expected = (correction + weight * table.frame["f1"].to_numpy().astype(np.float64)
                    + table.frame["item_id"].to_numpy() * 1e-9)
        scores = predict_split(model_dir, split, cfg.data, expected_init_from=cfg.cv.init_from)
        assert scores.select("feed_id", "item_id").equals(table.keys)
        np.testing.assert_allclose(scores["score"].to_numpy(), expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize(("failure", "error", "message"), [
    ("missing_file", FileNotFoundError, "test_pred.parquet"),
    ("missing_row", ValueError, "base scores, got"),
    ("wrong_key", ValueError, "missing or non-finite base scores"),
    ("nan", ValueError, "missing or non-finite base scores"),
    ("duplicate", pl.exceptions.ComputeError, "1:1"),
])
def test_stage2_rejects_bad_base_scores(stage2, failure, error, message):
    cfg, model_dir, base = stage2
    path = base / "test_pred.parquet"
    scores = pl.read_parquet(path)
    match failure:
        case "missing_file":
            path.unlink()
        case "missing_row":
            scores.slice(1).write_parquet(path)
        case "wrong_key":
            scores.with_columns(pl.col("item_id") + 10000).write_parquet(path)
        case "nan":
            scores.with_columns(pl.lit(float("nan")).alias("score")).write_parquet(path)
        case "duplicate":
            pl.concat([scores.head(1), scores.head(1), scores.slice(2)]).write_parquet(path)
    with pytest.raises(error, match=message):
        predict_split(model_dir, "test", cfg.data)


@pytest.mark.parametrize("expected_init_from", ["E-wrong-base", None])
def test_stage2_rejects_predict_config_that_disagrees_with_model(stage2, expected_init_from):
    cfg, model_dir, _ = stage2
    with pytest.raises(ValueError, match="expected cv.init_from"):
        predict_split(model_dir, "test", cfg.data, expected_init_from=expected_init_from)


def test_stage2_cli_writes_combined_scores_for_downstream_blends(stage2, work, monkeypatch):
    cfg, model_dir, _ = stage2
    table = load_table("test", cfg.data)
    monkeypatch.setenv("AVITO_DATA_DIR", str(work))
    table.keys.with_columns(pl.lit(0.).alias("score")).write_parquet(work / "sample_submission.parquet")
    config = work / "config.py"
    config.write_text("\n".join(f"{key} = {cfg[key].to_dict()!r}" for key in ("experiment", "cv", "data")))

    subprocess.run([sys.executable, str(REPO_ROOT / "tools/predict.py"), str(config)], check=True)

    raw = pl.read_parquet(model_dir.parent / "test_pred.parquet")
    assert raw.select("feed_id", "item_id").equals(table.keys)
    expected = (load_model(model_dir).predict(table.X) - 4 * table.frame["f1"].to_numpy().astype(np.float64)
                + table.frame["item_id"].to_numpy() * 1e-9)
    np.testing.assert_allclose(raw["score"].to_numpy(), expected, atol=1e-14, rtol=0)


def test_stage2_oof_prediction_matches_training_oof_and_uses_aged_base(stage2, work):
    from avito_rank.predictors import predict_cv_oof

    cfg, model_dir, base = stage2
    oof = predict_cv_oof(model_dir, "val", cfg.data, cfg.cv, expected_init_from=cfg.cv.init_from)
    saved = pl.read_parquet(model_dir.parent / "val_pred.parquet")
    joined = saved.join(oof.rename({"score": "oof"}), on=["feed_id", "item_id"], validate="1:1")
    np.testing.assert_allclose(joined["score"].to_numpy(), joined["oof"].to_numpy(), atol=1e-5)

    # Custom pred_name substitutes the aged base score instead of val_pred.parquet.
    val_base = pl.read_parquet(base / "val_pred.parquet")
    val_base.with_columns(pl.col("score") + 5.0).write_parquet(base / "val_aged.parquet")
    aged = predict_cv_oof(model_dir, "val", cfg.data, cfg.cv, expected_init_from=cfg.cv.init_from,
                          pred_name="val_aged.parquet")
    diff = aged.join(oof.rename({"score": "orig"}), on=["feed_id", "item_id"], validate="1:1")
    np.testing.assert_allclose(diff["score"].to_numpy() - diff["orig"].to_numpy(), 5.0, atol=1e-5)
