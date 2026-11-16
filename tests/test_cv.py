import numpy as np
import polars as pl
import pytest

from avito_rank.core.config import Config
from avito_rank.features.tabular import load_table
from avito_rank.models import load_model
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
    results = train(cv_config(work))
    run = work / "runs" / "E-test-cv"
    pred = pl.read_parquet(run / "val_pred.parquet")
    assert pred.height == 80 * 12 and pred["score"].is_not_null().all()
    assert results["train"]["folds"] == 3 and results["best_step"] in (10, 20, 30, 40)
    assert results["val"]["ndcg"] > 0.6  # f1 is informative
    model = load_model(run / "model")
    assert type(model).__name__ == "FoldEnsemble" and len(model.models) == 3
    X = load_table("val", {"feature_version": "t", "context": False}).X
    assert model.predict(X).shape == (80 * 12,)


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
