from avito_rank.tracking.mlflow_logger import final_metrics, params_for, run_uid, server_alive, step_metrics, tags_for

CFG = {
    "experiment": {"id": "E-1-x", "hypothesis": "h", "owner": "me", "seed": 7, "baseline": ""},
    "data": {"feature_version": "v1", "train_files": 40, "feature_blocks": ["a", "b"]},
    "model": {"type": "lgbm_ranker", "num_boost_round": 3000, "params": {"learning_rate": 0.05, "num_leaves": 63}},
}
RESULTS = {
    "experiment": "E-1-x", "started": "2026-11-13T00:00:00", "best_step": 100, "n_features": 10,
    "train_time_sec": 5, "train": {"feeds": 3, "rows": 30},
    "val": {"ndcg": 0.36, "ndcg_at_10": 0.23, "ndcg_at_30": 0.30},
    "slices": {"feed_size": {"5-20": {"ndcg": 0.5, "feeds": 10}}},
}


def test_required_params_and_tags_from_docs():
    params = params_for(CFG)
    assert {k: params[k] for k in ["model", "learning_rate", "depth", "iterations", "seed", "feature_set"]} == {
        "model": "lgbm_ranker", "learning_rate": 0.05, "depth": 63, "iterations": 3000, "seed": 7, "feature_set": "v1"}
    assert params["data.feature_blocks"] == '["a", "b"]'
    tags = tags_for(CFG, {"commit": "abc", "branch": "b", "dirty": False}, run_uid(RESULTS))
    assert tags["run_uid"] == "E-1-x@2026-11-13T00:00:00" and tags["smoke"] == "false"
    assert {"experiment_id", "hypothesis_id", "owner", "git_commit", "git_branch", "dataset_version", "cluster_job_id"} <= tags.keys()


def test_curve_and_final_metrics_do_not_collide():
    final = final_metrics(RESULTS)
    curve = step_metrics(RESULTS["val"])
    assert final["val_ndcg"] == 0.36 and final["slice.feed_size.5-20"] == 0.5
    assert not final.keys() & curve.keys()


def test_unreachable_server_is_detected_fast():
    assert server_alive("http://127.0.0.1:9", timeout=1) is False
    assert server_alive("file:///tmp/mlruns") is True
