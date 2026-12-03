import json
import os
from pathlib import Path
import subprocess
import sys

import polars as pl
import pytest
from avito_rank.metrics.residual_evaluation import evaluate


def test_full_coverage_and_equal_feeds():
    rows = [(feed, 100 + feed, i, int(i == 0)) for feed, size in enumerate([5, 21, 51, 101]) for i in range(size)]
    target = pl.DataFrame(rows, schema=['feed_id', 'user_id', 'item_id', 'target'], orient='row')
    pred = target.select('feed_id', 'item_id', pl.col('target').cast(pl.Float64).alias('score'))
    inputs = dict.fromkeys(['baseline', 'candidate', 'baseline_aged', 'candidate_aged'], pred)
    result = evaluate(target, inputs, [1, 1, 1, 1], samples=20)
    assert result['delta'] == 0 and result['candidate'] == 1
    assert not result['gate_passed']
    inputs['candidate'] = pred.slice(1)
    with pytest.raises(ValueError, match='missing keys'):
        evaluate(target, inputs, [1, 1, 1, 1], samples=20)


def test_weighted_delta_and_ordinal_recall_match_runner():
    from avito_rank.metrics.ndcg import ndcg_per_feed
    from avito_rank.training.runner import _slices

    rows = []
    for feed, size in enumerate([5, 21, 51, 101]):
        # Deliberately reverse item keys, so item sorting changes ordinal ties.
        for pos in range(size):
            rows.append((feed, feed + 100, size - pos, int(pos == 29 if feed == 3 else pos == 0)))
    target = pl.DataFrame(
        rows, schema=["feed_id", "user_id", "item_id", "target"], orient="row"
    )
    baseline = target.select(
        "feed_id", "item_id", pl.lit(0.0).alias("score")
    )
    candidate = target.select(
        "feed_id", "item_id",
        pl.when(pl.col("feed_id") == 3).then(pl.col("target")).otherwise(0.0)
        .cast(pl.Float64).alias("score")
    )
    predictions = {
        "baseline": baseline, "candidate": candidate,
        "baseline_aged": baseline, "candidate_aged": candidate,
    }
    result = evaluate(target, predictions, [1, 1, 1, 10], samples=50)
    assert result["reweighted_delta"] > result["delta"] > 0
    assert result["long_recall_baseline"] == 1.0
    frame = target
    scores = baseline["score"].to_numpy()
    feeds, ndcg = ndcg_per_feed(frame["feed_id"].to_numpy(), scores, frame["target"].to_numpy())
    slices = _slices(frame, ndcg, feeds, scores)
    assert result["long_recall_baseline"] == slices["feed_size"]["101-300"]["recall30"]
    bad = candidate.with_columns(
        pl.when(pl.int_range(pl.len()) == 0).then(999999)
        .otherwise(pl.col("item_id")).alias("item_id")
    )
    predictions["candidate"] = bad
    with pytest.raises(ValueError, match="coverage"):
        evaluate(target, predictions, [1, 1, 1, 1], samples=20)


def test_gate_ignores_reweighted_and_requires_positive_aged():
    rows = [(feed, 100 + feed, i, int(i == 0)) for feed, size in enumerate([5, 21, 51, 101]) for i in range(size)]
    target = pl.DataFrame(rows, schema=["feed_id", "user_id", "item_id", "target"], orient="row")
    good = target.select("feed_id", "item_id", pl.col("target").cast(pl.Float64).alias("score"))
    bad = target.select("feed_id", "item_id", (1 - pl.col("target")).cast(pl.Float64).alias("score"))
    # Reweighted delta can be negative even when full delta, CI, aged, and long recall pass, or aged can fail alone.
    inputs = {
        "baseline": bad,
        "candidate": good,
        "baseline_aged": good,
        "candidate_aged": bad,
    }
    res_fail_aged = evaluate(target, inputs, [1, 1, 1, 1], samples=30)
    assert res_fail_aged["delta"] > 0.002 and res_fail_aged["ci95_user_bootstrap"][0] > 0
    assert res_fail_aged["aged_delta"] < 0 and not res_fail_aged["gate_passed"]

    # Feed 0 (short) worsens while feeds 1..3 improve; sharing user_id=100 keeps every user's net delta positive.
    target_mixed = target.with_columns(
        pl.when(pl.col("feed_id") == 1).then(100).otherwise(pl.col("user_id")).alias("user_id")
    )
    mixed_cand = target_mixed.select(
        "feed_id", "item_id",
        pl.when(pl.col("feed_id") == 0)
        .then(pl.when(pl.col("item_id") == 1).then(1.0).when(pl.col("target") == 1).then(0.5).otherwise(0.0))
        .otherwise(pl.col("target").cast(pl.Float64))
        .alias("score"),
    )
    mixed_base = target_mixed.select(
        "feed_id", "item_id",
        pl.when(pl.col("feed_id") == 0).then(pl.col("target")).otherwise(1 - pl.col("target")).cast(pl.Float64).alias("score"),
    )
    inputs_mixed = {
        "baseline": mixed_base,
        "candidate": mixed_cand,
        "baseline_aged": mixed_base,
        "candidate_aged": mixed_cand,
    }
    res_mixed = evaluate(target_mixed, inputs_mixed, [1000, 1, 1, 1], samples=30)
    assert res_mixed["reweighted_delta"] < 0 and res_mixed["gate_passed"]


def test_residual_guards_block_train_and_predict(tmp_path):
    from avito_rank.core.config import Config
    from avito_rank.training import train

    cfg = Config({"experiment": {"id": "E-test-residual"}, "residual": {"solo_run": "s"}})
    with pytest.raises(NotImplementedError, match="residual"):
        train(cfg)

    cfg_path = tmp_path / "config.py"
    cfg_path.write_text("experiment = dict(id='E-test-residual')\nresidual = dict(solo_run='s')\n")
    repo = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, str(repo / "tools" / "predict.py"), str(cfg_path)],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(repo / "src")},
    )
    assert res.returncode == 2 and "residual" in res.stderr


def test_evaluate_residual_cli(tmp_path):
    impressions = tmp_path / "data" / "val" / "impressions"
    impressions.mkdir(parents=True)
    feeds = [
        {
            "feed_id": feed,
            "user_id": 100 + feed,
            "item_id": list(range(size)),
            "target": [1 if i == 0 else 0 for i in range(size)],
        }
        for feed, size in enumerate([5, 21, 51, 101])
    ]
    pl.DataFrame(feeds).write_parquet(impressions / "part-000.parquet")

    work = tmp_path / "work"
    for run, good in [("base_run", False), ("cand_a", True), ("cand_b", True)]:
        rdir = work / "runs" / run
        rdir.mkdir(parents=True)
        rows = [
            (f["feed_id"], item, float(t if good else 1 - t))
            for f in feeds
            for item, t in zip(f["item_id"], f["target"])
        ]
        df = pl.DataFrame(rows, schema=["feed_id", "item_id", "score"], orient="row")
        df.write_parquet(rdir / "val_pred.parquet")
        df.write_parquet(rdir / "val_aged.parquet")

    val_cfg = tmp_path / "validation.py"
    val_cfg.write_text(
        "validation = dict(\n"
        "    baseline_run='base_run',\n"
        "    candidate_runs=['cand_a', 'cand_b'],\n"
        "    public_feed_counts=[1, 1, 1, 1],\n"
        "    aged_pred_name='val_aged.parquet',\n"
        "    min_delta=0.002,\n"
        "    bootstrap_samples=20,\n"
        "    seed=42,\n"
        ")\n"
    )
    bad_cfg = tmp_path / "bad.py"
    bad_cfg.write_text("experiment = dict(id='E-x')\n")

    repo = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "PYTHONPATH": str(repo / "src"),
        "AVITO_DATA_DIR": str(tmp_path / "data"),
        "AVITO_WORK_DIR": str(work),
    }
    cli = [sys.executable, str(repo / "tools" / "evaluate_residual.py")]

    ok = subprocess.run([*cli, str(val_cfg), "--candidate", "cand_a"], capture_output=True, text=True, env=env)
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert payload["reference"] == "base_run" and payload["metrics"]["gate_passed"] is True

    cmp_ref = subprocess.run(
        [*cli, str(val_cfg), "--candidate", "cand_b", "--reference", "cand_a"],
        capture_output=True, text=True, env=env,
    )
    assert cmp_ref.returncode == 0, cmp_ref.stderr
    assert "gate_passed" not in json.loads(cmp_ref.stdout)["metrics"]

    missing_val = subprocess.run([*cli, str(bad_cfg), "--candidate", "cand_a"], capture_output=True, text=True, env=env)
    assert missing_val.returncode == 2 and "validation" in missing_val.stderr

    bad_cand = subprocess.run([*cli, str(val_cfg), "--candidate", "unknown"], capture_output=True, text=True, env=env)
    assert bad_cand.returncode == 2 and "candidate" in bad_cand.stderr

    bad_ref = subprocess.run(
        [*cli, str(val_cfg), "--candidate", "cand_a", "--reference", "unknown"],
        capture_output=True, text=True, env=env,
    )
    assert bad_ref.returncode == 2 and "reference" in bad_ref.stderr
