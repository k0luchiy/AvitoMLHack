"""MLflow logging, shared by the live hook and the backfill tool (tools/mlflow_sync.py).

The source of truth is the run directory ($AVITO_WORK_DIR/runs/<id>/): config.json,
results.json, history.jsonl, train.log, model/. MLflow is a mirror of it, so any run
made while the server was down or absent can be uploaded later with identical content.

Conventions follow docs/mlflow.md: experiment "avito-mlcup2026" (MLFLOW_EXPERIMENT_NAME),
run name <experiment id>-<commit7>, required tags/params/metrics. A successful upload
writes <run dir>/mlflow.json; a run is identified on the server by tag `run_uid`.
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from loguru import logger

DEFAULT_EXPERIMENT = "avito-mlcup2026"
DATASET_VERSION = "avito-mlcup-2026-2026-10-28"
ARTIFACTS = ["config.json", "results.json", "history.jsonl", "train.log", "feature_importance.json"]


def tracking_uri() -> str | None:
    return os.environ.get("MLFLOW_TRACKING_URI") or None


def server_alive(uri: str, timeout: float = 5.0) -> bool:
    """Fast reachability check, so a dead server costs seconds, not the client's long retry loop."""
    if not uri.startswith(("http://", "https://")):
        return True  # local stores (file:, sqlite:) need no server
    try:
        with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        logger.warning(f"MLflow server {uri} is not reachable: {error}")
        return False


def get_mlflow():
    """mlflow module, or None when tracking is not configured, not installed or unreachable."""
    uri = tracking_uri()
    if not uri:
        return None
    try:
        import mlflow
    except ImportError:
        logger.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed: uv sync --extra mlflow")
        return None
    if not server_alive(uri):
        return None
    mlflow.set_tracking_uri(uri)
    return mlflow


def run_uid(results: dict) -> str:
    return f"{results['experiment']}@{results['started']}"


def _flatten(prefix: str, value, out: dict) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else key, item, out)
    else:
        out[prefix] = value if isinstance(value, (int, float, str, bool)) or value is None else json.dumps(value)


def params_for(cfg: dict) -> dict:
    neural = cfg.get("nn")
    model = cfg["model"] if neural is None else {
        "type": neural.get("arch", "decoder"),
        "params": {"learning_rate": neural.get("lr"), "depth": neural.get("layers")},
        "epochs": neural.get("max_steps"),
    }
    params = model.get("params", {})
    out = {
        # names required by docs/mlflow.md (mapped from the model's own parameter names)
        "model": model["type"],
        "learning_rate": params.get("learning_rate"),
        "depth": params.get("num_leaves", params.get("depth")),
        "iterations": model.get("num_boost_round", model.get("epochs")),
        "seed": cfg["experiment"].get("seed", 0),
        "feature_set": cfg["data"]["feature_version"],
    }
    if neural is None:
        _flatten("model", {k: v for k, v in model.items() if k != "type"}, out)
    else:
        _flatten("nn", neural, out)
    _flatten("data", cfg["data"], out)
    return {k: ("" if v is None else v) for k, v in out.items()}


def tags_for(cfg: dict, git: dict, uid: str) -> dict:
    exp = cfg["experiment"]
    return {
        "experiment_id": exp["id"], "hypothesis_id": exp.get("hypothesis") or "", "owner": exp.get("owner") or "",
        "git_commit": git["commit"], "git_branch": git["branch"], "git_dirty": str(git["dirty"]).lower(),
        "dataset_version": DATASET_VERSION, "feature_version": cfg["data"]["feature_version"],
        "cluster_job_id": os.environ.get("SLURM_JOB_ID", ""), "run_uid": uid,
        "baseline": exp.get("baseline") or "", "smoke": str(exp["id"].endswith("__smoke")).lower(),
        "mlflow.note.content": f"{exp.get('hypothesis') or ''}: see HYPOTHESES.md",
    }


def step_metrics(metrics: dict) -> dict:
    """Learning curve. Kept apart from final val_* metrics: MLflow shows the value of the
    highest step as "the" metric, which would hide the best (selected) step."""
    return {f"eval/{k}": v for k, v in metrics.items()}


def final_metrics(results: dict) -> dict:
    """Metrics of the selected (best) step; names required by docs/mlflow.md."""
    out = {f"val_{k}": v for k, v in results["val"].items()}
    out.update({
        "train_time_sec": results["train_time_sec"], "best_step": results["best_step"],
        "n_features": results["n_features"], "train_feeds": results["train"].get("feeds", 0),
        "train_rows": results["train"].get("rows", 0),
    })
    if "vs_baseline" in results:
        b = results["vs_baseline"]
        out.update({"delta_vs_baseline": b["delta"], "delta_ci95_low": b["ci95"][0], "delta_ci95_high": b["ci95"][1]})
    for name, groups in results.get("slices", {}).items():
        for bucket, value in groups.items():
            out[f"slice.{name}.{bucket}"] = value["ndcg"]
    return out


def start(mlflow, cfg: dict, git: dict, uid: str):
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT))
    run = mlflow.start_run(run_name=f"{cfg['experiment']['id']}-{git['commit'][:7]}")
    mlflow.set_tags(tags_for(cfg, git, uid))
    mlflow.log_params(params_for(cfg))
    return run


def finish(mlflow, run_dir: Path, results: dict, readme: Path | None) -> dict:
    """Log final metrics and artifacts of a finished run, close it, record mlflow.json."""
    mlflow.log_metrics(final_metrics(results))
    for name in ARTIFACTS:
        if (run_dir / name).exists():
            mlflow.log_artifact(str(run_dir / name))
    if readme is not None and readme.exists():
        mlflow.log_artifact(str(readme), artifact_path="experiment")
    if (run_dir / "model").exists():
        mlflow.log_artifacts(str(run_dir / "model"), artifact_path="model")
    lock = Path(__file__).resolve().parents[3] / "uv.lock"
    if lock.exists():
        mlflow.log_artifact(str(lock))
    run = mlflow.active_run()
    record = {"tracking_uri": tracking_uri(), "run_id": run.info.run_id, "experiment_id": run.info.experiment_id,
              "run_uid": run_uid(results)}
    mlflow.end_run()
    (run_dir / "mlflow.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def is_synced(mlflow, run_dir: Path) -> bool:
    """True if this run already exists on the current server (checked by run_uid, not only locally)."""
    results = json.loads((run_dir / "results.json").read_text())
    experiment = mlflow.get_experiment_by_name(os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT))
    if experiment is None:
        return False
    found = mlflow.search_runs([experiment.experiment_id], filter_string=f"tags.run_uid = '{run_uid(results)}' and attributes.status = 'FINISHED'",
                               max_results=1, output_format="list")
    return bool(found)


def backfill(mlflow, run_dir: Path, readme: Path | None = None) -> dict:
    """Upload a finished run directory: params/tags from config.json, per-step metrics from history.jsonl."""
    cfg = json.loads((run_dir / "config.json").read_text())
    results = json.loads((run_dir / "results.json").read_text())
    start(mlflow, cfg, results["git"], run_uid(results))
    try:
        history = run_dir / "history.jsonl"
        if history.exists():
            for line in history.read_text().splitlines():
                row = json.loads(line)
                step = row.pop("step")
                mlflow.log_metrics(step_metrics(row), step=step)
        mlflow.set_tag("backfilled", "true")
        return finish(mlflow, run_dir, results, readme)
    except Exception:
        mlflow.end_run(status="FAILED")
        raise
