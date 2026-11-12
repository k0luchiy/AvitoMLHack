import json
from pathlib import Path

from loguru import logger

from ..core.registry import HOOKS
from ..tracking.mlflow_logger import finish, get_mlflow, start, step_metrics, tracking_uri
from .base import Hook


@HOOKS.register("logger")
class LoggerHook(Hook):
    """Prints every evaluation and appends it to <run_dir>/history.jsonl."""

    priority = 10

    def before_run(self, runner):
        self.path = runner.run_dir / "history.jsonl"
        self.path.write_text("")

    def after_eval(self, runner, step, metrics):
        best = runner.best
        logger.info(f"step {step}: " + " ".join(f"{k}={v:.5f}" for k, v in metrics.items())
                    + f" | best {best['metric']:.5f}@{best['step']}")
        with self.path.open("a") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")


@HOOKS.register("early_stopping")
class EarlyStoppingHook(Hook):
    """Stops when the monitored val metric has not improved for `patience` evaluations."""

    priority = 20

    def __init__(self, patience: int = 5):
        self.patience = patience

    def after_eval(self, runner, step, metrics):
        if runner.evals_since_best >= self.patience:
            logger.info(f"early stopping at step {step}, best step {runner.best['step']}")
            runner.should_stop = True


@HOOKS.register("mlflow")
class MLflowHook(Hook):
    """Mirrors the run to MLflow when MLFLOW_TRACKING_URI is set; otherwise does nothing.
    Server problems never stop training: the run stays in $AVITO_WORK_DIR/runs and
    tools/mlflow_sync.py uploads it later with the same content."""

    priority = 90

    def before_run(self, runner):
        self.mlflow = get_mlflow()
        if self.mlflow is None:
            return
        try:
            start(self.mlflow, runner.cfg.to_dict(), runner.git, f"{runner.cfg.experiment.id}@{runner.started_at}")
            logger.info(f"MLflow: logging to {tracking_uri()}")
        except Exception as error:  # noqa: BLE001 - tracking must never break training
            self._disable(error)

    def after_eval(self, runner, step, metrics):
        if self.mlflow is None:
            return
        try:
            self.mlflow.log_metrics(step_metrics(metrics), step=step)
        except Exception as error:  # noqa: BLE001
            self._disable(error)

    def after_run(self, runner, results):
        if self.mlflow is None:
            return
        try:
            readme = Path(runner.cfg._path).parent / "README.md" if runner.cfg.get("update_readme", True) else None
            results["mlflow"] = finish(self.mlflow, runner.run_dir, results, readme)
            logger.info(f"MLflow run {results['mlflow']['run_id']}")
        except Exception as error:  # noqa: BLE001
            self._disable(error)

    def _disable(self, error: Exception):
        logger.warning(f"MLflow unavailable ({error}); run kept locally, upload later: tools/mlflow_sync.py")
        try:
            self.mlflow.end_run(status="FAILED")
        except Exception:  # noqa: BLE001
            pass
        self.mlflow = None
