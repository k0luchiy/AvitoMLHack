"""Upload finished runs from $AVITO_WORK_DIR/runs to MLflow, e.g. runs made before the
server existed or while it was down. Runs already on the server (same run_uid,
status FINISHED) are skipped, so it is safe to run repeatedly.

    export MLFLOW_TRACKING_URI=https://mlflow.example.com   # + MLFLOW_TRACKING_USERNAME/PASSWORD if auth
    uv run python tools/mlflow_sync.py                      # all finished non-smoke runs
    uv run python tools/mlflow_sync.py E-20261113-lgb-hist-v1 --dry-run
"""
import argparse
import json

from avito_rank.core.paths import REPO_ROOT, work_dir
from avito_rank.tracking import backfill, get_mlflow, is_synced, tracking_uri


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="*", help="experiment ids (default: all runs)")
    parser.add_argument("--include-smoke", action="store_true", help="also upload <id>__smoke runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    mlflow = get_mlflow()
    if mlflow is None:
        raise SystemExit("MLflow unavailable: set MLFLOW_TRACKING_URI, check the server is up, uv sync --extra mlflow")
    runs_root = work_dir() / "runs"
    dirs = [runs_root / e for e in args.experiments] if args.experiments else sorted(p for p in runs_root.iterdir() if p.is_dir())

    for run_dir in dirs:
        name = run_dir.name
        if not (run_dir / "results.json").exists():
            print(f"skip   {name}: not finished (no results.json)")
            continue
        if name.endswith("__smoke") and not args.include_smoke:
            print(f"skip   {name}: smoke run")
            continue
        if is_synced(mlflow, run_dir):
            print(f"exists {name}")
            continue
        if args.dry_run:
            print(f"would upload {name}")
            continue
        readme = REPO_ROOT / "configs" / name.removesuffix("__smoke") / "README.md"
        record = backfill(mlflow, run_dir, readme if readme.exists() else None)
        results = json.loads((run_dir / "results.json").read_text())
        results["mlflow"] = record
        (run_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
        print(f"upload {name} -> run {record['run_id']} at {tracking_uri()}")


if __name__ == "__main__":
    main()
