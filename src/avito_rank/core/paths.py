"""Locations of data and generated artifacts. Nothing here lives in git.

AVITO_DATA_DIR  -> unpacked competition/ (train/, val/, test/, sample_submission.parquet)
AVITO_WORK_DIR  -> feature cache, runs, submissions

If a variable is unset, a sibling directory of the repository is used when it exists
(../competition and ../work), so a fresh clone next to the data works without setup.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve(env: str, sibling: str) -> Path:
    value = os.environ.get(env)
    if value:
        return Path(value).expanduser().resolve()
    candidate = REPO_ROOT.parent / sibling
    if candidate.exists():
        return candidate
    raise RuntimeError(f"Set {env}: neither the variable nor {candidate} exists")


def data_dir() -> Path:
    return _resolve("AVITO_DATA_DIR", "competition")


def work_dir() -> Path:
    value = os.environ.get("AVITO_WORK_DIR")
    path = Path(value).expanduser().resolve() if value else REPO_ROOT.parent / "work"
    path.mkdir(parents=True, exist_ok=True)
    return path


def feature_dir(version: str, split: str) -> Path:
    return work_dir() / "features" / version / split


def run_dir(experiment_id: str) -> Path:
    return work_dir() / "runs" / experiment_id
