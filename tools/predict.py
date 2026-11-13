"""Score test with a trained experiment and write a validated submission.

    python tools/predict.py configs/E-20261113-lgb-hist-v1/config.py

Blend experiments (config key `blend`) combine the members' test_pred.parquet: run
tools/predict.py for every member first.
    -> $AVITO_WORK_DIR/submissions/<experiment id>.parquet
       $AVITO_WORK_DIR/runs/<experiment id>/test_pred.parquet  (raw scores, for data.stack_from)
"""
import argparse
from pathlib import Path

from avito_rank.core.config import load_config
from avito_rank.core.paths import run_dir, work_dir
from avito_rank.predictors import predict_split, write_submission
from avito_rank.training.blend import blend_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.get("blend"):  # members' {split}_pred.parquet (run tools/predict.py for each member first)
        scores = blend_scores(args.split, cfg.blend)
    elif cfg.get("nn"):  # neural ranker (training/nn.py) reads the raw split itself
        from avito_rank.training.nn import predict_nn
        scores = predict_nn(run_dir(cfg.experiment.id) / "model", args.split, cfg.nn.get("device", "cuda"))
    else:
        scores = predict_split(run_dir(cfg.experiment.id) / "model", args.split, cfg.data)
    if args.split == "val":
        out = args.output or run_dir(cfg.experiment.id) / "val_pred_reloaded.parquet"
        scores.write_parquet(out)
    else:
        out = args.output or work_dir() / "submissions" / f"{cfg.experiment.id}.parquet"
        scores.write_parquet(run_dir(cfg.experiment.id) / "test_pred.parquet")
        write_submission(scores, Path(out), seed=int(cfg.experiment.get("seed", 0)))
    print(out)


if __name__ == "__main__":
    main()
