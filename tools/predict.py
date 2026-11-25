"""Score test with a trained experiment and write a validated submission.

    python tools/predict.py configs/E-20261113-lgb-hist-v1/config.py

Blend experiments (config key `blend`) combine the members' test_pred.parquet: run
tools/predict.py for every member first.
CV second-stage experiments (`cv.init_from`) also need the base experiment's
test_pred.parquet before they can score test.
    -> $AVITO_WORK_DIR/submissions/<experiment id>.parquet
       $AVITO_WORK_DIR/runs/<experiment id>/test_pred.parquet  (raw scores, for data.stack_from)

Rescoring val with changed data settings (H-025, e.g. statistics as stale as on test) needs --output,
so saved predictions and submissions are never overwritten:
    python tools/predict.py configs/E-.../config.py --split val --output val_aged.parquet \
        --set data.eval_item_stats_until=2026-09-15 'data.extra_feature_versions=["cf1-aged"]'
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
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="data overrides (needs --output)")
    args = parser.parse_args()
    if args.set and not args.output:
        parser.error("--set changes the scores: give --output so saved predictions are not overwritten")
    cfg = load_config(args.config, args.set)
    if cfg.get("blend"):  # members' {split}_pred.parquet (run tools/predict.py for each member first)
        scores = blend_scores(args.split, cfg.blend)
    elif cfg.get("nn"):  # neural ranker (training/nn.py) reads the raw split itself
        from avito_rank.training.nn import predict_nn
        scores = predict_nn(run_dir(cfg.experiment.id) / "model", args.split, cfg.nn.get("device", "cuda"))
    elif cfg.get("tabm"):  # tabular TabM ranker (training/tabm.py) reuses the feature table
        from avito_rank.training.tabm import predict_tabm
        scores = predict_tabm(run_dir(cfg.experiment.id) / "model", args.split, cfg.data)
    elif cfg.get("tournament"):  # pairwise top-N reranker (training/tournament.py)
        from avito_rank.training.tournament import predict_tournament
        scores = predict_tournament(run_dir(cfg.experiment.id) / "model", args.split, cfg.data)
    else:
        scores = predict_split(run_dir(cfg.experiment.id) / "model", args.split, cfg.data,
                               expected_init_from=(cfg.get("cv") or {}).get("init_from"))
    if args.split == "val":
        out = args.output or run_dir(cfg.experiment.id) / "val_pred_reloaded.parquet"
        scores.write_parquet(out)
    else:
        if args.set:
            scores.write_parquet(args.output)
            print(args.output)
            return
        out = args.output or work_dir() / "submissions" / f"{cfg.experiment.id}.parquet"
        scores.write_parquet(run_dir(cfg.experiment.id) / "test_pred.parquet")
        write_submission(scores, Path(out), seed=int(cfg.experiment.get("seed", 0)))
    print(out)


if __name__ == "__main__":
    main()
