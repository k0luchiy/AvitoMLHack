"""Compare complete validation predictions, including aged and size-weighted metrics."""
import argparse
import json

import polars as pl

from avito_rank.core.config import load_config
from avito_rank.core.paths import run_dir
from avito_rank.loaders.reader import scan_split
from avito_rank.metrics.residual_evaluation import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--reference')
    args = parser.parse_args()
    raw = load_config(args.config)
    if not raw.get("validation"):
        parser.error("config has no validation section")
    cfg = raw.validation
    if args.candidate not in cfg.candidate_runs:
        parser.error('candidate not in configured candidate_runs')
    reference = args.reference or cfg.baseline_run
    if reference not in [cfg.baseline_run, *cfg.candidate_runs]:
        parser.error('reference not in configured runs')
    target = scan_split('val').select('feed_id', 'user_id', 'item_id', 'target').explode('item_id', 'target').collect()
    def read(run, filename):
        return pl.read_parquet(run_dir(run) / filename)
    predictions = {'baseline': read(reference, 'val_pred.parquet'), 'candidate': read(args.candidate, 'val_pred.parquet'), 'baseline_aged': read(reference, cfg.aged_pred_name), 'candidate_aged': read(args.candidate, cfg.aged_pred_name)}
    result = evaluate(target, predictions, cfg.public_feed_counts, cfg.bootstrap_samples, cfg.seed, cfg.min_delta)
    if reference != cfg.baseline_run:
        result.pop('gate_passed')
    print(json.dumps({'candidate': args.candidate, 'reference': reference, 'metrics': result}, indent=2))


if __name__ == '__main__':
    main()
