"""Export frozen HistorySASRec features (`seq_sasrec_v1`) for GBDT (`extra_feature_versions`).

    uv run --extra nn python tools/export_sasrec_features.py --model-dir ../work/seq/sasrec_v1 --version seq_sasrec_v1
"""
import argparse
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from avito_rank.core.paths import work_dir  # noqa: E402
from avito_rank.seq.export import export_sasrec_features  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--version", default="seq_sasrec_v1")
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--train-files", type=int, default=170)
    parser.add_argument("--train-from", default="2026-09-17")
    parser.add_argument("--batch-feeds", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    model_dir = args.model_dir or (work_dir() / "seq" / "sasrec_v1")
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    out = export_sasrec_features(
        model_dir,
        version=args.version,
        splits=splits,
        train_files=args.train_files,
        train_from=args.train_from,
        batch_feeds=args.batch_feeds,
        device=args.device,
        amp=not args.no_amp,
    )
    print(out)


if __name__ == "__main__":
    main()
