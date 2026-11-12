"""Check a submission file against sample_submission.parquet before uploading.

    python tools/validate_submission.py path/to/submission.parquet
"""
import argparse
from pathlib import Path

from avito_rank.predictors import validate_submission


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--sample", type=Path, default=None)
    args = parser.parse_args()
    print("OK", validate_submission(args.path, args.sample))


if __name__ == "__main__":
    main()
