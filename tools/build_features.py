"""Build the per-candidate feature cache for a split.

    python tools/build_features.py --split val --version v1
    python tools/build_features.py --split train --version v1 --max-files 40 --workers 14
    python tools/build_features.py --split train --version v3 --max-files 40 --history-cap 100

Blocks default to the list in configs/_base_/data.py. A version is immutable:
changing blocks, block code or history_cap means a new version name.
"""
import argparse
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from avito_rank.core.config import load_config  # noqa: E402
from avito_rank.core.paths import REPO_ROOT  # noqa: E402
from avito_rank.features import build_features  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["train", "val", "test"])
    parser.add_argument("--version", default=None, help="feature version (default: from configs/_base_/data.py)")
    parser.add_argument("--blocks", default=None, help="comma-separated block names")
    parser.add_argument("--max-files", type=int, default=0, help="train: number of shards (0 = all)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--history-cap", type=int, default=None,
                        help="newest history events used by all blocks (None = full history)")
    args = parser.parse_args()

    base = load_config(REPO_ROOT / "configs" / "_base_" / "data.py").data
    version = args.version or base.feature_version
    blocks = args.blocks.split(",") if args.blocks else list(base.feature_blocks)
    out = build_features(args.split, version, blocks, args.max_files, args.workers, args.history_cap)
    print(out)


if __name__ == "__main__":
    main()
