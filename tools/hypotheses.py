"""Regenerate the table in HYPOTHESES.md from configs/E-*/README.md, or check consistency.

    uv run python tools/hypotheses.py          # rebuild the table (also done by tools/train.py)
    uv run python tools/hypotheses.py --check  # exit 1 on problems (stale table, unknown hypothesis, ...)

After a merge conflict inside the generated table, take either side and rerun this tool.
"""
import argparse
import sys

from avito_rank.core.paths import REPO_ROOT
from avito_rank.tracking.hypotheses import problems, update


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        found = problems(REPO_ROOT)
        for item in found:
            print(f"- {item}")
        sys.exit(1 if found else 0)
    print("HYPOTHESES.md updated" if update(REPO_ROOT) else "HYPOTHESES.md is up to date")
    found = problems(REPO_ROOT)
    for item in found:
        print(f"- {item}")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
