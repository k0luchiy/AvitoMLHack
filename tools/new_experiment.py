"""Create configs/E-<YYYYMMDD>-<slug>/ with README.md and config.py from the template.

    python tools/new_experiment.py lgb-item-stats --owner k0luchiy --base E-20261113-lgb-hist-v1
"""
import argparse
from datetime import date

from avito_rank.core.paths import REPO_ROOT

TEMPLATE = REPO_ROOT / "configs" / "_template_"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("slug", help="short-kebab-case name")
    parser.add_argument("--owner", default="nickname")
    parser.add_argument("--base", default=None, help="parent experiment to inherit config from and compare with")
    args = parser.parse_args()

    exp_id = f"E-{date.today():%Y%m%d}-{args.slug}"
    folder = REPO_ROOT / "configs" / exp_id
    if folder.exists():
        raise SystemExit(f"{folder} already exists")
    folder.mkdir()
    values = {"{{id}}": exp_id, "{{owner}}": args.owner, "{{date}}": f"{date.today():%Y-%m-%d}",
              "{{base}}": args.base or "", "{{base_config}}": f"../{args.base}/config.py" if args.base else "../_base_/lgbm.py"}
    for name in ("README.md", "config.py"):
        text = (TEMPLATE / name).read_text()
        for key, value in values.items():
            text = text.replace(key, value)
        (folder / name).write_text(text)
    print(folder)


if __name__ == "__main__":
    main()
