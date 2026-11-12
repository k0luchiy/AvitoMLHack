"""Train one experiment.

    python tools/train.py configs/E-20261113-lgb-hist-v1/config.py
    python tools/train.py configs/E-.../config.py --set data.train_files=4 model.num_boost_round=200 overwrite=true

--set overrides are for smoke tests only: a result you keep must come from the
config file as committed (change the file or create a new experiment).
"""
import argparse

from avito_rank.core.config import load_config
from avito_rank.training import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.set:  # overridden runs are smoke tests: separate run dir, README untouched
        cfg.experiment.id = f"{cfg.experiment.id}__smoke"
        cfg.update_readme = False
        cfg.overwrite = True
    train(cfg)


if __name__ == "__main__":
    main()
