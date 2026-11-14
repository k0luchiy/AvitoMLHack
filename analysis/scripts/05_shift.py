"""05 — train/val/test shift and adversarial validation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.src import plots
from analysis.src.common import load_config, load_features, psi, save_csv

EXCLUDE = {"feed_id", "timestamp", "user_id", "item_id", "target", "pos", "item_id__embedding_idx"}


def numeric_features(df: pl.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if c not in EXCLUDE and df.schema[c] in (pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32)
    ]


def adversarial(
    train: pl.DataFrame,
    other: pl.DataFrame,
    features: list[str],
    cfg: dict,
    name: str,
):
    rng = np.random.default_rng(cfg["seed"])
    n = min(100_000, train.height, other.height)
    tr = train.sample(n=n, seed=cfg["seed"], shuffle=True)
    ot = other.sample(n=n, seed=cfg["seed"] + 1, shuffle=True)
    X = np.vstack(
        [
            tr.select(features).to_numpy().astype(np.float32),
            ot.select(features).to_numpy().astype(np.float32),
        ]
    )
    y = np.r_[np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=0.3, random_state=cfg["seed"], stratify=y
    )
    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=cfg["seed"],
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(X_tr, y_tr)
    auc = roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])
    imp = (
        pl.DataFrame(
            {
                "feature": features,
                "gain": model.booster_.feature_importance(importance_type="gain"),
                "split": model.booster_.feature_importance(importance_type="split"),
            }
        )
        .sort("gain", descending=True)
    )
    save_csv(imp.head(30), cfg, f"adversarial_importance_{name}.csv")
    return auc, imp


def main() -> None:
    plots.setup_style()
    cfg = load_config()

    train = load_features(cfg, "train", n_files=10)
    val = load_features(cfg, "val")
    test = load_features(cfg, "test")
    features = [c for c in numeric_features(val) if c in train.columns and c in test.columns]
    print(f"shift features: {len(features)}")

    rows = []
    for c in features:
        tr = train[c].to_numpy().astype(float)
        va = val[c].to_numpy().astype(float)
        te = test[c].to_numpy().astype(float)
        tr = tr[np.isfinite(tr)]
        va = va[np.isfinite(va)]
        te = te[np.isfinite(te)]
        if len(tr) == 0 or len(va) == 0:
            continue
        ks_tv = stats.ks_2samp(tr, va)
        ks_vt = stats.ks_2samp(va, te)
        rows.append(
            {
                "feature": c,
                "ks_train_val": float(ks_tv.statistic),
                "ks_train_val_p": float(ks_tv.pvalue),
                "ks_val_test": float(ks_vt.statistic),
                "ks_val_test_p": float(ks_vt.pvalue),
                "psi_train_val": psi(tr, va),
                "psi_val_test": psi(va, te),
                "mean_train": float(tr.mean()),
                "mean_val": float(va.mean()),
                "mean_test": float(te.mean()),
            }
        )
    shift = pl.DataFrame(rows).sort("ks_train_val", descending=True)
    save_csv(shift, cfg, "shift_ks.csv")

    auc_tv, imp_tv = adversarial(train, val, features, cfg, "train_val")
    auc_vt, imp_vt = adversarial(val, test, features, cfg, "val_test")
    save_csv(
        pl.DataFrame(
            [
                {"comparison": "train_vs_val", "auc": auc_tv},
                {"comparison": "val_vs_test", "auc": auc_vt},
            ]
        ),
        cfg,
        "adversarial_auc.csv",
    )

    top = shift.head(20)
    plots.bar(
        top["feature"].to_list(),
        (top["ks_train_val"] * 100).to_list(),
        cfg,
        "21_shift_ks_train_val.png",
        "Top-20 features by KS distance: train vs val",
        "feature",
        "KS statistic, %",
        horizontal=True,
        figsize=(9, 6),
        color=plots.PALETTE[2],
    )
    plots.bar(
        imp_tv.head(20)["feature"].to_list(),
        imp_tv.head(20)["gain"].to_list(),
        cfg,
        "22_adversarial_importance.png",
        "Adversarial validation: features separating train from val",
        "feature",
        "gain",
        horizontal=True,
        figsize=(9, 6),
        color=plots.PALETTE[4],
    )

    # Distribution overlays for the top-4 shifted features.
    top4 = shift.head(4)["feature"].to_list()
    fig, axes = plots.plt.subplots(2, 2, figsize=(12, 7))
    for ax, c in zip(axes.ravel(), top4):
        for label, df in (("train", train), ("val", val), ("test", test)):
            v = df[c].to_numpy().astype(float)
            v = v[np.isfinite(v)]
            ax.hist(v, bins=50, density=True, alpha=0.4, label=label,
                    color=plots.SPLIT_COLORS[label])
        ax.set_title(c)
        ax.set_ylabel("density")
        ax.legend()
    plots.save(fig, cfg, "23_shift_distributions.png")

    print("\nTop shift:")
    print(shift.head(15))
    print(f"\nadversarial AUC train/val: {auc_tv:.4f}; val/test: {auc_vt:.4f}")


if __name__ == "__main__":
    main()
