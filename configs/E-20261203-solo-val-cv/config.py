_base_ = ["../E-20261202-solo-ft-fast256/config.py"]

experiment = dict(
    id="E-20261203-solo-val-cv",
    hypothesis="H-085",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261202-solo-ft-fast256",
)

# H-085: gentle 5-fold OOF finetune of the trained fast256 Solo on val.
# 2 epochs x ~11.5k feeds at B=64 = ~360 steps per fold; EMA and the aging-aware
# dropouts protect against the fresher val item_stats. `max_steps`/`eval_every` from the
# fast256 base are unused in the CV path, only `val_cv_*` matters.
# `val_cv_seed=0` reproduces the Stage2 `user_folds` split (cv.seed=0), so NN OOF and
# stage2-all-diverse OOF are row-for-row comparable.
nn = dict(
    init_weights="E-20261202-solo-ft-fast256",
    val_cv_folds=5,
    val_cv_seed=0,
    val_cv_epochs=2,
    batch_feeds=64,
    eval_batch_feeds=128,
    lr=2e-5,
    backbone_lr_mult=0.5,
    weight_decay=0.05,
    ema=0.99,
    warmup=50,
    empty_hist_prob=0.0,
    hist_event_dropout=0.0,
    cf_dropout=0.35,
    it_dropout=0.20,
)
