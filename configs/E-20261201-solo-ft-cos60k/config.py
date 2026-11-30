_base_ = ["../E-20261130-solo-finetune-v2/config.py"]

experiment = dict(
    id="E-20261201-solo-ft-cos60k",
    hypothesis="H-078",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-solo-finetune-v2",
)

# Clean LR-schedule ablation: the only change is max_steps 200k -> 60k, so the cosine
# decays right after the observed 30k-50k optimum instead of long after it.
checkpoint = dict(save_every=5000, keep_last=2, save_best=True)

nn = dict(
    max_steps=60000,
    eval_every=10000,
)
