_base_ = ["../E-20261201-solo-ft-2win/config.py"]

experiment = dict(
    id="E-20261203-solo-2win-resume",
    hypothesis="H-080",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261130-solo-finetune-v2",
)

# The original 2-window run was cancelled externally at 30k while still improving
# (0.38942 -> 0.38957 -> 0.38996). Continue from step_000030000.pt with a 60k cosine schedule.
checkpoint = dict(
    resume_from="E-20261201-solo-ft-2win",
    save_every=10000, keep_last=2, save_best=True,
)

# init_weights comes from the finetune base; resume_from already carries the weights.
nn = dict(max_steps=60000, eval_every=10000, init_weights=None)
