_base_ = ["../E-20261203-decv2-w256-pre-screen/config.py"]

experiment = dict(
    id="E-20261203-decv2-pre",
    hypothesis="H-081",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261203-decv2-w256-pre-screen",
)

# Continue the winning width (256) from step_000025000.pt to 50k. resume_from loads the latest
# step checkpoint; EMA n_averaged and dataloader seed are preserved by PR #151.
checkpoint = dict(
    resume_from="E-20261203-decv2-w256-pre-screen",
    save_every=2500, keep_last=2, save_best=True,
)

nn = dict(max_steps=50000)
