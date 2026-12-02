_base_ = ["../E-20261202-dec-lam-fast128/config.py"]

experiment = dict(
    id="E-20261203-dec-lam-fast128-lr7",
    hypothesis="H-083",
    owner="k0luchiy",
    seed=42,
    baseline="E-20261129-decoupled-lambda-ndcg",
)

# Fast Decoupled-Lambda recalibration: the first fast attempt (lr=1e-3 at B=128) lost -0.0027;
# 7e-4 is closer to the working 5e-4 at B=32. Same 50k x 128 = 200k x 32 feeds.
checkpoint = dict(save_every=2500, keep_last=2, save_best=True)

nn = dict(
    lr=7e-4,
)
