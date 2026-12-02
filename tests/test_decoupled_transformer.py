import json

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.core.config import Config  # noqa: E402
from avito_rank.loaders.embeddings import load_embeddings  # noqa: E402
from avito_rank.nn.decoupled import DecoupledTransformerRanker  # noqa: E402
from avito_rank.training import train  # noqa: E402
from avito_rank.training.nn import _COLLAB_PREFIXES, build_model, nn_config, predict_nn  # noqa: E402
from test_feed_graph import _permute_candidates, make_batch  # noqa: E402


_TABULAR_COLUMNS = ("it_n", "cf_sum", "cf_sum_dm", "cf_sum_rk")


def _make_disentangled(**kwargs):
    return DecoupledTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        pair_metrics=2, pair_proj_dim=8, pair_gates=2, disentangled_tabular=True,
        cf_dropout=0.0, it_dropout=0.0, gd1_dropout=0.0, **kwargs,
    )


def _make_tabular_batch(h=6):
    batch = make_batch(b=2, c=5, h=h, seed=19)
    generator = torch.Generator().manual_seed(42)
    batch["tabular"] = torch.rand(2, 5, len(_TABULAR_COLUMNS), generator=generator) * 8
    return batch


def _activate_collab(model):
    with torch.no_grad():
        generator = torch.Generator().manual_seed(57)
        model.tabular.output.weight.normal_(std=0.2, generator=generator)
        model.collab_head[-1].weight.normal_(std=0.2, generator=generator)


def test_decoupled_forward_backward_permutation_and_no_leakage():
    torch.manual_seed(42)
    batch = make_batch(b=2, c=5, h=6)
    batch["tabular"] = torch.randn(2, 5, 3) * 1e4
    batch["tabular"][0, 0, 0] = float("nan")
    batch["category"][0, 0] = -1
    model = DecoupledTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=2, cross_layers=2, set_layers=2,
        pair_metrics=3, pair_proj_dim=8, pair_gates=2,
        tabular_features=3, tabular_norm="log1p", collab_row_dropout=0.2, use_numeric_ple=True,
    )
    model.train()
    scores = model(batch)
    assert scores.shape == (2, 5) and torch.isfinite(scores).all()
    scores.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    model.eval()
    with torch.no_grad():
        base_scores = model(batch)
        perm = torch.tensor([4, 1, 0, 3, 2])
        perm_scores = model(_permute_candidates(batch, perm))
        torch.testing.assert_close(perm_scores[0], base_scores[0][perm], rtol=1e-5, atol=1e-5)

        # Interleaved history padding must not change valid predictions.
        slots = torch.tensor([0, 6, 1, 2, 7, 3, 4, 5, 8])
        padded_h = {k: v.clone() for k, v in batch.items()}
        for key in ("h_emb", "h_category", "h_type", "h_source", "h_missing", "h_pad"):
            extra = torch.ones((2, 3, *batch[key].shape[2:]), dtype=batch[key].dtype) if key == "h_pad" else torch.zeros(
                (2, 3, *batch[key].shape[2:]), dtype=batch[key].dtype
            )
            padded_h[key] = torch.cat([batch[key], extra], dim=1)[:, slots]
        torch.testing.assert_close(model(padded_h), base_scores, rtol=1e-5, atol=1e-5)

        # HistoryEncoder outputs cannot depend on candidates C.
        enc_outputs = []
        handle = model.encoder[-1].register_forward_hook(lambda _m, _in, out_t: enc_outputs.append(out_t.clone()))
        try:
            model(batch)
            changed = {k: v.clone() for k, v in batch.items()}
            changed["c_emb"].normal_()
            changed["floats"].fill_(123.0)
            model(changed)
        finally:
            handle.remove()
        torch.testing.assert_close(enc_outputs[0], enc_outputs[1], rtol=1e-5, atol=1e-5)


def test_decoupled_handles_empty_history_and_missing_embeddings():
    model = DecoupledTransformerRanker(width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1)
    for h_len in (0, 4):
        batch = make_batch(b=2, c=4, h=max(h_len, 1))
        if h_len == 0:
            batch = {k: v[:, :0] if k.startswith("h_") else v for k, v in batch.items()}
        else:
            batch["h_pad"].fill_(True)
            batch["c_missing"].fill_(1)
        out = model(batch)
        assert out.shape == (2, 4) and torch.isfinite(out).all()
        out.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        model.zero_grad()


def test_decoupled_phase2_init_weights_zero_delta():
    phase1 = _make_disentangled().eval()
    phase2 = _make_disentangled(tabular_columns=_TABULAR_COLUMNS).eval()
    missing, unexpected = phase2.load_state_dict(phase1.state_dict(), strict=False)
    assert unexpected == []
    assert missing and all(name.startswith(_COLLAB_PREFIXES) for name in missing)

    batch = _make_tabular_batch()
    batch["tabular"][0, 0, 0] = float("nan")
    batch["tabular"][1, 1, 1] = 1e8
    with torch.no_grad():
        phase1_scores = phase1(batch)
        phase2_scores, content = phase2(batch, return_aux=True)
    torch.testing.assert_close(phase2_scores, phase1_scores, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(content, phase1_scores, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "invalid_argument"),
    [
        ({"cf_dropout": -0.1}, "cf_dropout"),
        ({"it_dropout": 1.1}, "it_dropout"),
        ({"gd1_dropout": float("nan")}, "gd1_dropout"),
        ({"disentangled_tabular": True, "collab_row_dropout": 0.1}, "collab_row_dropout"),
        ({"disentangled_tabular": True, "tabular_features": 1}, "tabular_features"),
        ({"tabular_columns": _TABULAR_COLUMNS}, "tabular_columns"),
    ],
)
def test_decoupled_rejects_incompatible_tabular_arguments(kwargs, invalid_argument):
    with pytest.raises(ValueError, match=invalid_argument):
        DecoupledTransformerRanker(**kwargs)


@pytest.mark.parametrize("h_len", [0, 6])
def test_decoupled_disentangled_permutation_with_empty_history(h_len):
    model = _make_disentangled(tabular_columns=_TABULAR_COLUMNS, mask_cf_on_empty_hist=True).eval()
    _activate_collab(model)
    batch = _make_tabular_batch(h=h_len)
    batch["h_pad"].fill_(True)
    permutation = torch.tensor([4, 1, 0, 3, 2])
    permuted = _permute_candidates(batch, permutation)
    with torch.no_grad():
        scores = model(batch)
        permuted_scores = model(permuted)
    valid = ~permuted["c_pad"]
    assert torch.isfinite(permuted_scores[valid]).all()
    torch.testing.assert_close(permuted_scores[valid], scores[:, permutation][valid], atol=1e-6, rtol=1e-6)


def test_decoupled_collaborative_delta_detaches_backbone():
    model = _make_disentangled(tabular_columns=_TABULAR_COLUMNS).train()
    _activate_collab(model)
    batch = _make_tabular_batch()
    logits, content = model(batch, return_aux=True)
    (logits - content)[~batch["c_pad"]].sum().backward()

    collab_grads = []
    for name, parameter in model.named_parameters():
        if name.startswith(_COLLAB_PREFIXES):
            if parameter.grad is not None:
                collab_grads.append(parameter.grad)
        else:
            assert parameter.grad is None or torch.count_nonzero(parameter.grad) == 0, name
    assert any(torch.count_nonzero(gradient) for gradient in collab_grads)
    assert all(torch.isfinite(gradient).all() for gradient in collab_grads)


def test_decoupled_modality_dropout_only_affects_nonempty_histories():
    torch.manual_seed(58)
    model = _make_disentangled(tabular_columns=_TABULAR_COLUMNS).train()
    batch = _make_tabular_batch()
    batch["h_pad"][1] = True
    valid = ~batch["c_pad"]

    with torch.no_grad():
        baseline = model(batch)
        floats = batch["floats"].clone()
        floats[0] = float("nan")
        user = batch["user"].clone()
        user[0] = 0.0
        expected = model({**batch, "floats": floats, "user": user})
    dropped = model(batch, modality_dropout=1.0)
    assert torch.isfinite(dropped).all()
    torch.testing.assert_close(dropped[valid], expected[valid], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dropped[1, valid[1]], baseline[1, valid[1]], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(dropped[0, valid[0]], baseline[0, valid[0]])
    dropped[valid].sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_decoupled_masks_cf_for_empty_history_only():
    torch.manual_seed(59)
    model = _make_disentangled(tabular_columns=_TABULAR_COLUMNS, mask_cf_on_empty_hist=True).eval()
    _activate_collab(model)
    batch = _make_tabular_batch()
    batch["h_pad"][0] = True
    perturbed = batch["tabular"].clone()
    perturbed[..., 1:] += 100
    with torch.no_grad():
        scores = model(batch)
        changed_scores = model({**batch, "tabular": perturbed})
    torch.testing.assert_close(changed_scores[0], scores[0], atol=1e-6, rtol=1e-6)
    valid_warm = ~batch["c_pad"][1]
    assert not torch.allclose(changed_scores[1, valid_warm], scores[1, valid_warm])


def test_decoupled_config_build_train_and_predict(tmp_path, monkeypatch):
    from test_nn_ranker import write_split

    params = nn_config(Config(nn=dict(arch="decoupled", width=24, heads=4)))
    assert params["arch"] == "decoupled"
    assert params["use_numeric_ple"] is True
    assert params["attention_budget"] == 1_000_000

    with pytest.raises(ValueError, match="feed_graph"):
        nn_config(Config(nn=dict(arch="decoupled", typed_edge_bias=True)))

    model = build_model({
        "arch": "decoupled", "width": 16, "heads": 2, "dropout": 0.0,
        "enc_layers": 1, "cross_layers": 1, "set_layers": 1,
        "tabular_features": 2, "tabular_norm": "log1p", "use_numeric_ple": True,
    })
    assert isinstance(model, DecoupledTransformerRanker)

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 12, 21)
    write_split(tmp_path / "competition", "val", 8, 22)
    for split in ("train", "val"):
        cache_dir = tmp_path / "work" / "features" / "v1" / split
        cache_dir.mkdir(parents=True)
        for i, path in enumerate(sorted((tmp_path / "competition" / split / "impressions").glob("*.parquet"))):
            (pl.read_parquet(path).select("feed_id", "item_id").explode("item_id")
             .with_columns((pl.col("item_id").cast(pl.Float32) / 1000).alias("h_max"))
             .write_parquet(cache_dir / f"{i:04d}.parquet"))

    cfg = Config({
        "_path": str(tmp_path / "dec.py"), "update_readme": False,
        "experiment": {"id": "E-test-decoupled", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1"},
        "nn": {"arch": "decoupled", "width": 16, "heads": 2, "dropout": 0.0,
               "enc_layers": 1, "cross_layers": 1, "set_layers": 1,
               "pair_metrics": 2, "pair_proj_dim": 8, "pair_gates": 2,
               "max_steps": 2, "eval_every": 2, "warmup": 1, "batch_feeds": 4,
               "workers": 0, "device": "cpu", "eval_batch_feeds": 4,
               "use_tabular": True, "tabular_columns": ["h_max"], "tabular_norm": "log1p",
               "collab_row_dropout": 0.2, "use_numeric_ple": True},
        "hooks": [],
    })
    train(cfg)
    run = tmp_path / "work" / "runs" / "E-test-decoupled"
    meta = json.loads((run / "model" / "model.json").read_text())
    assert meta["params"]["arch"] == "decoupled" and meta["params"]["numeric_bins"]
    expected = pl.read_parquet(run / "val_pred.parquet")
    actual = predict_nn(run / "model", "val", device="cpu")
    joined = expected.join(actual.rename({"score": "again"}), on=["feed_id", "item_id"], validate="1:1")
    np.testing.assert_allclose(joined["score"].to_numpy(), joined["again"].to_numpy(), atol=1e-5)
    load_embeddings.cache_clear()
