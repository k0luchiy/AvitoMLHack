"""Unit and integration tests for SoloTransformerRanker, HybridListwiseLambdaNDCG, and training/nn.py."""
import json

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

from avito_rank.core.config import Config, load_config  # noqa: E402
from avito_rank.core.paths import REPO_ROOT  # noqa: E402
from avito_rank.features.gd1 import COLUMNS as GD1_COLUMNS  # noqa: E402
from avito_rank.features.item_stats import msk_timestamp  # noqa: E402
from avito_rank.loaders.embeddings import load_embeddings  # noqa: E402
from avito_rank.losses import HybridListwiseLambdaNDCG, LambdaNDCGLoss  # noqa: E402
from avito_rank.nn import data as nn_data  # noqa: E402
from avito_rank.nn.components import N_NUMERIC_FEATURES, _relative_feed_features  # noqa: E402
from avito_rank.nn.solo_transformer import (  # noqa: E402
    AgingAwareTabularEncoder,
    SoloTransformerRanker,
    _feed_dm_rk,
)
from avito_rank.training import nn as nn_training  # noqa: E402
from avito_rank.training import train  # noqa: E402
from avito_rank.training.nn import (  # noqa: E402
    MONO_TABULAR_COLUMNS,
    build_model,
    nn_config,
    optimizer_for,
    predict_nn,
)
from test_feed_graph import _permute_candidates, make_batch  # noqa: E402


def _make_solo_batch(b=2, c=6, h=8, cols=MONO_TABULAR_COLUMNS, seed=0):
    batch = make_batch(b=b, c=c, h=h, seed=seed)
    if cols:
        g = torch.Generator().manual_seed(seed + 100)
        tab = torch.rand((b, c, len(cols)), generator=g) * 10.0
        for idx, name in enumerate(cols):
            if name.startswith("cf_") and not name.endswith(("_dm", "_rk")):
                tab[0, 0, idx] = float("nan")
        batch["tabular"] = tab
    return batch


def test_relative_feed_features_matches_pairwise_reference():
    torch.manual_seed(3)
    values = torch.randn(3, 9, 4)
    values[1, 5:, :] = float("nan")
    valid = torch.ones(3, 9, 4, dtype=torch.bool)
    valid[0, 6:] = False
    valid[1, 5:] = False
    valid[2, 2, 1] = False
    # Force ties in one feature to exercise average-rank handling.
    values[0, 3, 0] = values[0, 1, 0]

    count = valid.sum(1, keepdim=True).clamp_min(1)
    averages = torch.where(valid, values, 0.0).sum(1, keepdim=True) / count
    left = values[:, :, None, :]
    right = values[:, None, :, :]
    ranks = ((right < left).float() + 0.5 * (right == left).float()) * valid[:, None, :, :]
    ranks = (ranks.sum(2) + 0.5) / count
    expected = torch.cat([
        torch.where(valid, values - averages, 0.0),
        torch.where(valid, ranks, 0.0),
    ], dim=-1)
    torch.testing.assert_close(_relative_feed_features(values, valid), expected)


def test_solo_output_contract():
    batch_no_tab = make_batch(b=2, c=5, h=6)
    model_no_tab = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2, tabular_columns=None,
    )
    model_no_tab.eval()
    with torch.no_grad():
        out = model_no_tab(batch_no_tab)
        assert out.shape == (2, 5) and torch.isfinite(out).all()

    model_no_tab.train()
    logits, s_content = model_no_tab(batch_no_tab, return_aux=True)
    assert logits.shape == (2, 5) and s_content.shape == (2, 5)
    torch.testing.assert_close(logits, s_content)

    batch_tab = _make_solo_batch(b=2, c=5, h=6)
    model_tab = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        tabular_columns=MONO_TABULAR_COLUMNS,
    )
    model_tab.eval()
    with torch.no_grad():
        out_tab = model_tab(batch_tab)
        assert out_tab.shape == (2, 5) and torch.isfinite(out_tab).all()

    model_tab.train()
    logits_t, content_t = model_tab(batch_tab, return_aux=True)
    assert logits_t.shape == (2, 5) and content_t.shape == (2, 5)
    assert torch.isfinite(logits_t).all() and torch.isfinite(content_t).all()


def test_solo_modality_dropout_zeros_user_and_floats():
    torch.manual_seed(11)
    batch = make_batch(b=2, c=5, h=6)
    model = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2, tabular_columns=None,
        empty_hist_prob=0.0, hist_event_dropout=0.0,
    )
    model.train()
    zeroed = {**batch, "user": torch.zeros_like(batch["user"]),
              "floats": torch.zeros_like(batch["floats"])}
    with torch.no_grad():
        dropped = model(batch, modality_dropout=1.0)
        expected = model(zeroed, modality_dropout=0.0)
    torch.testing.assert_close(dropped, expected, rtol=1e-5, atol=1e-5)


def test_modality_dropout_zeros_user_completely():
    batch = make_batch(b=2, c=5, h=6)
    # Feed 1 keeps a history and must be fully modality-dropped; feed 0 has h_count=0
    # and must stay sensitive to the user vector.
    batch["h_pad"][0] = True
    model = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2, tabular_columns=None,
        empty_hist_prob=0.0, hist_event_dropout=0.0,
    )
    model.train()
    other = {
        **batch,
        "user": torch.randn_like(batch["user"]),
        "floats": torch.randn_like(batch["floats"]),
    }
    torch.manual_seed(0)
    logits_a, aux_a = model(batch, return_aux=True, modality_dropout=1.0)
    torch.manual_seed(0)
    logits_b, aux_b = model(other, return_aux=True, modality_dropout=1.0)

    # h_count > 0: user/floats are fully dropped, so replacing them must not matter.
    torch.testing.assert_close(logits_a[1], logits_b[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(aux_a[1], aux_b[1], rtol=0.0, atol=0.0)
    # h_count == 0: the user branch is not dropped and must still change the score.
    assert not torch.allclose(logits_a[0], logits_b[0], rtol=0.0, atol=0.0)


def test_solo_history_zero_no_collapse_and_user_sensitivity():
    torch.manual_seed(7)
    model = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
    )
    # Give UserCandFusion non-zero weights (as after training steps) to verify both init & trained paths.
    with torch.no_grad():
        model.user_cand_fusion.pair_mlp[-1].weight.normal_(std=0.1)
        model.user_cand_fusion.film[-1].weight.normal_(std=0.1)
    model.eval()

    for h_mode in ("zero_len", "all_padded"):
        batch = make_batch(b=1, c=6, h=0 if h_mode == "zero_len" else 5, seed=13)
        if h_mode == "zero_len":
            for key in ("h_emb", "h_category", "h_type", "h_source", "h_missing", "h_pad"):
                batch[key] = batch[key][:, :0] if key != "h_pad" else torch.zeros((1, 0), dtype=torch.bool)
        else:
            batch["h_pad"].fill_(True)

        # Even when floats and categories are identical, different c_emb and user changes break constant collapse.
        batch["floats"].zero_()
        batch["category"].fill_(3)

        alt_user = {k: v.clone() for k, v in batch.items()}
        alt_user["user"] = -batch["user"] + torch.randn_like(batch["user"]) * 0.5

        with torch.no_grad():
            scores = model(batch)
            scores_alt = model(alt_user)
        assert scores.shape == (1, 6) and torch.isfinite(scores).all()
        assert scores[0].std().item() > 1e-3
        assert not torch.allclose(scores, scores_alt, atol=1e-5)


def test_solo_aging_aware_dropout_and_dm_rk_recomputation():
    torch.manual_seed(11)
    cols = MONO_TABULAR_COLUMNS
    enc = AgingAwareTabularEncoder(cols, width=16, cf_dropout=0.5, it_dropout=0.0, gd1_dropout=0.0)
    values = torch.rand(3, 8, len(cols)) * 20.0
    c_pad = torch.zeros(3, 8, dtype=torch.bool)
    c_pad[2, 5:] = True

    cf_sum_i = cols.index("cf_sum")
    cf_sum_dm_i = cols.index("cf_sum_dm")
    cf_sum_rk_i = cols.index("cf_sum_rk")
    cf_max_i = cols.index("cf_max")
    cf_max_dm_i = cols.index("cf_max_dm")
    cf_max_rk_i = cols.index("cf_max_rk")
    t = len(cols)

    # Eval mode must be strictly deterministic and keep input values un-dropped.
    enc.eval()
    with torch.no_grad():
        out_eval_1, cov_1 = enc(values, c_pad)
        out_eval_2, cov_2 = enc(values, c_pad)
        enc_eval, _ = enc.prepare_inputs(values, c_pad)
    torch.testing.assert_close(out_eval_1, out_eval_2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(cov_1, cov_2, atol=0.0, rtol=0.0)
    assert (enc_eval[:, :, t:] == 0.0).all()

    # Train mode with cf_dropout=0.5: capture exact tensor fed into self.input[0].
    captured = []
    handle = enc.input[0].register_forward_pre_hook(lambda _m, inp: captured.append(inp[0].detach().clone()))
    try:
        enc.train()
        out_train, cov_train = enc(values, c_pad)
    finally:
        handle.remove()
    assert torch.isfinite(out_train).all() and torch.isfinite(cov_train).all()

    encoded = captured[0]  # [B, N, 2 * T]
    clean = encoded[:, :, :t]
    missing = encoded[:, :, t:]

    for base_i, dm_i, rk_i in ((cf_sum_i, cf_sum_dm_i, cf_sum_rk_i), (cf_max_i, cf_max_dm_i, cf_max_rk_i)):
        dropped_base = missing[:, :, base_i] > 0.5
        # Any row where base cf_* became NaN must also have NaN (missing=1) for _dm and _rk.
        assert torch.equal(missing[:, :, dm_i] > 0.5, dropped_base | c_pad)
        assert torch.equal(missing[:, :, rk_i] > 0.5, dropped_base | c_pad)
        assert (clean[:, :, dm_i][missing[:, :, dm_i] > 0.5] == 0.0).all()
        assert (clean[:, :, rk_i][missing[:, :, rk_i] > 0.5] == 0.0).all()

        # Reconstruct surviving base values (positive here) and check _feed_dm_rk match.
        base_clean = clean[:, :, base_i]
        surviving_vals = torch.where(dropped_base, float("nan"), torch.expm1(base_clean))
        expected_dm, expected_rk = _feed_dm_rk(surviving_vals, (~c_pad) & (~dropped_base))
        valid_rows = (~c_pad) & (~dropped_base)
        assert valid_rows.any() and (dropped_base & ~c_pad).any()
        expected_dm_enc = expected_dm.sign() * torch.log1p(expected_dm.abs())
        expected_rk_enc = expected_rk.sign() * torch.log1p(expected_rk.abs())
        torch.testing.assert_close(clean[:, :, dm_i][valid_rows], expected_dm_enc[valid_rows], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(clean[:, :, rk_i][valid_rows], expected_rk_enc[valid_rows], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("hybrid_hstu", [False, True])
def test_solo_permutation_equivariance_and_padding_invariance(hybrid_hstu):
    torch.manual_seed(3)
    batch = _make_solo_batch(b=2, c=6, h=5)
    batch["category"][0, 2] = -1  # unknown category
    model = SoloTransformerRanker(
        width=16, heads=4, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=2,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        hybrid_hstu=hybrid_hstu, tabular_columns=MONO_TABULAR_COLUMNS,
    )
    model.eval()
    with torch.no_grad():
        scores = model(batch)
        perm = torch.tensor([4, 1, 5, 0, 3, 2])
        perm_scores = model(_permute_candidates(batch, perm))
        torch.testing.assert_close(perm_scores[0], scores[0][perm], rtol=1e-5, atol=1e-5)

        extra_pad = {k: v.clone() for k, v in batch.items()}
        extra_pad["c_pad"] = torch.cat([batch["c_pad"], torch.ones(2, 2, dtype=torch.bool)], dim=1)
        for key in ("c_emb", "category", "c_missing", "floats", "tabular"):
            extra_pad[key] = torch.cat(
                [batch[key], torch.zeros(2, 2, *batch[key].shape[2:], dtype=batch[key].dtype)], dim=1
            )
        padded_scores = model(extra_pad)
        torch.testing.assert_close(padded_scores[:, :6], scores, rtol=1e-5, atol=1e-5)


def test_solo_no_candidate_leakage_to_history_or_intents():
    batch = _make_solo_batch(b=2, c=5, h=6)
    model = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=2, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        tabular_columns=MONO_TABULAR_COLUMNS,
    )
    model.eval()

    enc_outs, intent_outs = [], []
    h_enc = model.encoder[-1].register_forward_hook(lambda _m, _in, out: enc_outs.append(out.clone()))
    h_int = model.intent_router.register_forward_hook(lambda _m, _in, out: intent_outs.append(out[0].clone()))
    try:
        with torch.no_grad():
            model(batch)
            changed = {k: v.clone() for k, v in batch.items()}
            changed["c_emb"].normal_()
            changed["floats"].fill_(42.0)
            changed["category"].fill_(7)
            changed["tabular"].fill_(99.0)
            model(changed)
    finally:
        h_enc.remove()
        h_int.remove()

    torch.testing.assert_close(enc_outs[0], enc_outs[1], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(intent_outs[0], intent_outs[1], rtol=1e-6, atol=1e-6)


def test_solo_phase2_init_weights_zero_delta_bitwise():
    torch.manual_seed(19)
    p1 = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=2,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        tabular_columns=None,
    )
    p2 = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=2,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        tabular_columns=MONO_TABULAR_COLUMNS,
    )
    missing, unexpected = p2.load_state_dict(p1.state_dict(), strict=False)
    assert unexpected == []
    collab_prefixes = ("tabular.", "collab_set.", "collab_norm.", "collab_head.", "coverage_gate.")
    assert missing and all(k.startswith(collab_prefixes) for k in missing)

    batch = _make_solo_batch(b=2, c=6, h=5)
    batch["tabular"][0, 1, 0] = float("nan")
    batch["tabular"][1, 2, 1] = 1e8

    p1.eval()
    p2.eval()
    with torch.no_grad():
        s1 = p1(batch)
        s2 = p2(batch)
    assert torch.equal(s1, s2)


def test_solo_edge_cases_forward_backward_and_hybrid_lambda_ndcg():
    # Edge cases: H=0, H_pad=all True, N=5, N=300, user=0, c_missing=1, h_missing=1, hybrid_hstu=True, modality_dropout=0.5
    for (c_len, h_len, all_h_pad, zero_user, all_missing, hybrid_hstu, mod_drop) in (
        (5, 0, False, False, False, True, 0.5),
        (5, 6, True, True, True, True, 0.5),
        (300, 12, False, False, False, True, 0.5),
    ):
        model = SoloTransformerRanker(
            width=16, heads=4, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
            num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
            hybrid_hstu=hybrid_hstu, tabular_columns=MONO_TABULAR_COLUMNS,
            empty_hist_prob=0.1, hist_event_dropout=0.1,
        ).train()
        batch = _make_solo_batch(b=1, c=c_len, h=max(h_len, 1), seed=21)
        if h_len == 0:
            for key in ("h_emb", "h_category", "h_type", "h_source", "h_missing", "h_pad"):
                batch[key] = batch[key][:, :0] if key != "h_pad" else torch.zeros((1, 0), dtype=torch.bool)
        elif all_h_pad:
            batch["h_pad"].fill_(True)
        if zero_user:
            batch["user"].zero_()
        if all_missing:
            batch["c_missing"].fill_(1)
            batch["c_emb"].zero_()
            batch["h_missing"].fill_(1)
            batch["h_emb"].zero_()

        logits, s_content = model(batch, return_aux=True, modality_dropout=mod_drop)
        assert logits.shape == (1, c_len) and s_content.shape == (1, c_len)
        assert torch.isfinite(logits).all() and torch.isfinite(s_content).all()
        (logits.sum() + 0.2 * s_content.sum()).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # CUDA bf16 autocast smoke check if GPU is available.
    if torch.cuda.is_available():
        model = SoloTransformerRanker(
            width=16, heads=4, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
            num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
            hybrid_hstu=True, tabular_columns=MONO_TABULAR_COLUMNS,
        ).cuda().train()
        batch = {k: v.cuda() for k, v in _make_solo_batch(b=2, c=8, h=6).items()}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, s_content = model(batch, return_aux=True, modality_dropout=0.5)
        assert torch.isfinite(logits).all() and torch.isfinite(s_content).all()
        (logits.float().sum() + s_content.float().sum()).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # HybridListwiseLambdaNDCG edge cases: 0 positives, 1 positive, all positives, padding gradients = 0
    loss_fn = HybridListwiseLambdaNDCG(lambda_weight=0.5, temperature=1.0)
    lam_only = LambdaNDCGLoss()
    scores = torch.tensor(
        [
            [0.2, 1.5, -0.3, 100.0],   # 0 positives
            [0.1, 2.0, -0.5, 100.0],   # 1 positive at index 1
            [1.0, 0.5, 0.2, 100.0],    # all valid are positive
        ],
        requires_grad=True,
    )
    targets = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0],
        ]
    )
    padding = torch.tensor(
        [
            [False, False, False, True],
            [False, False, False, True],
            [False, False, False, True],
        ]
    )
    loss_val = loss_fn(scores, targets, padding)
    assert torch.isfinite(loss_val) and loss_val.item() > 0.0
    loss_val.backward()
    assert torch.isfinite(scores.grad).all()
    assert (scores.grad[:, 3] == 0.0).all()

    # Pure 0-positive batch must also stay finite (returns 0.0 without NaN)
    zero_scores = scores.detach()[:1].clone().requires_grad_(True)
    zero_loss = lam_only(zero_scores, targets[:1], padding[:1])
    assert torch.isfinite(zero_loss) and zero_loss.item() == 0.0
    zero_loss.backward()
    assert (zero_scores.grad == 0.0).all()


def test_solo_differential_lr_and_no_decay_groups():
    model = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        tabular_columns=MONO_TABULAR_COLUMNS,
    )
    lr = 3e-4
    wd = 0.05
    opt = optimizer_for(
        model,
        {"lr": lr, "weight_decay": wd, "betas": (0.9, 0.98), "backbone_lr_mult": 0.2},
        no_decay_mode=True,
    )
    assert len(opt.param_groups) == 4
    collab_decay, collab_no_decay, back_decay, back_no_decay = opt.param_groups
    assert collab_decay["lr"] == pytest.approx(lr) and collab_decay["weight_decay"] == pytest.approx(wd)
    assert collab_no_decay["lr"] == pytest.approx(lr) and collab_no_decay["weight_decay"] == 0.0
    assert back_decay["lr"] == pytest.approx(lr * 0.2) and back_decay["weight_decay"] == pytest.approx(wd)
    assert back_no_decay["lr"] == pytest.approx(lr * 0.2) and back_no_decay["weight_decay"] == 0.0

    collab_no_decay_ids = {id(p) for p in collab_no_decay["params"]}
    back_no_decay_ids = {id(p) for p in back_no_decay["params"]}
    collab_decay_ids = {id(p) for p in collab_decay["params"]}

    assert id(model.tabular.input[0].weight) in collab_decay_ids
    assert id(model.collab_head[-1].weight) in collab_decay_ids
    assert id(model.collab_set.bias_cos) in collab_no_decay_ids
    assert id(model.collab_set.set_center_scale) in collab_no_decay_ids

    assert id(model.category.weight) in back_no_decay_ids
    assert id(model.intent_router.slots) in back_no_decay_ids
    assert id(model.pair_pool.log_tau) in back_no_decay_ids
    assert id(model.pair_pool.thresholds) in back_no_decay_ids
    assert id(model.cross_layers[0].bias_cos) in back_no_decay_ids
    assert id(model.cross_layers[0].bias_cat) in back_no_decay_ids
    assert id(model.cross_layers[0].bias_recency) in back_no_decay_ids
    assert id(model.cross_layers[0].bias_type) in back_no_decay_ids
    assert id(model.cross_layers[0].bias_source) in back_no_decay_ids
    assert id(model.set_layers[0].set_center_scale) in back_no_decay_ids

    # Scheduler preserves differential ratio
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.5 if step == 0 else 0.25)
    lrs = sched.get_last_lr()
    assert lrs[0] / lrs[2] == pytest.approx(5.0)
    opt.step()
    sched.step()
    lrs_next = sched.get_last_lr()
    assert lrs_next[0] == pytest.approx(lr * 0.25)
    assert lrs_next[2] == pytest.approx(lr * 0.2 * 0.25)


def test_solo_train_phase1_phase2_numeric_bins_sync_and_gd1_support(tmp_path, monkeypatch):
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 16, 31)
    write_split(tmp_path / "competition", "val", 8, 32)

    # Stamp shard 0 before 2026-09-17 (Phase 1) and shard 1 on/after 2026-09-17 (Phase 2).
    train_paths = sorted((tmp_path / "competition" / "train" / "impressions").glob("*.parquet"))
    pl.read_parquet(train_paths[0]).with_columns(
        pl.lit(msk_timestamp("2026-09-10")).alias("timestamp")
    ).write_parquet(train_paths[0])
    pl.read_parquet(train_paths[1]).with_columns(
        pl.lit(msk_timestamp("2026-09-18")).alias("timestamp")
    ).write_parquet(train_paths[1])

    # Build cf1 + gd1 manifests & caches for MONO_TABULAR_COLUMNS + GD1_COLUMNS verification.
    for version, kind, cols in (
        ("cf1", "covis", ("cf_sum", "cf_rec", "cf_max", "cf_nh", "cf_own")),
        ("gd1", "gd1", tuple(GD1_COLUMNS)),
    ):
        train_meta = tmp_path / "work" / "features" / version / "train"
        train_meta.mkdir(parents=True, exist_ok=True)
        (train_meta / "_manifest.json").write_text(json.dumps({"kind": kind, "train_from": "2026-09-17"}))
        for split in ("train", "val"):
            folder = tmp_path / "work" / "features" / version / split
            folder.mkdir(parents=True, exist_ok=True)
            for i, path in enumerate(sorted((tmp_path / "competition" / split / "impressions").glob("*.parquet"))):
                frame = pl.read_parquet(path).select("feed_id", "item_id").explode("item_id")
                exprs = [((pl.col("item_id").cast(pl.Float32) + k) / 1000).alias(col) for k, col in enumerate(cols)]
                frame.with_columns(exprs).write_parquet(folder / f"{i:04d}.parquet")

    # Verify GD1_COLUMNS + cf_* + _dm/_rk can be loaded with extra_feature_versions=["cf1", "gd1"].
    val_paths = sorted((tmp_path / "competition" / "val" / "impressions").glob("*.parquet"))
    gd1_block = nn_data.read_feeds(
        val_paths,
        "val",
        data_cfg={"feature_version": "v1", "extra_feature_versions": ["cf1", "gd1"], "train_from": "2026-09-17"},
        tabular_columns=["cf_sum", "cf_sum_dm", "cf_sum_rk", *GD1_COLUMNS],
    )
    assert gd1_block.tabular is not None and gd1_block.tabular.shape[1] == 3 + len(GD1_COLUMNS)

    # Phase 1 pretrain (no tabular, modality_dropout decay, early train window).
    pre_cfg = Config({
        "_path": str(tmp_path / "pre.py"), "update_readme": False,
        "experiment": {"id": "E-test-solo-pre", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1", "train_until": "2026-09-17"},
        "nn": {
            "arch": "solo_transformer", "width": 16, "heads": 4, "dropout": 0.0,
            "enc_layers": 1, "cross_layers": 1, "set_layers": 1, "num_intents": 4,
            "pair_metrics": 2, "pair_proj_dim": 8, "pair_gates": 2, "hybrid_hstu": True,
            "loss": "listwise_lambda_ndcg", "use_tabular": False, "use_numeric_ple": True,
            "modality_dropout": 0.25, "modality_dropout_end": 0.0, "modality_dropout_decay_frac": 0.5,
            "max_steps": 2, "eval_every": 2, "warmup": 1, "batch_feeds": 4, "eval_batch_feeds": 4,
            "workers": 0, "device": "cpu",
        },
        "hooks": [],
    })
    train(pre_cfg)
    pre_dir = tmp_path / "work" / "runs" / "E-test-solo-pre" / "model"
    pre_meta = json.loads((pre_dir / "model.json").read_text())

    # Phase 2 finetune: init_weights from Phase 1 on late window, preserves numeric_bins, saves tabular_columns.
    fine_cols = ["cf_sum", "cf_sum_dm", "cf_sum_rk", *GD1_COLUMNS]
    fine_cfg = Config({
        "_path": str(tmp_path / "fine.py"), "update_readme": False,
        "experiment": {"id": "E-test-solo-fine", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1", "train_from": "2026-09-17", "extra_feature_versions": ["cf1", "gd1"]},
        "nn": {
            "arch": "solo_transformer", "width": 16, "heads": 4, "dropout": 0.0,
            "enc_layers": 1, "cross_layers": 1, "set_layers": 1, "num_intents": 4,
            "pair_metrics": 2, "pair_proj_dim": 8, "pair_gates": 2, "hybrid_hstu": True,
            "loss": "listwise_lambda_ndcg", "use_tabular": True, "tabular_columns": fine_cols,
            "use_numeric_ple": True, "init_weights": str(pre_dir / "model.pt"),
            "lr": 3e-4, "backbone_lr_mult": 0.2, "aux_content_weight": 0.2,
            "max_steps": 2, "eval_every": 2, "warmup": 1, "batch_feeds": 4, "eval_batch_feeds": 4,
            "workers": 0, "device": "cpu",
        },
        "hooks": [],
    })
    train(fine_cfg)
    fine_run = tmp_path / "work" / "runs" / "E-test-solo-fine"
    fine_meta = json.loads((fine_run / "model" / "model.json").read_text())
    assert fine_meta["params"]["arch"] == "solo_transformer"
    assert fine_meta["params"]["tabular_columns"] == fine_cols
    assert fine_meta["tabular_columns"] == fine_cols
    assert len(fine_meta["params"]["numeric_bins"]) == N_NUMERIC_FEATURES
    np.testing.assert_allclose(fine_meta["params"]["numeric_bins"], pre_meta["params"]["numeric_bins"], atol=1e-6)

    expected = pl.read_parquet(fine_run / "val_pred.parquet")
    actual = predict_nn(fine_run / "model", "val", device="cpu")
    joined = expected.join(actual.rename({"score": "again"}), on=["feed_id", "item_id"], validate="1:1")
    assert joined.height == expected.height
    np.testing.assert_allclose(joined["score"].to_numpy(), joined["again"].to_numpy(), atol=1e-5)

    # Also verify build_model restores SoloTransformerRanker directly from saved meta["params"].
    restored = build_model(fine_meta["params"])
    assert isinstance(restored, SoloTransformerRanker)
    assert restored.tabular is not None and restored.tabular.columns == tuple(fine_cols)
    load_embeddings.cache_clear()


def test_nn_save_every_writes_checkpoint_before_finish(tmp_path, monkeypatch):
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 8, 31)
    write_split(tmp_path / "competition", "val", 4, 32)

    cfg = Config({
        "_path": str(tmp_path / "ckpt.py"), "update_readme": False,
        "experiment": {"id": "E-test-ckpt", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1"},
        "nn": {
            "arch": "solo_transformer", "width": 8, "heads": 2, "dropout": 0.0,
            "enc_layers": 1, "cross_layers": 1, "set_layers": 1, "num_intents": 2,
            "pair_metrics": 2, "pair_proj_dim": 4, "pair_gates": 2,
            "loss": "listwise_softmax", "use_tabular": False, "use_numeric_ple": False,
            "max_steps": 2, "eval_every": 1, "save_every": 1, "warmup": 1,
            "batch_feeds": 2, "eval_batch_feeds": 2, "workers": 0, "device": "cpu",
        },
        "hooks": [],
    })
    seen = {}

    def fake_finish(cfg, out, runner, val_frame, train_info, n_features, fit_seconds, save_model, importance):
        seen["model"] = (out / "model" / "model.pt").exists()
        seen["meta"] = (out / "model" / "model.json").exists()
        runner.results = {}
        return {}

    monkeypatch.setattr(nn_training, "finish", fake_finish)
    train(cfg)
    assert seen == {"model": True, "meta": True}

    ckpt = tmp_path / "work" / "runs" / "E-test-ckpt" / "checkpoints" / "step_000000002.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert state["step"] == 2 and state["optimizer"]["state"]
    ckpt_dir = ckpt.parent
    assert sorted(p.name for p in ckpt_dir.glob("step_*.pt")) == [
        "step_000000001.pt", "step_000000002.pt"
    ]
    assert len(list(ckpt_dir.glob("best_step_*.pt"))) == 1

    # Extend the finished 2-step run to 4 steps without replaying steps 1-2.
    resume_cfg = Config({
        "_path": str(tmp_path / "resume.py"), "update_readme": False,
        "experiment": {"id": "E-test-ckpt-resume", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1"},
        "nn": {
            "arch": "solo_transformer", "width": 8, "heads": 2, "dropout": 0.0,
            "enc_layers": 1, "cross_layers": 1, "set_layers": 1, "num_intents": 2,
            "pair_metrics": 2, "pair_proj_dim": 4, "pair_gates": 2,
            "loss": "listwise_softmax", "use_tabular": False, "use_numeric_ple": False,
            "max_steps": 4, "eval_every": 1, "save_every": 1, "warmup": 1,
            "batch_feeds": 2, "eval_batch_feeds": 2, "workers": 0, "device": "cpu",
            "resume_from": "E-test-ckpt",
        },
        "hooks": [],
    })
    train(resume_cfg)
    resumed = torch.load(tmp_path / "work" / "runs" / "E-test-ckpt-resume" / "checkpoints" / "step_000000004.pt",
                         map_location="cpu", weights_only=True)
    assert resumed["step"] == 4
    log = (tmp_path / "work" / "runs" / "E-test-ckpt-resume" / "train.log").read_text()
    assert "step 3:" in log and "step 4:" in log
    load_embeddings.cache_clear()


def test_solo_configs_load_and_validate():
    for slug, exp_loss, exp_hstu, exp_tab, exp_mult in (
        ("E-20261129-solo-gate1", "listwise_softmax", False, True, 1.0),
        ("E-20261129-solo-gate2", "listwise_lambda_ndcg", True, True, 1.0),
        ("E-20261129-solo-pretrain", "listwise_lambda_ndcg", True, False, 1.0),
        ("E-20261129-solo-finetune", "listwise_lambda_ndcg", True, True, 0.2),
    ):
        cfg = load_config(REPO_ROOT / "configs" / slug / "config.py")
        params = nn_config(cfg)
        assert params["arch"] == "solo_transformer"
        assert params["loss"] == exp_loss
        assert params["hybrid_hstu"] is exp_hstu
        assert params["use_tabular"] is exp_tab
        assert params["backbone_lr_mult"] == pytest.approx(exp_mult)
        assert params["prefetch_factor"] == 2
        assert params["neg_per_feed"] == 0
        assert params["multitask"] is False

    with pytest.raises(ValueError, match="solo_transformer"):
        nn_config(Config({"nn": {"arch": "solo_transformer", "typed_edge_bias": True}}))
    with pytest.raises(ValueError, match="solo_transformer"):
        nn_config(Config({"nn": {"arch": "decoupled", "hybrid_hstu": True}}))
    with pytest.raises(ValueError, match="backbone_lr_mult"):
        nn_config(Config({"nn": {"arch": "solo_transformer", "backbone_lr_mult": 0.0}}))
    with pytest.raises(ValueError, match="prefetch_factor"):
        nn_config(Config({"nn": {"arch": "solo_transformer", "prefetch_factor": 0}}))


def test_predict_nn_and_cli_respect_aged_data_override(tmp_path, monkeypatch):
    import subprocess
    import sys
    from test_nn_ranker import write_split
    from avito_rank.loaders import impression_files

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 8, 41)
    write_split(tmp_path / "competition", "val", 4, 42)
    for p in impression_files("train"):
        pl.read_parquet(p).with_columns(pl.lit(msk_timestamp("2026-09-18")).alias("timestamp")).write_parquet(p)
    val_raw = pl.read_parquet(impression_files("val")[0])
    val_items = np.unique(np.concatenate(val_raw["item_id"].to_list())).astype(np.int32)

    # Full stats cover all val items; aged stats (until_2026-09-11) leave them missing/different.
    stats_dir = tmp_path / "work" / "item_stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"item_id": val_items, "it_n": np.full(len(val_items), 100.0, np.float32)}).write_parquet(
        stats_dir / "full.parquet"
    )
    pl.DataFrame({"item_id": val_items, "it_n": np.full(len(val_items), 100.0, np.float32)}).write_parquet(
        stats_dir / "until_2026-09-15.parquet"
    )
    pl.DataFrame({"item_id": val_items[:1], "it_n": np.array([1.0], np.float32)}).write_parquet(
        stats_dir / "until_2026-09-11.parquet"
    )

    cfg = Config({
        "_path": str(tmp_path / "cfg.py"), "update_readme": False,
        "experiment": {"id": "E-test-aged-nn", "seed": 1, "baseline": ""},
        "data": {"feature_version": "v1", "train_from": "2026-09-17", "item_stats": True, "item_stats_until": "2026-09-15"},
        "nn": {
            "arch": "solo_transformer", "width": 16, "heads": 2, "dropout": 0.0,
            "enc_layers": 1, "cross_layers": 1, "set_layers": 1, "num_intents": 2,
            "pair_metrics": 2, "pair_proj_dim": 4, "pair_gates": 2,
            "loss": "listwise_softmax", "use_tabular": True, "tabular_columns": ["it_n"],
            "use_numeric_ple": False, "max_steps": 2, "eval_every": 2, "warmup": 1,
            "batch_feeds": 4, "eval_batch_feeds": 4, "workers": 0, "device": "cpu",
        },
        "hooks": [],
    })
    train(cfg)
    run_dir = tmp_path / "work" / "runs" / "E-test-aged-nn"
    # Give collab_head non-zero weights so tabular input differences affect predicted scores.
    sd = torch.load(run_dir / "model" / "model.pt", map_location="cpu", weights_only=True)
    for k, v in sd.items():
        if k.startswith(("tabular.output.", "collab_head.", "coverage_gate.")):
            sd[k] = torch.ones_like(v) * 0.25
    torch.save(sd, run_dir / "model" / "model.pt")

    cfg_path = tmp_path / "cfg.py"
    cfg_path.write_text(
        "\n".join(f"{k} = {cfg[k].to_dict()!r}" for k in ("experiment", "data", "nn")) + "\nhooks = []\n"
    )
    orig_out = tmp_path / "orig.parquet"
    aged_out = tmp_path / "aged.parquet"
    subprocess.run([sys.executable, str(REPO_ROOT / "tools/predict.py"), str(cfg_path),
                    "--split", "val", "--max-shards", "1", "--output", str(orig_out)], check=True)
    subprocess.run([sys.executable, str(REPO_ROOT / "tools/predict.py"), str(cfg_path),
                    "--split", "val", "--max-shards", "1", "--output", str(aged_out),
                    "--set", "data.eval_item_stats_until=2026-09-11"], check=True)
    s_orig = pl.read_parquet(orig_out)["score"].to_numpy()
    s_aged = pl.read_parquet(aged_out)["score"].to_numpy()
    assert not np.allclose(s_orig, s_aged)
    load_embeddings.cache_clear()
