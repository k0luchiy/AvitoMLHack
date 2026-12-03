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
from avito_rank.nn import solo_transformer  # noqa: E402
from avito_rank.nn.components import (  # noqa: E402
    N_NUMERIC_FEATURES,
    AgingAwareTabularEncoder as ComponentsAgingAwareTabularEncoder,
    _feed_dm_rk as components_feed_dm_rk,
    _relative_feed_features,
)
from avito_rank.nn.solo_transformer import (  # noqa: E402
    AgingAwareTabularEncoder,
    EventConditionedCrossLayer,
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


def _setup_solo_ckpt_env(tmp_path, monkeypatch, train_feeds, train_seed, val_seed, seen=None):
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", train_feeds, train_seed)
    write_split(tmp_path / "competition", "val", 4, val_seed)

    def fake_finish(cfg, out, runner, *_):
        if seen is not None:
            seen["model"] = (out / "model" / "model.pt").exists()
            seen["meta"] = (out / "model" / "model.json").exists()
        runner.results = {}
        return {}

    monkeypatch.setattr(nn_training, "finish", fake_finish)

    base_nn = {
        "arch": "solo_transformer", "width": 8, "heads": 2, "dropout": 0.0,
        "enc_layers": 1, "cross_layers": 1, "set_layers": 1, "num_intents": 2,
        "pair_metrics": 2, "pair_proj_dim": 4, "pair_gates": 2,
        "loss": "listwise_softmax", "use_tabular": False, "use_numeric_ple": False,
        "max_steps": 2, "eval_every": 1, "save_every": 1, "warmup": 1,
        "batch_feeds": 2, "eval_batch_feeds": 2, "workers": 0, "device": "cpu",
    }

    def make_cfg(exp_id, seed=1, **nn_overrides):
        return Config({
            "_path": str(tmp_path / f"{exp_id}.py"), "update_readme": False,
            "experiment": {"id": exp_id, "seed": seed, "baseline": ""},
            "data": {"feature_version": "v1"},
            "nn": {**base_nn, **nn_overrides}, "hooks": [],
        })

    return make_cfg


def test_nn_save_every_writes_checkpoint_before_finish(tmp_path, monkeypatch):
    seen = {}
    make_cfg = _setup_solo_ckpt_env(tmp_path, monkeypatch, 8, 31, 32, seen=seen)
    train(make_cfg("E-test-ckpt"))
    assert seen == {"model": True, "meta": True}

    ckpt = tmp_path / "work" / "runs" / "E-test-ckpt" / "checkpoints" / "step_000000002.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert state["step"] == 2 and state["ema_n_averaged"] == 2 and state["optimizer"]["state"]
    ckpt_dir = ckpt.parent
    assert sorted(p.name for p in ckpt_dir.glob("step_*.pt")) == [
        "step_000000001.pt", "step_000000002.pt"
    ]
    best_ckpts = list(ckpt_dir.glob("best_step_*.pt"))
    assert len(best_ckpts) == 1
    best_state = torch.load(best_ckpts[0], map_location="cpu", weights_only=True)
    assert best_state["ema_n_averaged"] == best_state["step"]

    # Extend the finished 2-step run to 4 steps without replaying steps 1-2.
    train(make_cfg("E-test-ckpt-resume", max_steps=4, resume_from="E-test-ckpt"))
    resumed = torch.load(tmp_path / "work" / "runs" / "E-test-ckpt-resume" / "checkpoints" / "step_000000004.pt",
                         map_location="cpu", weights_only=True)
    assert resumed["step"] == 4
    assert resumed["ema_n_averaged"] == 4
    log = (tmp_path / "work" / "runs" / "E-test-ckpt-resume" / "train.log").read_text()
    assert "step 3:" in log and "step 4:" in log
    load_embeddings.cache_clear()


@pytest.mark.parametrize("variant", ["new", "legacy", "full_ema_state"])
def test_nn_resume_preserves_ema_n_averaged_on_first_step(tmp_path, variant):
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

    model = torch.nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(5.0)
    src_ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.998))
    with torch.no_grad():
        src_ema.module.weight.fill_(2.0)
    src_ema.n_averaged.fill_(10)

    if variant == "full_ema_state":
        ema_payload = {k: v.detach().cpu() for k, v in src_ema.state_dict().items()}
    else:
        ema_payload = {k: v.detach().cpu() for k, v in src_ema.module.state_dict().items()}
    ckpt = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema": ema_payload,
        "step": 10,
    }
    if variant == "new":
        ckpt["ema_n_averaged"] = int(src_ema.n_averaged.item())

    ckpt_path = tmp_path / f"{variant}.pt"
    torch.save(ckpt, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    restored_ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.998))
    assert int(restored_ema.n_averaged.item()) == 0
    nn_training._restore_ema_state(restored_ema, loaded)
    assert int(restored_ema.n_averaged.item()) == 10

    restored_ema.update_parameters(model)
    assert restored_ema.module.weight.detach().numpy() == pytest.approx(0.998 * 2.0 + 0.002 * 5.0, abs=1e-5)
    assert int(restored_ema.n_averaged.item()) == 11


def test_nn_resume_legacy_checkpoint_end_to_end_does_not_reset_ema(tmp_path, monkeypatch):
    make_cfg = _setup_solo_ckpt_env(tmp_path, monkeypatch, 8, 33, 34)
    opts = {"ema": 0.998, "lr": 0.0, "weight_decay": 0.0, "max_steps": 1}
    train(make_cfg("E-test-ema-legacy-base", **opts))

    ckpt_path = tmp_path / "work" / "runs" / "E-test-ema-legacy-base" / "checkpoints" / "step_000000001.pt"
    legacy = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    legacy.pop("ema_n_averaged", None)
    for tensor in legacy["model"].values():
        if tensor.is_floating_point():
            tensor.fill_(5.0)
    for tensor in legacy["ema"].values():
        if tensor.is_floating_point():
            tensor.fill_(2.0)
    legacy_path = tmp_path / "legacy_step_1.pt"
    torch.save(legacy, legacy_path)

    train(make_cfg("E-test-ema-legacy-resume", **{**opts, "max_steps": 2, "resume_from": str(legacy_path)}))
    step2 = torch.load(
        tmp_path / "work" / "runs" / "E-test-ema-legacy-resume" / "checkpoints" / "step_000000002.pt",
        map_location="cpu", weights_only=True,
    )
    assert step2["ema_n_averaged"] == 2
    expected = 0.998 * 2.0 + 0.002 * 5.0
    for name, tensor in step2["ema"].items():
        if tensor.is_floating_point():
            assert tensor.numpy() == pytest.approx(expected, abs=1e-5), name
    load_embeddings.cache_clear()


def test_nn_resume_shifts_stream_seed_and_batch_order(tmp_path, monkeypatch):
    assert nn_training._stream_seed(42, 0) == 42
    assert nn_training._stream_seed(42, 10) == 42 + 1_000_003 * 10

    make_cfg = _setup_solo_ckpt_env(tmp_path, monkeypatch, 16, 35, 36)
    seen_seeds = []
    seen_batches = []
    orig_stream_init = nn_training.TrainFeeds.__init__
    orig_to_device = nn_training.to_device

    def spy_stream_init(self, *args, **kwargs):
        seen_seeds.append(args[3] if len(args) > 3 else kwargs["seed"])
        return orig_stream_init(self, *args, **kwargs)

    def spy_to_device(batch, device):
        if len(seen_batches) < len(seen_seeds):
            seen_batches.append(batch["user"].detach().cpu().numpy().copy())
        return orig_to_device(batch, device)

    monkeypatch.setattr(nn_training.TrainFeeds, "__init__", spy_stream_init)
    monkeypatch.setattr(nn_training, "to_device", spy_to_device)

    train(make_cfg("E-test-seed-base", seed=7, eval_every=2, save_every=2))
    train(make_cfg("E-test-seed-resume", seed=7, max_steps=4, eval_every=2, save_every=2,
                   resume_from="E-test-seed-base"))

    assert seen_seeds == [7, 7 + 1_000_003 * 2]
    assert len(seen_batches) == 2
    assert not np.array_equal(seen_batches[0], seen_batches[1])

    # Confirm TrainFeeds with start_step=0 matches the initial batch, while start_step>0 differs.
    train_paths = sorted((tmp_path / "competition" / "train" / "impressions").glob("*.parquet"))
    fresh = next(iter(nn_training.TrainFeeds(train_paths, 2, 0, nn_training._stream_seed(7, 0), full_batches_only=False)))
    shifted = next(iter(nn_training.TrainFeeds(train_paths, 2, 0, nn_training._stream_seed(7, 2), full_batches_only=False)))
    assert np.array_equal(fresh[0]["user"], seen_batches[0])
    assert np.array_equal(shifted[0]["user"], seen_batches[1])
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


def test_solo_backward_compatibility_and_legacy_model_params(tmp_path, monkeypatch):
    from test_nn_ranker import write_split
    from avito_rank.nn import components

    assert AgingAwareTabularEncoder is ComponentsAgingAwareTabularEncoder
    assert _feed_dm_rk is components_feed_dm_rk
    assert solo_transformer.AgingAwareTabularEncoder is components.AgingAwareTabularEncoder
    assert solo_transformer._feed_dm_rk is components._feed_dm_rk

    # Legacy model.json params dictionary without hstu_min_denom / nonzero_cf_coverage / mask_cf_on_empty_hist.
    legacy_params = {
        "arch": "solo_transformer",
        "width": 16,
        "heads": 4,
        "dropout": 0.0,
        "enc_layers": 1,
        "cross_layers": 1,
        "set_layers": 1,
        "num_intents": 4,
        "pair_metrics": 2,
        "pair_proj_dim": 8,
        "pair_gates": 2,
        "hybrid_hstu": True,
        "candidate_attention": True,
        "use_numeric_ple": True,
        "tabular_columns": list(MONO_TABULAR_COLUMNS),
        "cf_dropout": 0.0,
        "it_dropout": 0.0,
        "gd1_dropout": 0.0,
        "empty_hist_prob": 0.0,
        "hist_event_dropout": 0.0,
    }
    legacy_model = build_model(legacy_params)
    assert isinstance(legacy_model, SoloTransformerRanker)
    assert legacy_model.hstu_min_denom == 1.0
    assert legacy_model.nonzero_cf_coverage is False
    assert legacy_model.mask_cf_on_empty_hist is False

    explicit_default = SoloTransformerRanker(
        width=16, heads=4, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        hybrid_hstu=True, hstu_min_denom=1.0, candidate_attention=True, use_numeric_ple=True,
        tabular_columns=MONO_TABULAR_COLUMNS, cf_dropout=0.0, it_dropout=0.0, gd1_dropout=0.0,
        empty_hist_prob=0.0, hist_event_dropout=0.0,
        nonzero_cf_coverage=False, mask_cf_on_empty_hist=False,
    )
    explicit_default.load_state_dict(legacy_model.state_dict(), strict=True)
    with torch.no_grad():
        for m in (legacy_model, explicit_default):
            m.tabular.output.weight.fill_(0.1)
            m.collab_head[-1].weight.fill_(0.1)
            m.cross_layers[0].bias_cos.fill_(0.5)

    batch = _make_solo_batch(b=2, c=5, h=6, seed=17)
    batch["h_pad"][0] = True
    for i, name in enumerate(MONO_TABULAR_COLUMNS):
        if name.startswith("cf_") and not name.endswith(("_dm", "_rk")):
            batch["tabular"][0, :, i] = 0.0

    legacy_model.eval()
    explicit_default.eval()
    with torch.no_grad():
        assert torch.equal(legacy_model(batch), explicit_default(batch))

    # nn_config accepts the new flags for solo_transformer, validates hstu_min_denom >= 1.0,
    # and rejects them for other architectures.
    cfg_ok = nn_config(Config({
        "nn": {
            "arch": "solo_transformer",
            "hstu_min_denom": 16.0,
            "nonzero_cf_coverage": True,
            "mask_cf_on_empty_hist": True,
        }
    }))
    assert cfg_ok["hstu_min_denom"] == 16.0
    assert cfg_ok["nonzero_cf_coverage"] is True
    assert cfg_ok["mask_cf_on_empty_hist"] is True

    for bad_denom in (0.99, 0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="hstu_min_denom"):
            nn_config(Config({"nn": {"arch": "solo_transformer", "hstu_min_denom": bad_denom}}))

    for arch in ("mono_neuromorphic", "feed_graph", "decoupled", "decoder"):
        for key, val in (("hstu_min_denom", 16.0), ("nonzero_cf_coverage", True), ("mask_cf_on_empty_hist", True)):
            with pytest.raises(ValueError, match=key):
                nn_config(Config({"nn": {"arch": arch, key: val}}))

    # predict_nn loads a legacy model.json (missing the 3 new fields) and runs cleanly.
    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "val", 4, 51)
    model_dir = tmp_path / "legacy_model"
    model_dir.mkdir()
    no_tab_params = {k: v for k, v in legacy_params.items() if k != "tabular_columns"}
    no_tab_params["tabular_columns"] = None
    no_tab_params["use_numeric_ple"] = False
    no_tab_model = build_model(no_tab_params)
    torch.save(no_tab_model.state_dict(), model_dir / "model.pt")
    (model_dir / "model.json").write_text(json.dumps({
        "type": "nn_ranker",
        "params": no_tab_params,
        "data": {"feature_version": "v1"},
        "tabular_columns": None,
        "attention_budget": 100000,
        "eval_batch_feeds": 4,
    }))
    preds = predict_nn(model_dir, "val", device="cpu")
    assert preds.height > 0 and np.isfinite(preds["score"].to_numpy()).all()
    load_embeddings.cache_clear()


def test_solo_hstu_min_denom_clamps_empty_history_cross_layer():
    with pytest.raises(ValueError, match="hstu_min_denom"):
        EventConditionedCrossLayer(width=16, heads=4, hybrid_hstu=True, hstu_min_denom=0.5)
    with pytest.raises(ValueError, match="hstu_min_denom"):
        SoloTransformerRanker(width=16, heads=4, hybrid_hstu=True, hstu_min_denom=0.5)

    torch.manual_seed(7)
    layer_1 = EventConditionedCrossLayer(width=16, heads=4, dropout=0.0, hybrid_hstu=True, hstu_min_denom=1.0).eval()
    layer_16 = EventConditionedCrossLayer(width=16, heads=4, dropout=0.0, hybrid_hstu=True, hstu_min_denom=16.0).eval()
    layer_16.load_state_dict(layer_1.state_dict())
    with torch.no_grad():
        layer_1.bias_cos.fill_(3.0)
        layer_16.bias_cos.fill_(3.0)

    b, q_len, k_len, width = 2, 5, 1 + 4 + 6, 16
    x = torch.randn(b, q_len, width) * 0.05
    kv = torch.randn(b, k_len, width)
    cos = torch.ones(b, q_len, k_len)
    same = torch.zeros(b, q_len, k_len)
    # h_count == 0: intents and H are masked; only node U (index 0) is unmasked (valid_cnt = 1).
    mask = torch.ones(b, 1, q_len, k_len, dtype=torch.bool)
    mask[:, :, :, 0] = False

    with torch.no_grad():
        out_1 = layer_1(x, kv, cos, same, mask, h_offset=5, h_recency_bucket=None, h_type=None, h_source=None)
        out_16 = layer_16(x, kv, cos, same, mask, h_offset=5, h_recency_bucket=None, h_type=None, h_source=None)
    assert torch.isfinite(out_16).all()
    assert out_16.norm().item() < out_1.norm().item()

    # When valid keys >= hstu_min_denom, outputs are identical.
    wide_mask = torch.zeros(b, 1, q_len, 20, dtype=torch.bool)
    with torch.no_grad():
        torch.manual_seed(99)
        kv_w = torch.randn(b, 20, width)
        cos_w = torch.ones(b, q_len, 20)
        same_w = torch.zeros(b, q_len, 20)
        wide_1 = layer_1(x, kv_w, cos_w, same_w, wide_mask, h_offset=5, h_recency_bucket=None, h_type=None, h_source=None)
        wide_16 = layer_16(x, kv_w, cos_w, same_w, wide_mask, h_offset=5, h_recency_bucket=None, h_type=None, h_source=None)
    assert torch.equal(wide_1, wide_16)

    # Full SoloTransformerRanker with h_count == 0 and hybrid_hstu=True.
    torch.manual_seed(13)
    m_1 = SoloTransformerRanker(
        width=16, heads=4, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        hybrid_hstu=True, hstu_min_denom=1.0,
    )
    m_16 = SoloTransformerRanker(
        width=16, heads=4, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        hybrid_hstu=True, hstu_min_denom=16.0,
    )
    m_16.load_state_dict(m_1.state_dict())
    with torch.no_grad():
        for m in (m_1, m_16):
            m.cross_layers[0].bias_cos.fill_(3.0)

    batch = make_batch(b=2, c=5, h=4, seed=23)
    batch["h_pad"].fill_(True)

    cross_outs = []
    h1 = m_1.cross_layers[0].register_forward_hook(lambda _m, _in, out: cross_outs.append(out.detach().clone()))
    h16 = m_16.cross_layers[0].register_forward_hook(lambda _m, _in, out: cross_outs.append(out.detach().clone()))
    try:
        m_1.eval()
        m_16.eval()
        with torch.no_grad():
            s_1 = m_1(batch)
            s_16 = m_16(batch)
        assert torch.isfinite(s_16).all() and torch.isfinite(cross_outs[1]).all()
        assert cross_outs[1].norm().item() < cross_outs[0].norm().item()
    finally:
        h1.remove()
        h16.remove()

    # Train forward + backward with h_len == 0 remains finite.
    zero_h_batch = make_batch(b=2, c=5, h=0, seed=29)
    m_16.train()
    logits, s_content = m_16(zero_h_batch, return_aux=True)
    assert torch.isfinite(logits).all() and torch.isfinite(s_content).all()
    (logits.sum() + 0.2 * s_content.sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in m_16.parameters() if p.grad is not None)


def test_solo_mask_cf_on_empty_hist():
    cols = MONO_TABULAR_COLUMNS
    cf_idx = [i for i, c in enumerate(cols) if c.startswith("cf_")]
    it_idx = [i for i, c in enumerate(cols) if c.startswith("it_")]
    t = len(cols)

    # 1) Direct AgingAwareTabularEncoder check in eval() and train().
    enc = AgingAwareTabularEncoder(
        cols, width=16, cf_dropout=0.0, it_dropout=0.0, gd1_dropout=0.0,
        mask_cf_on_empty_hist=True,
    )
    values = torch.rand(2, 6, t) * 10.0 + 1.0
    c_pad = torch.zeros(2, 6, dtype=torch.bool)
    h_empty = torch.tensor([True, False])

    for mode in (False, True):
        enc.train(mode)
        encoded, cov = enc.prepare_inputs(values, c_pad, h_empty=h_empty)
        clean, missing = encoded[:, :, :t], encoded[:, :, t:]
        # Empty history feed: all cf_* (including _dm/_rk) masked; cov[..., 1] == 0.0; it_* untouched.
        assert (missing[0, :, cf_idx] == 1.0).all()
        assert (clean[0, :, cf_idx] == 0.0).all()
        assert (cov[0, :, 1] == 0.0).all()
        assert (missing[0, :, it_idx] == 0.0).all()
        assert (cov[0, :, 0] == 1.0).all()
        torch.testing.assert_close(clean[0, :, it_idx], torch.log1p(values[0, :, it_idx]))
        # Non-empty history feed: cf_* kept intact; cov[..., 1] == 1.0.
        assert (missing[1, :, cf_idx] == 0.0).all()
        assert (cov[1, :, 1] == 1.0).all()

    # 2) Full SoloTransformerRanker in train() with empty_hist_prob=1.0 and in eval() with genuinely empty history.
    model = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        tabular_columns=cols, cf_dropout=0.0, it_dropout=0.0, gd1_dropout=0.0,
        empty_hist_prob=1.0, hist_event_dropout=0.0, mask_cf_on_empty_hist=True,
    )
    batch = _make_solo_batch(b=2, c=5, h=6, seed=31)
    batch["tabular"] = torch.rand_like(batch["tabular"]) * 10.0 + 1.0

    captured_enc, captured_cov = [], []
    h_in = model.tabular.input[0].register_forward_pre_hook(lambda _m, inp: captured_enc.append(inp[0].detach().clone()))
    h_tab = model.tabular.register_forward_hook(lambda _m, _in, out: captured_cov.append(out[1].detach().clone()))
    try:
        model.train()
        logits, s_content = model(batch, return_aux=True)
        assert torch.isfinite(logits).all() and torch.isfinite(s_content).all()
        enc_train, cov_train = captured_enc[-1], captured_cov[-1]
        assert (enc_train[:, :, [t + i for i in cf_idx]] == 1.0).all()
        assert (enc_train[:, :, cf_idx] == 0.0).all()
        assert (cov_train[:, :, 1] == 0.0).all()
        assert (enc_train[:, :, [t + i for i in it_idx]] == 0.0).all()
        assert (cov_train[:, :, 0] == 1.0).all()

        # In eval(): feed 0 has empty history, feed 1 keeps history.
        eval_batch = {k: v.clone() for k, v in batch.items()}
        eval_batch["h_pad"][0] = True
        model.eval()
        with torch.no_grad():
            out_eval = model(eval_batch)
        assert torch.isfinite(out_eval).all()
        enc_eval, cov_eval = captured_enc[-1], captured_cov[-1]
        assert (enc_eval[0, :, [t + i for i in cf_idx]] == 1.0).all()
        assert (enc_eval[0, :, cf_idx] == 0.0).all()
        assert (cov_eval[0, :, 1] == 0.0).all()
        assert (enc_eval[0, :, [t + i for i in it_idx]] == 0.0).all()
        assert (cov_eval[0, :, 0] == 1.0).all()
        assert (enc_eval[1, :, [t + i for i in cf_idx]] == 0.0).all()
        assert (cov_eval[1, :, 1] == 1.0).all()
    finally:
        h_in.remove()
        h_tab.remove()


def test_solo_nonzero_cf_coverage():
    cols = MONO_TABULAR_COLUMNS
    cf_idx = [i for i, c in enumerate(cols) if c.startswith("cf_")]
    t = len(cols)
    enc = AgingAwareTabularEncoder(
        cols, width=16, cf_dropout=0.0, it_dropout=0.0, gd1_dropout=0.0,
        nonzero_cf_coverage=True,
    ).eval()

    values = torch.rand(2, 5, t) * 5.0 + 1.0
    c_pad = torch.zeros(2, 5, dtype=torch.bool)
    # All raw cf_* == 0.0 (finite), while derived cf_*_rk == 0.5 > 0.0.
    for i in cf_idx:
        if cols[i].endswith("_dm"):
            values[:, :, i] = 0.0
        elif cols[i].endswith("_rk"):
            values[:, :, i] = 0.5
        else:
            values[:, :, i] = 0.0

    _, cov_all_zero = enc(values, c_pad)
    assert (cov_all_zero[..., 1] == 0.0).all()
    assert (cov_all_zero[..., 0] == 1.0).all()
    assert (cov_all_zero[..., 2] == 0.0).all()

    # With nonzero_cf_coverage=False on the same finite-zero batch, cov[..., 1] is 1.0.
    enc_legacy = AgingAwareTabularEncoder(
        cols, width=16, cf_dropout=0.0, it_dropout=0.0, gd1_dropout=0.0,
        nonzero_cf_coverage=False,
    ).eval()
    _, cov_legacy = enc_legacy(values, c_pad)
    assert (cov_legacy[..., 1] == 1.0).all()

    # Set cf_sum > 0.0 on specific rows and cf_own > 0.0 on another row; leave others 0.0 or NaN.
    cf_sum_i = cols.index("cf_sum")
    cf_own_i = cols.index("cf_own")
    values[0, 1, cf_sum_i] = 0.25
    values[1, 3, cf_sum_i] = 1.5
    values[1, 0, cf_own_i] = 1.0
    values[0, 4, cf_sum_i] = float("nan")

    _, cov_mixed = enc(values, c_pad)
    expected_has_cf = torch.tensor([
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 0.0],
    ])
    torch.testing.assert_close(cov_mixed[..., 1], expected_has_cf, atol=0.0, rtol=0.0)

    # Also verify through SoloTransformerRanker.
    model = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        tabular_columns=cols, cf_dropout=0.0, it_dropout=0.0, gd1_dropout=0.0,
        nonzero_cf_coverage=True,
    ).eval()
    batch = _make_solo_batch(b=2, c=5, h=6, seed=37)
    batch["tabular"] = values
    captured_cov = []
    handle = model.tabular.register_forward_hook(lambda _m, _in, out: captured_cov.append(out[1].detach().clone()))
    try:
        with torch.no_grad():
            scores = model(batch)
        assert torch.isfinite(scores).all()
        torch.testing.assert_close(captured_cov[0][..., 1], expected_has_cf, atol=0.0, rtol=0.0)
    finally:
        handle.remove()


def test_solo_modality_dropout_masks_floats_as_nan_for_numeric(monkeypatch):
    torch.manual_seed(41)
    model = SoloTransformerRanker(
        width=16, heads=4, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        hybrid_hstu=True, use_numeric_ple=True, tabular_columns=MONO_TABULAR_COLUMNS,
        empty_hist_prob=0.0, hist_event_dropout=0.0,
    ).train()
    # Non-zero numeric output weights so PLE features affect logits directly.
    with torch.no_grad():
        model.numeric.output.weight.normal_(std=0.2)
        model.numeric.output.bias.normal_(std=0.1)

    batch = _make_solo_batch(b=2, c=6, h=5, seed=43)
    batch["h_pad"][1] = True  # feed 0 has h_count > 0 (dropped); feed 1 has h_count == 0 (kept)

    captured_linear_floats = []
    captured_aug_floats = []
    captured_numeric = []
    orig_compute = solo_transformer.compute_feed_numeric_features

    def spy_compute(aug_batch, *args, **kwargs):
        captured_aug_floats.append(aug_batch["floats"].detach().clone())
        numeric, skip = orig_compute(aug_batch, *args, **kwargs)
        captured_numeric.append(numeric.detach().clone())
        return numeric, skip

    monkeypatch.setattr(solo_transformer, "compute_feed_numeric_features", spy_compute)
    h_floats = model.floats.register_forward_pre_hook(
        lambda _m, inp: captured_linear_floats.append(inp[0].detach().clone())
    )
    try:
        logits, s_content = model(batch, return_aux=True, modality_dropout=1.0)
    finally:
        h_floats.remove()

    assert torch.isfinite(logits).all() and torch.isfinite(s_content).all()
    (logits.sum() + 0.2 * s_content.sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    # Feed 0 (h_count > 0): linear floats are 0.0, aug_batch["floats"] are NaN, and numeric floats/dm/rk/gapcat are 0.0.
    assert (captured_linear_floats[0][0] == 0.0).all()
    assert torch.isnan(captured_aug_floats[0][0]).all()
    float_derived_cols = [*range(5), *range(15, 20), *range(28, 33), *range(41, 46)]
    assert (captured_numeric[0][0, :, float_derived_cols] == 0.0).all()

    # Feed 1 (h_count == 0): floats remain finite and untouched.
    torch.testing.assert_close(captured_linear_floats[0][1], batch["floats"][1])
    torch.testing.assert_close(captured_aug_floats[0][1], batch["floats"][1])

    # Equivalence with explicit NaN floats + zero user when all feeds have h_count > 0 (even with active numeric PLE).
    all_hist_batch = _make_solo_batch(b=2, c=6, h=5, seed=47)
    nan_zero_batch = {
        **all_hist_batch,
        "user": torch.zeros_like(all_hist_batch["user"]),
        "floats": torch.full_like(all_hist_batch["floats"], float("nan")),
    }
    with torch.no_grad():
        dropped = model(all_hist_batch, modality_dropout=1.0)
        expected = model(nan_zero_batch, modality_dropout=0.0)
    torch.testing.assert_close(dropped, expected, rtol=1e-5, atol=1e-5)


def test_solo_pos_tower_train_only_zero_init_and_gradients():
    torch.manual_seed(5)
    model = SoloTransformerRanker(
        width=16, heads=2, dropout=0.0, enc_layers=1, cross_layers=1, set_layers=1,
        num_intents=4, pair_metrics=2, pair_proj_dim=8, pair_gates=2,
        tabular_columns=MONO_TABULAR_COLUMNS, cf_dropout=0.0, it_dropout=0.0, gd1_dropout=0.0,
        empty_hist_prob=0.0, hist_event_dropout=0.0, use_pos_tower=True,
    )
    batch = _make_solo_batch(b=2, c=6, h=5, seed=7)
    pos = torch.tensor([[0, 3, 1, 5, 2, 4], [7, 0, 2, 9, 1, 3]])
    with_pos = {**batch, "pos": pos}

    # Zero-init keeps b_pos == 0 exactly, so train-mode outputs equal the no-pos run bitwise.
    model.train()
    logits_no, content_no = model(batch, return_aux=True)
    logits_pos, content_pos = model(with_pos, return_aux=True)
    torch.testing.assert_close(logits_pos, logits_no, rtol=0, atol=0)
    torch.testing.assert_close(content_pos, content_no, rtol=0, atol=0)

    # A trained tower changes the score only in train mode.
    with torch.no_grad():
        model.pos_tower[-1].weight.normal_(std=0.5)
        model.pos_tower[-1].bias.fill_(0.3)
    logits_shift, content_shift = model(with_pos, return_aux=True)
    assert not torch.allclose(logits_shift, logits_no, rtol=0, atol=0)
    assert not torch.allclose(content_shift, content_no, rtol=0, atol=0)

    model.eval()
    with torch.no_grad():
        eval_no = model(batch)
        eval_pos = model(with_pos)
        eval_other = model({**batch, "pos": pos.flip(1)})
    torch.testing.assert_close(eval_pos, eval_no, rtol=0, atol=0)
    torch.testing.assert_close(eval_other, eval_no, rtol=0, atol=0)

    # Gradients reach the tower; the eval path stays finite.
    model.train()
    logits, content = model(with_pos, return_aux=True)
    (logits.sum() + 0.2 * content.sum()).backward()
    for parameter in (model.pos_emb.weight, model.pos_feed_emb.weight, model.pos_tower[0].weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_read_feeds_train_positions_use_real_pos_and_never_for_val(tmp_path, monkeypatch):
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 4, 61)
    write_split(tmp_path / "competition", "val", 2, 62)
    train_paths = sorted((tmp_path / "competition" / "train" / "impressions").glob("*.parquet"))
    val_paths = sorted((tmp_path / "competition" / "val" / "impressions").glob("*.parquet"))

    # Train rows are shuffled inside a feed: `pos` (with gaps) is the display position, not the row index.
    frame = pl.read_parquet(train_paths[0])
    pos_lists = [[int(2 * i + 1) for i in range(len(row))] for row in frame["item_id"].to_list()]
    frame.with_columns(pl.Series("pos", pos_lists, dtype=pl.List(pl.Int16))).write_parquet(train_paths[0])

    block = nn_data.read_feeds(train_paths[:1], "train", include_train_pos=True)
    assert block.train_positions is not None
    np.testing.assert_array_equal(
        block.train_positions, np.concatenate([np.asarray(p, np.int64) for p in pos_lists])
    )
    sizes = np.diff(block.c_off)
    assert not np.array_equal(block.train_positions, np.concatenate([np.arange(n) for n in sizes]))

    # val never reads or exposes `pos`, even when explicitly asked.
    assert nn_data.read_feeds(val_paths, "val", include_train_pos=True).train_positions is None
    assert nn_data.read_feeds(train_paths[:1], "train").train_positions is None

    batch = nn_data.collate(block, np.arange(len(block)))
    assert "pos" in batch and batch["pos"].dtype == np.int64
    for i, size in enumerate(sizes):
        np.testing.assert_array_equal(batch["pos"][i, :size], block.train_positions[block.c_off[i]:block.c_off[i + 1]])
        assert (batch["pos"][i, size:] == 0).all()
    load_embeddings.cache_clear()


def test_nn_config_use_pos_tower_is_solo_only():
    params = nn_config(Config({"nn": {"arch": "solo_transformer", "use_pos_tower": True}}))
    assert params["use_pos_tower"] is True
    assert nn_config(Config({"nn": {"arch": "solo_transformer"}}))["use_pos_tower"] is False
    for arch in ("mono_neuromorphic", "feed_graph", "decoupled", "decoder"):
        with pytest.raises(ValueError, match="use_pos_tower"):
            nn_config(Config({"nn": {"arch": arch, "use_pos_tower": True}}))


def test_select_feeds_matches_offsets_and_keeps_order(tmp_path, monkeypatch):
    from test_nn_ranker import write_split

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "val", 6, 81)
    val_paths = sorted((tmp_path / "competition" / "val" / "impressions").glob("*.parquet"))
    block = nn_data.read_feeds(val_paths, "val")
    subset = nn_data.select_feeds(block, np.array([4, 1, 3]))

    np.testing.assert_array_equal(subset.feed_id, block.feed_id[[4, 1, 3]])
    np.testing.assert_array_equal(np.diff(subset.c_off), np.diff(block.c_off)[[4, 1, 3]])
    np.testing.assert_array_equal(np.diff(subset.h_off), np.diff(block.h_off)[[4, 1, 3]])
    for i, k in enumerate([4, 1, 3]):
        np.testing.assert_array_equal(subset.floats[subset.c_off[i]:subset.c_off[i + 1]],
                                      block.floats[block.c_off[k]:block.c_off[k + 1]])
        np.testing.assert_array_equal(subset.item_id[subset.c_off[i]:subset.c_off[i + 1]],
                                      block.item_id[block.c_off[k]:block.c_off[k + 1]])
        np.testing.assert_array_equal(subset.target[subset.c_off[i]:subset.c_off[i + 1]],
                                      block.target[block.c_off[k]:block.c_off[k + 1]])
    assert subset.table is block.table
    assert subset.train_positions is None
    load_embeddings.cache_clear()


def test_nn_val_cv_oof_and_fold_averaging(tmp_path, monkeypatch):
    from test_nn_ranker import write_split
    from avito_rank.training.nn import build_model

    monkeypatch.setenv("AVITO_DATA_DIR", str(tmp_path / "competition"))
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path / "work"))
    load_embeddings.cache_clear()
    write_split(tmp_path / "competition", "train", 8, 71)
    write_split(tmp_path / "competition", "val", 6, 72)
    write_split(tmp_path / "competition", "test", 2, 73, with_target=False)

    model_params = {
        "arch": "solo_transformer", "width": 8, "heads": 2, "dropout": 0.0,
        "enc_layers": 1, "cross_layers": 1, "set_layers": 1, "num_intents": 2,
        "pair_metrics": 2, "pair_proj_dim": 4, "pair_gates": 2,
        "hybrid_hstu": False, "hstu_min_denom": 1.0, "candidate_attention": True,
        "use_numeric_ple": False, "tabular_columns": None,
        "cf_dropout": 0.0, "it_dropout": 0.0, "gd1_dropout": 0.0,
        "empty_hist_prob": 0.0, "hist_event_dropout": 0.0,
        "nonzero_cf_coverage": False, "mask_cf_on_empty_hist": False,
        "use_pos_tower": False,
    }
    torch.manual_seed(3)
    init_model = build_model(model_params)
    (tmp_path / "init").mkdir()
    torch.save(init_model.state_dict(), tmp_path / "init" / "model.pt")

    cfg = Config({
        "_path": str(tmp_path / "cv.py"), "update_readme": False,
        "experiment": {"id": "E-test-nn-cv", "seed": 5, "baseline": ""},
        "data": {"feature_version": "v1"},
        "nn": {
            **{k: v for k, v in model_params.items() if k != "arch"},
            "arch": "solo_transformer", "loss": "listwise_softmax", "use_tabular": False,
            "init_weights": str(tmp_path / "init" / "model.pt"),
            "val_cv_folds": 2, "val_cv_epochs": 1, "batch_feeds": 2, "eval_batch_feeds": 2,
            "max_steps": 2, "warmup": 1, "workers": 0, "device": "cpu", "ema": None,
        },
        "hooks": [],
    })
    train(cfg)

    run = tmp_path / "work" / "runs" / "E-test-nn-cv"
    meta = json.loads((run / "model" / "model.json").read_text())
    assert meta["type"] == "nn_cv" and meta["folds"] == 2
    assert sorted(p.name for p in (run / "model").glob("fold_*.pt")) == ["fold_0.pt", "fold_1.pt"]
    saved = pl.read_parquet(run / "val_pred.parquet")
    assert saved["feed_id"].n_unique() == 6 and saved["score"].is_finite().all()

    # Honest OOF: each val feed is scored by its held-out fold model, so predict_nn(oof=True)
    # must reproduce the training OOF predictions exactly.
    oof = predict_nn(run / "model", "val", device="cpu", oof=True)
    joined = saved.join(oof.rename({"score": "again"}), on=["feed_id", "item_id"], validate="1:1")
    assert joined.height == saved.height
    np.testing.assert_allclose(joined["score"].to_numpy(), joined["again"].to_numpy(), atol=1e-5)

    # Test uses the mean of per-feed z-scores of both fold models.
    test = predict_nn(run / "model", "test", device="cpu")
    assert test.height > 0 and test["score"].is_finite().all()
    per_feed = test.group_by("feed_id").agg(pl.col("score").mean().alias("m"))
    assert per_feed["m"].abs().max() < 1e-5

    # --oof is val-only.
    with pytest.raises(ValueError, match="split='val'"):
        predict_nn(run / "model", "test", device="cpu", oof=True)

    # One fold is not a CV split.
    with pytest.raises(ValueError, match="val_cv_folds"):
        nn_config(Config({"nn": {"arch": "solo_transformer", "val_cv_folds": 1}}))
    load_embeddings.cache_clear()


