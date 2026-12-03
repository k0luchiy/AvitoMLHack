import numpy as np
import pytest

torch = pytest.importorskip("torch")

from avito_rank.nn.components import feed_numeric_values
from avito_rank.nn.solo_transformer import SoloTransformerRanker
from avito_rank.training.masked_f123 import (
    MaskedF123,
    _shuffle_users,
    attach_head,
    masked_mse,
)

from test_solo_transformer import _make_solo_batch


def test_percentiles_ignore_padding_and_missing_values_and_average_ties():
    strategy = MaskedF123(1.0, 0.1, 0.1, 42)
    values = torch.tensor([[
        [2.0, float("nan"), 6.0, 17.0, 19.0],
        [1.0, 2.0, float("inf"), 18.0, 20.0],
        [2.0, float("nan"), 9.0, 21.0, 23.0],
        [100.0, 100.0, 100.0, 0.0, 0.0],
    ]])
    batch = dict(floats=values, c_pad=torch.tensor([[False, False, False, True]]))
    masked, targets, valid = strategy.prepare(batch)

    assert masked["floats"][..., :3].isnan().all()
    torch.testing.assert_close(masked["floats"][..., 3:], values[..., 3:])
    torch.testing.assert_close(targets[0], torch.tensor([
        [0.75, 0.0, 0.0], [0.0, 0.5, 0.0], [0.75, 0.0, 1.0], [0.0, 0.0, 0.0],
    ]))
    assert valid[0].tolist() == [[True, False, True], [True, True, False], [True, False, True], [False] * 3]
    assert values[0, 0, 0] == 2.0
    prediction = targets.clone().requires_grad_()
    assert masked_mse(prediction, targets, valid).item() == 0.0
    masked_mse(prediction, targets, torch.zeros_like(valid)).backward()
    assert torch.isfinite(prediction.grad).all()
    with pytest.raises(ValueError, match="cached tabular"):
        strategy.prepare({**batch, "tabular": values})


def test_masking_removes_feature_shortcuts_and_keeps_auxiliary_gradients():
    strategy = MaskedF123(0.5, 0.1, 0.1, 42)
    batch = _make_solo_batch(cols=None)
    changed = {**batch, "floats": batch["floats"].clone()}
    changed["floats"][..., :3] = -0.37 * changed["floats"][..., :3] + 13
    masked, targets, valid = strategy.prepare(batch, force_mask=True)
    masked_changed, _, _ = strategy.prepare(changed, force_mask=True)
    torch.testing.assert_close(feed_numeric_values(masked), feed_numeric_values(masked_changed), equal_nan=True)

    model = SoloTransformerRanker(width=16, heads=2, enc_layers=1, cross_layers=1, set_layers=1, num_intents=2)
    state_before = torch.random.get_rng_state()
    attach_head(model)
    torch.testing.assert_close(torch.random.get_rng_state(), state_before)
    model.eval()
    scores, content, features = model(masked, return_candidate_features=True)
    base_scores, base_content = model(masked, return_aux=True)
    torch.testing.assert_close(scores, base_scores)
    torch.testing.assert_close(content, base_content)
    loss = masked_mse(model.f123_head(features), targets, valid)
    loss.backward()
    assert model.f123_head.weight.grad is not None
    assert model.item.weight.grad is not None
    assert torch.isfinite(model.item.weight.grad).all()


def test_holdout_and_shuffle_are_stable_and_never_swap_with_same_user():
    strategy = MaskedF123(0.25, 0.1, 0.2, 42)
    users = np.array([0, -1, 17, 24, 29, 17, 40, 40, 30, 45, 17], dtype=np.int64)
    held = strategy.holdout_users(users)
    np.testing.assert_array_equal(held, np.concatenate([strategy.holdout_users(chunk) for chunk in np.array_split(users, 3)]))
    np.testing.assert_array_equal(strategy.training_users(users), ~held)
    assert not held[:2].any()
    recipients, donors = _shuffle_users(users, 42)
    np.testing.assert_array_equal(np.sort(recipients), np.sort(donors))
    assert (users[recipients] != users[donors]).all()
    assert (users[recipients] > 0).all()
    assert not len(_shuffle_users(np.array([1, 1, 1, 0]), 42)[0])
