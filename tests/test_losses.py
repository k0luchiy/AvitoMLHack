import pytest

torch = pytest.importorskip("torch")

from avito_rank.losses import ListMLE, ListwiseSoftmax, MaskedBCE  # noqa: E402


@pytest.mark.parametrize("loss_cls", [ListMLE, ListwiseSoftmax, MaskedBCE])
def test_loss_prefers_correct_order_and_ignores_padding(loss_cls):
    targets = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    padding = torch.tensor([[False, False, False, True]])
    good = torch.tensor([[3.0, 0.0, -1.0, 100.0]])  # padded slot has a huge score
    bad = torch.tensor([[-1.0, 0.0, 3.0, 100.0]])
    loss = loss_cls()
    torch.manual_seed(0)
    assert loss(good, targets, padding) < loss(bad, targets, padding)
    assert torch.isfinite(loss(good, targets, padding))
