import numpy as np
import polars as pl
import pytest
import torch

from avito_rank.core.config import Config
from avito_rank.losses.listwise import ListwiseSoftmax
from avito_rank.nn.tabm import BatchEnsembleLinear, TabMRanker, fit_bins, piecewise_linear
from avito_rank.training.tabm import _Feeds, _padded, tabm_config


def test_piecewise_linear_basis():
    edges = torch.tensor([0.0, 1.0, 2.0])
    out = piecewise_linear(torch.tensor([-1.0, 0.5, 3.0]), edges)
    expected = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    torch.testing.assert_close(out, expected)


def test_fit_bins_handles_constant_and_sparse_columns():
    edges = fit_bins(np.full(100, 3.0, np.float32), bins=16)
    assert len(edges) == 2 and edges[0] < edges[1]
    edges = fit_bins(np.random.default_rng(0).normal(size=10_000).astype(np.float32), bins=16)
    assert len(edges) == 17 and np.all(np.diff(edges) > 0)


def test_batch_ensemble_shapes_and_diversity():
    layer = BatchEnsembleLinear(3, 5, k=7)
    out = layer(torch.randn(4, 3))
    assert out.shape == (4, 7, 5)
    assert not torch.allclose(out[:, 0], out[:, 1])


def test_tabm_scores_are_mean_of_adapters_and_roundtrip(tmp_path):
    bins = [np.linspace(0, 1, 17, dtype=np.float32), np.linspace(-1, 1, 17, dtype=np.float32)]
    model = TabMRanker(bins, n_numeric=2, k=4, hidden=(8,), dropout=0.0,
                       cat_index=2, numeric_index=[0, 1])
    features = ["f1", "f2", "category_id"]
    x = torch.randn(9, 3)
    x[:, 2] = torch.randint(0, 54, (9,)).float()
    all_scores = model.forward_all(x)
    assert all_scores.shape == (9, 4)
    torch.testing.assert_close(model(x), all_scores.mean(1))
    model.save(tmp_path, features)
    loaded = TabMRanker.load(tmp_path)
    assert loaded.features == features
    np.testing.assert_allclose(loaded.predict(x.numpy()), model.predict(x.numpy()), rtol=1e-6)


def test_feeds_and_padded_batches():
    feed = np.array([1, 1, 2, 2, 2])
    feeds = _Feeds(feed)
    assert feeds.sizes.tolist() == [2, 3]
    scores = torch.randn(5, 4)
    target = torch.tensor([1, 0, 1, 0, 0], dtype=torch.float32)
    padded, labels, mask = _padded(scores, target, np.array([2, 3]))
    assert padded.shape == (2, 3, 4) and mask.sum() == 1
    loss = ListwiseSoftmax()(padded[:, :, 0], labels, mask)
    assert torch.isfinite(loss)


def test_tabm_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown keys"):
        tabm_config(Config(tabm={"nope": 1}))
