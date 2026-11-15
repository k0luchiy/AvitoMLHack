import numpy as np

from avito_rank.features import blocks
from avito_rank.features.base import FeedContext


def test_embedding_pca_produces_per_candidate_columns(tmp_path, monkeypatch):
    features = tmp_path / "features"
    features.mkdir()
    rng = np.random.default_rng(0)
    np.savez(
        features / "embedding_pca_v1.npz",
        components=rng.normal(size=(16, 128)).astype(np.float32),
        mean=rng.normal(size=128).astype(np.float32),
    )
    monkeypatch.setattr(blocks, "work_dir", lambda: tmp_path)

    table = np.eye(3, 128, dtype=np.int8)
    row = {"item_id__embedding_idx": [0, 1, -1], "user_embedding": [1] * 128}
    out = blocks.EmbeddingPCA().compute(FeedContext(row, table))

    assert list(out) == [f"pca_prod_{index:02d}" for index in range(16)]
    assert all(values.shape == (3,) for values in out.values())
    assert all(np.isfinite(values).all() for values in out.values())
