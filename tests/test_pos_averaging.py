"""H-007: scores of a `pos_feature` model averaged over several inference positions."""
import numpy as np
import polars as pl

from avito_rank.features.tabular import load_table, pos_averaged, pos_inference_values


def fake_predict(X):  # score depends on f1 and non-linearly on pos (column 1)
    return X[:, 0] + np.sqrt(X[:, 1]) * X[:, 0]


def test_average_over_positions_in_place():
    features = ["f1", "pos"]
    X = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    cfg = {"pos_feature": True, "pos_inference_value": [0, 4, 16]}
    got = pos_averaged(fake_predict, features, cfg)(X)
    expected = np.mean([X[:, 0] + np.sqrt(p) * X[:, 0] for p in (0, 4, 16)], axis=0)
    assert np.allclose(got, expected)
    assert (X[:, 1] == 0).all()  # left at the first value
    readonly = X.copy()
    readonly.flags.writeable = False
    assert np.allclose(pos_averaged(fake_predict, features, cfg)(readonly), expected)


def test_single_value_or_no_pos_feature_is_unchanged():
    assert pos_averaged(fake_predict, ["f1", "pos"], {"pos_feature": True, "pos_inference_value": 5}) is fake_predict
    assert pos_averaged(fake_predict, ["f1"], {"pos_feature": False, "pos_inference_value": [0, 5]}) is fake_predict
    assert pos_inference_values({"pos_inference_value": [0, 10]}) == [0, 10]
    assert pos_inference_values({}) == [0]


def test_val_table_gets_the_first_value(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    folder = tmp_path / "features" / "t" / "val"
    folder.mkdir(parents=True)
    pl.DataFrame({"feed_id": [1, 1], "timestamp": [0, 0], "user_id": [1, 1], "item_id": [1, 2], "category_id": [1, 1],
                  "f1": [0.1, 0.2], "target": pl.Series([0, 1], dtype=pl.Int8)}).write_parquet(folder / "0000.parquet")
    table = load_table("val", {"feature_version": "t", "context": False, "pos_feature": True,
                               "pos_inference_value": [10, 20]})
    assert "pos" in table.features and table.frame["pos"].to_list() == [10, 10]
