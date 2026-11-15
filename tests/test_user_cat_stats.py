import polars as pl
import pytest

from avito_rank.features.item_stats import msk_timestamp
from avito_rank.features.tabular import load_table
from avito_rank.features.user_cat_stats import CATEGORY_PRIOR, COLUMNS, USER_PRIOR, compute_user_cat_stats


def _feeds():
    return pl.LazyFrame({
        "user_id": [7, 7, 0],
        "category_id": [[1, 1, 2], [1, 3], [1, 1]],
        "target": [[1, 0, 0], [0, 1], [1, 1]],
    }, schema={"user_id": pl.Int32, "category_id": pl.List(pl.Int8), "target": pl.List(pl.Int8)})


def test_rates_lift_share_and_unknown_user_dropped():
    stats = compute_user_cat_stats(_feeds()).sort("category_id")
    assert stats.columns == ["user_id", "category_id", *COLUMNS]
    assert stats["user_id"].to_list() == [7, 7, 7]  # user 0 is not used, also not in the prior
    prior = 2 / 5
    user_ctr = (2 + USER_PRIOR * prior) / (5 + USER_PRIOR)
    cat1 = stats.row(0, named=True)
    ctr1 = (1 + CATEGORY_PRIOR * user_ctr) / (3 + CATEGORY_PRIOR)
    assert cat1["uc_ctr"] == pytest.approx(ctr1)
    assert cat1["uc_lift"] == pytest.approx(ctr1 / user_ctr)
    assert cat1["uc_share"] == pytest.approx(3 / 5)
    assert cat1["uc_n"] == pytest.approx(3 * 1e6 / 2)  # per million feeds of the window (2 known-user feeds)
    assert cat1["u_n"] == pytest.approx(5 * 1e6 / 2)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    late = msk_timestamp("2026-09-18")
    for split, users in (("train", [7, 8]), ("val", [7, 0])):
        folder = tmp_path / "features" / "t" / split
        folder.mkdir(parents=True)
        pl.DataFrame({
            "feed_id": [1, 1, 2], "timestamp": [late] * 3, "user_id": pl.Series([users[0], users[0], users[1]], dtype=pl.Int32),
            "item_id": [5, 6, 5], "category_id": pl.Series([1, 2, 1], dtype=pl.Int8), "f1": [0.1, 0.2, 0.3],
            "target": pl.Series([1, 0, 0], dtype=pl.Int8),
        }).write_parquet(folder / "0000.parquet")
    out = tmp_path / "user_cat_stats"
    out.mkdir()
    table = pl.DataFrame({"user_id": pl.Series([7, 9], dtype=pl.Int64), "category_id": pl.Series([1, 1], dtype=pl.Int64),
                          **{c: [1.0, 2.0] for c in COLUMNS}})
    table.write_parquet(out / "until_2026-09-15.parquet")
    table.with_columns(pl.col(COLUMNS) * 10).write_parquet(out / "full.parquet")


def test_train_rows_must_start_after_the_window(cache):
    with pytest.raises(ValueError, match="own labels"):
        load_table("train", {"feature_version": "t", "context": False, "user_cat_stats": True,
                             "item_stats_until": "2026-09-15", "train_from": "2026-09-14"})


def test_join_until_for_train_full_for_val(cache):
    cfg = {"feature_version": "t", "context": False, "user_cat_stats": True, "item_stats_until": "2026-09-15",
           "train_from": "2026-09-17"}
    train, val = load_table("train", cfg), load_table("val", cfg)
    assert "uc_ctr" in train.features and train.features == val.features
    assert train.frame.sort("feed_id", "item_id")["uc_ctr"].to_list() == [1.0, None, None]  # (7,1); (7,2) and user 8 unseen
    assert val.frame.sort("feed_id", "item_id")["uc_ctr"].to_list() == [10.0, None, None]  # user 0 never matched
