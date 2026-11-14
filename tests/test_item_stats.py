import polars as pl
import pytest

from avito_rank.features.item_stats import COLUMNS, compute_stats, msk_timestamp
from avito_rank.features.tabular import load_table

DAY = 86400


def test_msk_timestamp_is_midnight_moscow():
    assert msk_timestamp("2026-09-17") == 1789592400  # 2026-09-16T21:00:00Z


def test_compute_stats_rates_and_normalisation():
    feeds = pl.LazyFrame({
        "item_id": [[1, 2], [1, 3]], "target": [[1, 0], [0, 0]], "pos": [[0, 12], [3, 1]],
    }, schema={"item_id": pl.List(pl.Int32), "target": pl.List(pl.Int8), "pos": pl.List(pl.Int16)})
    base = pl.DataFrame({"pos": pl.Series([0, 1, 3, 12], dtype=pl.Int16), "base_rate": [0.5, 0.1, 0.1, 0.1]})
    stats = compute_stats(feeds, base).sort("item_id")
    assert stats.columns == ["item_id", *COLUMNS]
    row = stats.row(0, named=True)
    assert row["it_n"] == pytest.approx(1e6)        # 2 impressions per 2 feeds
    assert row["it_pos"] == pytest.approx(0.5e6)
    assert row["it_pos_mean"] == pytest.approx(1.5)
    assert row["it_top10"] == pytest.approx(1.0)
    assert row["it_ctr_debiased"] == pytest.approx((1 + 2) / (0.6 + 2))
    assert stats.row(1, named=True)["it_top10"] == 0.0


def write(folder, timestamps, item_ids):
    folder.mkdir(parents=True)
    n = len(item_ids)
    pl.DataFrame({
        "feed_id": [i // 2 for i in range(n)], "timestamp": [timestamps[i // 2] for i in range(n)],
        "user_id": [7] * n, "item_id": item_ids, "category_id": [1] * n, "f1": [0.1 * i for i in range(n)],
        "target": pl.Series([1, 0] * (n // 2), dtype=pl.Int8),
    }).write_parquet(folder / "0000.parquet")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AVITO_WORK_DIR", str(tmp_path))
    early, late = msk_timestamp("2026-09-10"), msk_timestamp("2026-09-18")
    write(tmp_path / "features" / "t" / "train", [early, late, late + DAY], [1, 2, 1, 3, 2, 4])
    write(tmp_path / "features" / "t" / "val", [late + 5 * DAY], [1, 9])
    stats_dir = tmp_path / "item_stats"
    stats_dir.mkdir()
    table = pl.DataFrame({"item_id": pl.Series([1, 2], dtype=pl.Int64), **{c: [1.0, 2.0] for c in COLUMNS}})
    table.write_parquet(stats_dir / "until_2026-09-15.parquet")
    table.with_columns(pl.col(COLUMNS) * 10).write_parquet(stats_dir / "full.parquet")


def test_train_date_window_keeps_whole_feeds(cache):
    cfg = {"feature_version": "t", "context": False, "train_from": "2026-09-17", "train_until": "2026-09-19"}
    frame = load_table("train", cfg).frame
    assert frame["feed_id"].unique().to_list() == [1]
    assert load_table("val", cfg).frame.height == 2  # window applies to train only


def test_item_stats_require_train_rows_after_the_stats_window(cache):
    with pytest.raises(ValueError, match="own labels"):
        load_table("train", {"feature_version": "t", "context": False, "item_stats": True,
                             "item_stats_until": "2026-09-15"})


def test_item_stats_join_train_window_and_full_for_val(cache):
    cfg = {"feature_version": "t", "context": True, "context_columns": ["f1", "it_ctr"],
           "item_stats": True, "item_stats_until": "2026-09-15", "train_from": "2026-09-17"}
    train, val = load_table("train", cfg), load_table("val", cfg)
    assert train.features == val.features and "it_ctr_rk" in train.features
    assert train.frame.sort("feed_id", "item_id")["it_ctr"].to_list() == [1.0, None, 2.0, None]
    assert val.frame["it_ctr"].to_list() == [10.0, None]
    assert val.frame["it_n"].to_list() == [10.0, 0.0]  # unseen item: zero impressions, unknown CTR


def test_eval_item_stats_until_gives_val_the_older_table(cache):
    cfg = {"feature_version": "t", "context": False, "item_stats": True, "item_stats_until": "2026-09-15",
           "train_from": "2026-09-17", "eval_item_stats_until": "2026-09-15"}
    assert load_table("val", cfg).frame["it_ctr"].to_list() == [1.0, None]  # until table, not full (10.0)
    train = load_table("train", cfg).frame.sort("feed_id", "item_id")
    assert train["it_ctr"].to_list() == [1.0, None, 2.0, None]  # train rows unchanged
