import polars as pl
import pytest

from avito_rank.features.context import add_context_gaps


def frame() -> pl.DataFrame:
    return pl.DataFrame({
        "feed_id": [1, 1, 1, 1, 2, 2, 3, 3, 3, 3],
        "item_id": [10, 11, 12, 13, 20, 21, 30, 31, 32, 33],
        "category_id": [1, 1, 1, 2, 1, 1, 2, 2, 1, 1],
        "f1": [0.1, 0.3, None, 0.5, 0.2, float("nan"), 0.4, 0.4, None, float("nan")],
    })


def assert_values(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        if want is None:
            assert got is None
        else:
            assert got == pytest.approx(want, abs=1e-6)


def test_category_gap_is_relative_to_the_category_leader():
    out = add_context_gaps(frame(), ["f1"], "category").sort(["feed_id", "item_id"])
    assert_values(out["f1_gapcat"].to_list(), [-0.2, 0.0, None, 0.0, 0.0, None, 0.0, 0.0, None, None])


def test_feed_gap_is_relative_to_the_feed_leader():
    out = add_context_gaps(frame(), ["f1"], "feed").sort(["feed_id", "item_id"])
    assert_values(out["f1_gapfeed"].to_list(), [-0.4, -0.2, None, 0.0, 0.0, None, 0.0, 0.0, None, None])


def test_both_scopes_and_ties():
    out = add_context_gaps(frame(), ["f1"], "both")
    assert {"f1_gapcat", "f1_gapfeed"} <= set(out.columns)
    # equal values tie for the leader: every gap is zero, not order-dependent
    ties = out.filter(pl.col("feed_id") == 3, pl.col("category_id") == 2)
    assert ties["f1_gapcat"].to_list() == [0.0, 0.0]


def test_row_order_does_not_change_the_gaps():
    shuffled = frame().sample(fraction=1.0, shuffle=True, seed=7)
    out = add_context_gaps(shuffled, ["f1"], "both").sort(["feed_id", "item_id"])
    expected = add_context_gaps(frame(), ["f1"], "both").sort(["feed_id", "item_id"])
    for column in ("f1_gapcat", "f1_gapfeed"):
        assert_values(out[column].to_list(), expected[column].to_list())


def test_missing_column_and_bad_scope_are_rejected():
    with pytest.raises(ValueError, match="missing"):
        add_context_gaps(frame(), ["does_not_exist"], "category")
    with pytest.raises(ValueError, match="context_gap_scope"):
        add_context_gaps(frame(), ["f1"], "feed_and_category")
