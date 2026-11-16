import polars as pl
import pytest

from avito_rank.features.tabular import add_count_ratios


def test_count_ratios_normalize_by_history_length_and_handle_empty_history():
    frame = pl.DataFrame({
        "hist_len": [10, 0],
        "h_cnt_t1": [5, 0],
        "h_n06": [2, 0],
        "u_n": [4, 0],
    })
    out = add_count_ratios(frame)
    assert out["h_cnt_t1_frac"].to_list() == pytest.approx([0.5, 0.0])
    assert out["h_n06_frac"].to_list() == pytest.approx([0.2, 0.0])
    assert out["u_n_frac"].to_list() == pytest.approx([0.4, 0.0])


def test_count_ratios_require_hist_len():
    with pytest.raises(ValueError, match="hist_len"):
        add_count_ratios(pl.DataFrame({"h_cnt_t1": [1]}))
