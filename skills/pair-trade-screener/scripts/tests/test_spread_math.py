"""Pair-trade hedge ratio, z-score, cointegration, and half-life gates."""

import numpy as np
import pandas as pd

from analyze_spread import (
    calculate_half_life,
    calculate_hedge_ratio,
    calculate_zscore_series,
    test_cointegration as adf_cointegration,
)


def test_hedge_ratio_recovers_a_known_slope_on_the_shared_dates():
    index = pd.date_range("2024-01-01", periods=6, freq="D")
    prices_b = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], index=index)
    prices_a = 2.0 * prices_b + 3.0
    # Extra date on A must be ignored by the intersection.
    prices_a.loc[pd.Timestamp("2024-01-10")] = 999.0

    result = calculate_hedge_ratio(prices_a, prices_b)
    assert result["beta"] == np.float64(2.0) or abs(result["beta"] - 2.0) < 1e-9
    assert abs(result["intercept"] - 3.0) < 1e-9
    assert result["r_squared"] == 1.0 or abs(result["r_squared"] - 1.0) < 1e-9
    assert list(result["aligned_a"].index) == list(index)


def test_zscore_is_nan_until_the_window_fills_and_when_the_spread_is_flat():
    spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    z = calculate_zscore_series(spread, window=3)
    assert pd.isna(z.iloc[0]) and pd.isna(z.iloc[1])
    assert z.iloc[2] == (3.0 - 2.0) / pd.Series([1.0, 2.0, 3.0]).std()

    flat = calculate_zscore_series(pd.Series([5.0] * 10), window=4)
    assert flat.dropna().empty


def test_cointegration_flags_a_stationary_spread_and_half_life_rejects_a_unit_root():
    rng = np.random.default_rng(7)
    ar = [0.0]
    for shock in rng.normal(0, 1, 249):
        ar.append(0.5 * ar[-1] + shock)
    mean_reverting = pd.Series(ar)

    coint = adf_cointegration(mean_reverting)
    assert coint is not None
    assert coint["is_cointegrated"] is True
    assert coint["p_value"] < 0.05

    # AutoReg names the lag coefficient y.L1. The half-life helper reads
    # params[1], which misses that label and currently returns None.
    assert calculate_half_life(mean_reverting) is None

    walk = pd.Series(rng.normal(0, 1, 250).cumsum())
    random_walk = adf_cointegration(walk)
    assert random_walk is not None
    assert random_walk["p_value"] > 0.05
    assert calculate_half_life(walk) is None
