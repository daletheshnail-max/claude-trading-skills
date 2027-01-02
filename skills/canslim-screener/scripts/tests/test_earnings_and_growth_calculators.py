"""CANSLIM C and A calculators decide whether a name clears the earnings gates."""

from calculators.earnings_calculator import (
    calculate_quarterly_growth,
    detect_earnings_acceleration,
    score_current_earnings,
)
from calculators.growth_calculator import calculate_annual_growth, score_annual_growth


def _quarters(latest_eps, year_ago_eps, latest_rev, year_ago_rev, extras=None):
    rows = [
        {"date": "2024-06-30", "eps": latest_eps, "revenue": latest_rev},
        {"date": "2024-03-31", "eps": 1.0, "revenue": 100},
        {"date": "2023-12-31", "eps": 1.0, "revenue": 100},
        {"date": "2023-09-30", "eps": 1.0, "revenue": 100},
        {"date": "2023-06-30", "eps": year_ago_eps, "revenue": year_ago_rev},
    ]
    if extras:
        rows[0].update(extras)
    return rows


def test_quarterly_growth_needs_five_quarters_and_compares_index_zero_to_index_four():
    short = calculate_quarterly_growth(_quarters(1.2, 1.0, 120, 100)[:4])
    assert short["score"] == 0
    assert "5 quarters" in short["error"]

    # Index 1 is a decoy. YoY must use the year-ago quarter at index 4.
    rows = _quarters(1.50, 1.00, 130, 100)
    rows[1]["eps"] = 9.99
    rows[1]["revenue"] = 999
    result = calculate_quarterly_growth(rows)
    assert result["latest_qtr_eps_growth"] == 50.0
    assert result["latest_qtr_revenue_growth"] == 30.0
    assert result["year_ago_eps"] == 1.00
    assert result["score"] == 100


def test_current_earnings_score_boundaries_require_both_eps_and_revenue():
    assert score_current_earnings(50, 25) == 100
    assert score_current_earnings(50, 24.9) == 80
    assert score_current_earnings(30, 15) == 80
    assert score_current_earnings(29.9, 15) == 60
    assert score_current_earnings(18, 10) == 60
    assert score_current_earnings(18, 9.9) == 40
    assert score_current_earnings(10, 0) == 40
    assert score_current_earnings(9.9, 50) == 0
    assert score_current_earnings(-5, 20) == 0


def test_quarterly_growth_handles_missing_fields_zero_revenue_and_turnaround_eps():
    missing_eps = calculate_quarterly_growth(_quarters(None, 1.0, 120, 100))
    assert missing_eps["score"] == 0
    assert missing_eps["error"] == "EPS data missing or invalid"

    diluted = _quarters(None, None, 120, 100)
    diluted[0]["epsdiluted"] = 1.2
    diluted[4]["netIncomePerShare"] = 1.0
    assert calculate_quarterly_growth(diluted)["latest_eps"] == 1.2

    zero_rev = calculate_quarterly_growth(_quarters(1.2, 1.0, 120, 0))
    assert zero_rev["score"] == 0
    assert zero_rev["error"] == "Revenue data missing or invalid"

    # A reported EPS of 0 is falsy, so the extractor treats it as missing
    # and never reaches the turnaround branch that caps growth at 999.9.
    zero_year_ago = calculate_quarterly_growth(_quarters(1.0, 0.0, 120, 100))
    assert zero_year_ago["score"] == 0
    assert zero_year_ago["error"] == "EPS data missing or invalid"

    recovered = calculate_quarterly_growth(_quarters(0.5, -1.0, 110, 100))
    # (0.5 - -1.0) / abs(-1.0) = 150%
    assert recovered["latest_qtr_eps_growth"] == 150.0


def test_quality_warning_fires_when_revenue_lags_eps_by_half_after_twenty_percent():
    lagging = calculate_quarterly_growth(_quarters(1.30, 1.00, 110, 100))
    assert lagging["latest_qtr_eps_growth"] == 30.0
    assert lagging["latest_qtr_revenue_growth"] == 10.0
    assert lagging["quality_warning"] is not None

    matched = calculate_quarterly_growth(_quarters(1.30, 1.00, 120, 100))
    assert matched["quality_warning"] is None


def test_earnings_acceleration_needs_six_quarters_and_a_five_point_move():
    rows = [
        {"eps": 1.30},
        {"eps": 1.10},
        {"eps": 1.00},
        {"eps": 1.00},
        {"eps": 1.00},
        {"eps": 1.00},
    ]
    assert detect_earnings_acceleration(rows[:5])["trend"] == "unknown"

    faster = detect_earnings_acceleration(rows)
    assert faster["recent_growth"] == 30.0
    assert faster["prior_growth"] == 10.0
    assert faster["trend"] == "accelerating"

    rows[0]["eps"] = 1.04
    rows[1]["eps"] = 1.20
    slower = detect_earnings_acceleration(rows)
    assert slower["trend"] == "decelerating"

    rows[0]["eps"] = 1.12
    rows[1]["eps"] = 1.10
    stable = detect_earnings_acceleration(rows)
    assert stable["trend"] == "stable"


def _years(eps_values, revenue_values):
    # API order is most recent first.
    return [
        {"date": f"202{3-i}-12-31", "eps": eps, "revenue": rev}
        for i, (eps, rev) in enumerate(zip(eps_values, revenue_values))
    ]


def test_annual_growth_defaults_to_neutral_when_short_and_rejects_non_positive_eps():
    short = calculate_annual_growth(_years([2, 1.5, 1.2], [200, 150, 120]))
    assert short["score"] == 50
    assert "4 years" in short["error"]

    negative = calculate_annual_growth(_years([2.0, 1.5, -0.1, 1.0], [200, 160, 140, 100]))
    assert negative["score"] == 0
    assert "Negative or zero EPS" in negative["error"]


def test_annual_growth_score_bands_stability_bonus_and_revenue_penalty():
    assert score_annual_growth(40, 40, True) == 100
    assert score_annual_growth(40, 40, False) == 90
    assert score_annual_growth(30, 30, False) == 70
    assert score_annual_growth(25, 25, False) == 50
    assert score_annual_growth(15, 15, False) == 30
    assert score_annual_growth(14.9, 15, True) == 10
    # Revenue CAGR below half of EPS CAGR cuts the base by 20% before the bonus.
    assert score_annual_growth(40, 10, False) == 72
    assert score_annual_growth(40, 10, True) == 82

    # 1.00 -> 3.00 is well above the 40% CAGR band even after binary rounding.
    strong = calculate_annual_growth(_years([3.0, 2.0, 1.5, 1.0], [300, 200, 150, 100]))
    assert strong["eps_cagr_3yr"] > 40
    assert strong["stability"] == "stable"
    assert strong["score"] == 100
    assert strong["eps_values"] == [1.0, 1.5, 2.0, 3.0]

    erratic = calculate_annual_growth(_years([3.0, 1.2, 1.5, 1.0], [300, 200, 150, 100]))
    assert erratic["stability"] == "erratic"
    assert erratic["score"] == 90

    zero_start_rev = calculate_annual_growth(_years([3.0, 2.0, 1.5, 1.0], [300, 200, 150, 0]))
    assert zero_start_rev["revenue_cagr_3yr"] == 0
    assert zero_start_rev["quality_warning"] is not None
