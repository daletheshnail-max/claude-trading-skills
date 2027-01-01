"""Bubble-O-Meter phase boundaries, Minsky labels, and CLI score parsing.

The recommended action changes at 4/5, 8/9, and 12/13. A score outside 0-2
still moves the total, and an unknown indicator still counts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from bubble_scorer import BubbleScorer

SCRIPT = Path(__file__).resolve().parents[1] / "bubble_scorer.py"


def _scores(**overrides: int) -> dict[str, int]:
    base = {
        "mass_penetration": 0,
        "media_saturation": 0,
        "new_accounts": 0,
        "new_issuance": 0,
        "leverage": 0,
        "price_acceleration": 0,
        "valuation_disconnect": 0,
        "breadth_expansion": 0,
    }
    base.update(overrides)
    return base


def test_phase_boundaries_change_the_recommended_action():
    scorer = BubbleScorer()

    normal = scorer.calculate_score(_scores(mass_penetration=2, media_saturation=2))
    assert normal["total_score"] == 4
    assert normal["phase"] == "正常域"
    assert normal["risk_level"] == "低"
    assert normal["max_score"] == 16
    assert normal["percentage"] == 25.0

    caution = scorer.calculate_score(_scores(mass_penetration=2, media_saturation=2, leverage=1))
    assert caution["total_score"] == 5
    assert caution["phase"] == "警戒域"
    assert caution["risk_level"] == "中"

    still_caution = scorer.calculate_score(
        _scores(mass_penetration=2, media_saturation=2, leverage=2, new_accounts=2)
    )
    assert still_caution["total_score"] == 8
    assert still_caution["phase"] == "警戒域"

    mania = scorer.calculate_score(
        _scores(
            mass_penetration=2,
            media_saturation=2,
            leverage=2,
            new_accounts=2,
            new_issuance=1,
        )
    )
    assert mania["total_score"] == 9
    assert mania["phase"] == "熱狂域"
    assert mania["risk_level"] == "高"

    still_mania = scorer.calculate_score(
        _scores(
            mass_penetration=2,
            media_saturation=2,
            leverage=2,
            new_accounts=2,
            new_issuance=2,
            price_acceleration=2,
        )
    )
    assert still_mania["total_score"] == 12
    assert still_mania["phase"] == "熱狂域"

    critical = scorer.calculate_score(
        _scores(
            mass_penetration=2,
            media_saturation=2,
            leverage=2,
            new_accounts=2,
            new_issuance=2,
            price_acceleration=2,
            valuation_disconnect=1,
        )
    )
    assert critical["total_score"] == 13
    assert critical["phase"] == "臨界域"
    assert critical["risk_level"] == "極めて高"
    assert "ショート" in critical["recommended_action"]


def test_minsky_phase_needs_the_matching_indicator_pair():
    scorer = BubbleScorer()

    early = scorer.calculate_score(_scores(media_saturation=1, price_acceleration=1, leverage=2))
    assert early["total_score"] == 4
    assert early["minsky_phase"].startswith("Displacement/Early Boom")

    boom = scorer.calculate_score(
        _scores(media_saturation=1, price_acceleration=1, leverage=2, new_accounts=1)
    )
    assert boom["total_score"] == 5
    assert boom["minsky_phase"] == "Boom (拡張期)"

    caution_without_pair = scorer.calculate_score(_scores(leverage=2, new_accounts=2, new_issuance=1))
    assert caution_without_pair["total_score"] == 5
    assert caution_without_pair["minsky_phase"].startswith("Displacement/Early Boom")

    euphoria = scorer.calculate_score(
        _scores(
            mass_penetration=2,
            media_saturation=2,
            leverage=2,
            new_accounts=2,
            new_issuance=1,
        )
    )
    assert euphoria["total_score"] == 9
    assert euphoria["minsky_phase"].startswith("Euphoria")

    late_boom = scorer.calculate_score(
        _scores(
            mass_penetration=1,
            media_saturation=2,
            leverage=2,
            new_accounts=2,
            new_issuance=2,
        )
    )
    assert late_boom["total_score"] == 9
    assert late_boom["minsky_phase"].startswith("Late Boom/Early Euphoria")

    peak = scorer.calculate_score(
        _scores(
            mass_penetration=2,
            media_saturation=2,
            leverage=2,
            new_accounts=2,
            new_issuance=2,
            price_acceleration=2,
            valuation_disconnect=1,
        )
    )
    assert peak["total_score"] == 13
    assert peak["minsky_phase"].startswith("Peak Euphoria/Profit Taking")

    critical_without_mass = scorer.calculate_score(
        _scores(
            mass_penetration=1,
            media_saturation=2,
            leverage=2,
            new_accounts=2,
            new_issuance=2,
            price_acceleration=2,
            valuation_disconnect=2,
        )
    )
    assert critical_without_mass["total_score"] == 13
    assert critical_without_mass["minsky_phase"].startswith("Euphoria")


def test_out_of_range_and_unknown_scores_still_move_the_total():
    scorer = BubbleScorer()
    scores = _scores(mass_penetration=3)
    scores["not_an_indicator"] = 2

    result = scorer.calculate_score(scores)
    assert result["total_score"] == 5
    assert result["percentage"] == 31.2
    assert result["phase"] == "警戒域"

    details = {row["indicator"]: row for row in result["detailed_indicators"]}
    assert details["大衆浸透度"]["score"] == 3
    assert details["大衆浸透度"]["status"] == "🟢低"
    assert details["not_an_indicator"]["indicator"] == "not_an_indicator"
    assert details["not_an_indicator"]["status"] == "🔴高"


def test_cli_json_scores_and_rejects_bad_input():
    ok = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--scores",
            json.dumps(_scores(mass_penetration=2, media_saturation=2)),
            "--output",
            "json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0
    payload = json.loads(ok.stdout)
    assert payload["total_score"] == 4
    assert payload["phase"] == "正常域"

    bad_json = subprocess.run(
        [sys.executable, str(SCRIPT), "--scores", "{", "--output", "json"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_json.returncode == 1
    assert "無効なJSON" in bad_json.stdout

    missing = subprocess.run(
        [sys.executable, str(SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 1
    assert "--manual" in missing.stdout
