from __future__ import annotations

import pandas as pd

from shanghai_hotel_data.cli import build_parser
from shanghai_hotel_data.research import (
    _hotel_type_group,
    _expand_visibility_trials,
    _json_safe,
    _price_outlier_bounds,
    _to_bool,
    load_analysis_config,
)


def test_analysis_contract_has_five_questions_and_twelve_figures() -> None:
    config = load_analysis_config()

    assert len(config["research_questions"]) == 5
    assert len(config["charts"]) == 12
    assert {
        int(chart["chart_id"].split("_", maxsplit=1)[0])
        for chart in config["charts"]
    } == set(range(1, 13))


def test_hotel_type_group_uses_amap_typecode() -> None:
    assert _hotel_type_group("100105") == "经济型连锁酒店"
    assert _hotel_type_group("100000|100102") == "五星级宾馆"
    assert _hotel_type_group(None) == "其他/未匹配"


def test_bool_normalization_is_explicit() -> None:
    values = pd.Series(["true", "0", "YES", None, "unknown"])

    assert _to_bool(values).tolist() == [True, False, True, False, False]


def test_price_outlier_bounds_use_iqr() -> None:
    lower, upper = _price_outlier_bounds(
        pd.Series([100, 200, 300, 400, 500]),
        multiplier=1.5,
    )

    assert lower == -100.0
    assert upper == 700.0


def test_cli_exposes_research_analysis_stages() -> None:
    args = build_parser().parse_args(
        ["research-analysis", "--stage", "visibility"]
    )

    assert args.stage == "visibility"


def test_visibility_trials_expand_binomial_counts() -> None:
    frame = pd.DataFrame(
        {
            "planned_checkin_dates": [4, 3],
            "appeared_checkin_dates": [3, 1],
            "flyai_shid": ["h1", "h2"],
        }
    )

    expanded = _expand_visibility_trials(frame)

    assert len(expanded) == 7
    assert expanded.groupby("flyai_shid")["was_visible"].sum().to_dict() == {
        "h1": 3,
        "h2": 1,
    }


def test_json_safe_replaces_non_finite_numbers() -> None:
    assert _json_safe({"missing": float("nan"), "infinite": float("inf")}) == {
        "missing": None,
        "infinite": None,
    }
