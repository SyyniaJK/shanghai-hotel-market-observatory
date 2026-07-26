from __future__ import annotations

import json
import math

from shanghai_hotel_data.cli import build_parser
from shanghai_hotel_data.result_validation import (
    _direction,
    _effect_pct,
    validate_research_results,
)
from shanghai_hotel_data.web_export import (
    WEB_FILES,
    export_web_data,
    validate_web_exports,
)


def test_effect_percent_conversion_for_log_outcome() -> None:
    assert math.isclose(
        _effect_pct(
            math.log(1.25),
            outcome="log_display_price",
            increment=1.0,
        ),
        25.0,
    )
    assert (
        _effect_pct(
            10.0,
            outcome="display_price",
            increment=1.0,
        )
        is None
    )
    assert _direction(-0.1) == "negative"


def test_stage_d_completes_twelve_checks() -> None:
    result = validate_research_results()

    assert result["sensitivity_checks_completed"] == 12
    assert result["all_model_designs_full_rank"] is True
    assert result["claims_with_evidence"] == 5


def test_stage_e_exports_strict_json_package(tmp_path) -> None:
    result = export_web_data(tmp_path)
    validation = validate_web_exports(tmp_path)
    expected_rows = {
        "overview.json": 10,
        "price_by_attraction_date.json": 252,
        "price_by_date_group.json": 6,
        "hotel_profiles.json": 99,
        "hotel_map.json": 87,
        "visibility.json": 113,
        "model_price_coefficients.json": 8,
        "model_visibility_coefficients.json": 5,
        "quality_summary.json": 32,
        "metadata.json": 9,
    }

    assert result["files_written"] == len(WEB_FILES) == 10
    assert validation["status"] == "passed"
    for filename in WEB_FILES:
        value = json.loads((tmp_path / filename).read_text(encoding="utf-8"))
        assert value["schema_version"] == "1.0.0"
        assert value["row_count"] == expected_rows[filename]


def test_cli_exposes_stage_d_and_e_commands() -> None:
    parser = build_parser()

    assert parser.parse_args(["validate-results"]).func.__name__ == (
        "command_validate_results"
    )
    assert parser.parse_args(["export-web-data"]).func.__name__ == (
        "command_export_web_data"
    )
    assert parser.parse_args(["complete-stage-de"]).func.__name__ == (
        "command_complete_stage_de"
    )
