from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from shanghai_hotel_data import quality
from shanghai_hotel_data.price_pipeline import load_target_dates
from shanghai_hotel_data.settings import load_project_config


def test_quality_report_accepts_complete_cross_section_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    processed = data_dir / "processed"
    manifests = data_dir / "interim" / "study_runs"
    processed.mkdir(parents=True)
    manifests.mkdir(parents=True)
    monkeypatch.setattr(quality, "DATA_DIR", data_dir)

    config = load_project_config()
    attractions = pd.DataFrame(
        [
            {
                "attraction_id": item["attraction_id"],
                "attraction_name": item["name"],
            }
            for item in config["attractions"]
        ]
    )
    target_dates = load_target_dates()
    hotel_count_per_scene = 6
    observations: list[dict[str, object]] = []
    exposures: list[dict[str, object]] = []
    hotels: dict[str, dict[str, object]] = {}
    for attraction in attractions.to_dict("records"):
        for target in target_dates.to_dict("records"):
            for index in range(hotel_count_per_scene):
                shid = f"{attraction['attraction_id']}-{index}"
                hotels[shid] = {
                    "hotel_id": f"H-{shid}",
                    "flyai_shid": shid,
                    "hotel_name": f"酒店{shid}",
                }
                common = {
                    "study_label": "cross_section_2026_summer",
                    "attraction_id": attraction["attraction_id"],
                    "checkin_date": target["checkin_date"],
                    "flyai_shid": shid,
                    "collected_at": "2026-07-26T03:00:00+08:00",
                    "hotel_name": f"酒店{shid}",
                    "address": "上海市测试路",
                    "longitude": 121.5,
                    "latitude": 31.2,
                    "display_price": 500 + index,
                    "price_visible": True,
                    "price_basis": "flyai_search_display_price",
                }
                observations.append(
                    {
                        **common,
                        "search_observation_id": (
                            f"O-{attraction['attraction_id']}-"
                            f"{target['checkin_date']}-{index}"
                        ),
                    }
                )
                exposures.append(
                    {
                        **common,
                        "search_exposure_id": (
                            f"E-{attraction['attraction_id']}-"
                            f"{target['checkin_date']}-{index}"
                        ),
                        "query_block": "sort_distance_asc",
                    }
                )

    contexts = {
        f"context-{index}": {"row_count": hotel_count_per_scene}
        for index in range(252)
    }
    (manifests / "cross_section_2026_summer.json").write_text(
        json.dumps(
            {
                "study_label": "cross_section_2026_summer",
                "status": "target_met",
                "expected_contexts_per_block": 252,
                "blocks": {
                    "sort_distance_asc": {
                        "status": "finalized",
                        "contexts": contexts,
                    },
                    "sort_rate_desc": {
                        "status": "pending",
                        "contexts": {},
                    },
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    attractions.to_csv(processed / "attractions.csv", index=False)
    pd.DataFrame(hotels.values()).to_csv(
        processed / "hotels.csv", index=False
    )
    pd.DataFrame(observations).to_csv(
        processed / "search_observations.csv", index=False
    )
    pd.DataFrame(exposures).to_csv(
        processed / "search_exposures.csv", index=False
    )

    report = quality.build_quality_report()

    assert report["status"] == "passed"
    assert report["counts"]["search_observations"] == 1512
    assert report["counts"]["priced_observations"] == 1512
    assert report["counts"]["started_query_blocks"] == 1
    assert report["metrics"]["critical_field_completeness_percent"] == 100
    assert all(report["acceptance_criteria"].values())


def test_quality_report_marks_below_target_as_needs_attention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "processed").mkdir(parents=True)
    monkeypatch.setattr(quality, "DATA_DIR", data_dir)

    report = quality.build_quality_report()

    assert report["status"] == "needs_attention"
    assert (
        report["acceptance_criteria"][
            "at_least_1500_deduplicated_priced_observations"
        ]
        is False
    )
