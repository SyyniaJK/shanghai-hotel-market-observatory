from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from shanghai_hotel_data import quality
from shanghai_hotel_data.price_pipeline import load_target_dates


def test_quality_report_accepts_complete_two_snapshot_dataset(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    processed = data_dir / "processed"
    manifests = data_dir / "interim" / "flyai_runs"
    processed.mkdir(parents=True)
    manifests.mkdir(parents=True)
    monkeypatch.setattr(quality, "DATA_DIR", data_dir)

    attractions = pd.DataFrame(
        [
            {"attraction_id": f"A{i}", "attraction_name": f"景点{i}"}
            for i in range(1, 6)
        ]
    )
    target_dates = load_target_dates()
    observations: list[dict[str, object]] = []
    hotels: list[dict[str, object]] = []
    for hotel_index in range(1, 6):
        hotels.append(
            {
                "hotel_id": f"H{hotel_index}",
                "flyai_shid": str(1000 + hotel_index),
                "hotel_name": f"酒店{hotel_index}",
            }
        )
    for snapshot, collected in (
        ("snapshot_1", "2026-07-25T20:00:00+08:00"),
        ("snapshot_2", "2026-07-26T20:00:00+08:00"),
    ):
        for attraction in attractions.to_dict("records"):
            for target in target_dates.to_dict("records"):
                for hotel_index in range(1, 6):
                    observations.append(
                        {
                            "search_observation_id": (
                                f"{snapshot}-{attraction['attraction_id']}-"
                                f"{target['checkin_date']}-{hotel_index}"
                            ),
                            "snapshot_label": snapshot,
                            "collected_at": collected,
                            "attraction_id": attraction["attraction_id"],
                            "checkin_date": target["checkin_date"],
                            "checkout_date": (
                                target["checkin_date"] + pd.Timedelta(days=1)
                            ),
                            "flyai_shid": str(1000 + hotel_index),
                            "hotel_name": f"酒店{hotel_index}",
                            "address": "上海市测试路",
                            "longitude": 121.5,
                            "latitude": 31.2,
                            "search_rank": hotel_index,
                            "display_price": 500 + hotel_index,
                            "price_visible": True,
                            "price_basis": "flyai_search_display_price",
                        }
                    )
        contexts = {
            f"context-{index}": {"row_count": 5} for index in range(120)
        }
        started = (
            "2026-07-25T20:00:00+08:00"
            if snapshot == "snapshot_1"
            else "2026-07-26T20:00:00+08:00"
        )
        (manifests / f"{snapshot}.json").write_text(
            json.dumps(
                {
                    "snapshot_label": snapshot,
                    "status": "finalized",
                    "started_at": started,
                    "contexts": contexts,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    attractions.to_csv(processed / "attractions.csv", index=False)
    pd.DataFrame(hotels).to_csv(processed / "hotels.csv", index=False)
    pd.DataFrame(observations).to_csv(
        processed / "search_observations.csv", index=False
    )
    pd.DataFrame(
        columns=[
            "attraction_id",
            "checkin_date",
            "flyai_shid",
            "visibility_change",
        ]
    ).to_csv(processed / "search_changes.csv", index=False)

    report = quality.build_quality_report()

    assert report["status"] == "passed"
    assert report["counts"]["search_observations"] == 1200
    assert report["counts"]["priced_observations"] == 1200
    assert report["metrics"]["snapshot_interval_hours"] == 24
    assert report["metrics"]["critical_field_completeness_percent"] == 100
    assert all(report["acceptance_criteria"].values())
