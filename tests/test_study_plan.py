from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from shanghai_hotel_data import cleaning, price_pipeline, storage
from shanghai_hotel_data.flyai import (
    FlyAIFatalError,
    FlyAIRiskControlError,
)
from shanghai_hotel_data.price_pipeline import (
    archive_legacy_data,
    collect_study,
    load_query_blocks,
    load_target_dates,
    validate_study_label,
)
from shanghai_hotel_data.settings import load_project_config


def _hotel_payload(shid: str = "1001", price: str | None = "¥500") -> dict[str, object]:
    item: dict[str, object] = {
        "shId": shid,
        "name": f"测试酒店{shid}",
        "address": "上海市测试路",
        "longitude": 121.5,
        "latitude": 31.2,
    }
    if price is not None:
        item["price"] = price
    return {"data": {"itemList": [item]}}


class FakeFlyAIClient:
    retry_count = 0

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.arguments: list[dict[str, object]] = []

    def search_hotels(self, **kwargs: object) -> dict[str, object]:
        self.calls += 1
        self.arguments.append(kwargs)
        if self.fail_on_call == self.calls:
            raise RuntimeError("模拟中断")
        return _hotel_payload()


def _write_inputs(
    data_dir: Path, target_path: Path, attraction_count: int = 1
) -> None:
    processed = data_dir / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "attraction_id": f"A{index}",
                "attraction_name": f"景点{index}",
            }
            for index in range(1, attraction_count + 1)
        ]
    ).to_csv(processed / "attractions.csv", index=False)
    checkin = pd.Timestamp("2099-09-25")
    pd.DataFrame(
        [
            {
                "checkin_date": checkin.date().isoformat(),
                "date_type": "test",
                "label": "测试",
                "analysis_group": "test",
                "weekday_name": "星期五",
                "is_holiday": "false",
            }
        ]
    ).to_csv(target_path, index=False)


def _blocks(count: int = 2) -> list[dict[str, str]]:
    available = [
        ("sort_distance_asc", "distance_asc", ""),
        ("sort_rate_desc", "rate_desc", ""),
        ("sort_price_asc", "price_asc", ""),
        ("sort_price_desc", "price_desc", ""),
        ("sort_no_rank", "no_rank", ""),
        ("stars_1_2_distance_asc", "distance_asc", "1,2"),
        ("stars_3_distance_asc", "distance_asc", "3"),
        ("stars_4_distance_asc", "distance_asc", "4"),
        ("stars_5_distance_asc", "distance_asc", "5"),
    ]
    return [
        {
            "query_block": block_id,
            "query_sort": query_sort,
            "hotel_stars": stars,
        }
        for block_id, query_sort, stars in available[:count]
    ]


def _config(
    attraction_count: int = 1,
    *,
    target: int = 1,
    block_count: int = 2,
) -> dict[str, object]:
    return {
        "flyai_destination_name": "上海",
        "flyai_hotel_types": "酒店",
        "flyai_max_results_per_query": 10,
        "target_priced_observations": target,
        "request_interval_seconds": 0,
        "request_batch_size": 0,
        "request_batch_pause_seconds": 0,
        "risk_control_cooldown_seconds": 600,
        "attractions": [
            {"attraction_id": f"A{i}", "name": f"景点{i}"}
            for i in range(1, attraction_count + 1)
        ],
        "query_blocks": _blocks(block_count),
    }


def _patch_data_dirs(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    for module in (price_pipeline, cleaning, storage):
        monkeypatch.setattr(module, "DATA_DIR", data_dir)


def test_official_config_has_six_attractions_42_dates_and_252_contexts() -> None:
    config = load_project_config()
    dates = load_target_dates()
    blocks = load_query_blocks(config)

    assert len(config["attractions"]) == 6
    assert config["attractions"][-1]["attraction_id"] == "SH_HAPPY_VALLEY"
    assert config["attractions"][-1]["name"] == "上海欢乐谷"
    assert len(dates) == 42
    assert dates["checkin_date"].is_unique
    assert len(config["attractions"]) * len(dates) == 252
    assert [block["query_block"] for block in blocks] == [
        "sort_distance_asc",
        "sort_rate_desc",
        "sort_price_asc",
        "sort_price_desc",
        "sort_no_rank",
        "stars_1_2_distance_asc",
        "stars_3_distance_asc",
        "stars_4_distance_asc",
        "stars_5_distance_asc",
    ]
    assert dates.loc[
        dates["checkin_date"].astype(str).eq("2026-09-20"), "date_type"
    ].iloc[0] == "adjusted_workday"


def test_study_label_validation() -> None:
    assert validate_study_label("cross_section_2026_summer")
    with pytest.raises(ValueError):
        validate_study_label("../bad label")


def test_target_is_checked_only_after_full_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "dates.csv"
    _write_inputs(data_dir, target_path, attraction_count=2)
    _patch_data_dirs(monkeypatch, data_dir)

    client = FakeFlyAIClient()
    result = collect_study(
        client,
        _config(2, target=1, block_count=2),
        study_label="study",
        target_dates_path=target_path,
    )

    assert client.calls == 2
    assert result["completed_blocks"] == 1
    assert result["status"] == "target_met"
    assert result["contexts_per_block"] == 2


def test_interrupted_study_resumes_without_repeating_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "dates.csv"
    _write_inputs(data_dir, target_path, attraction_count=2)
    _patch_data_dirs(monkeypatch, data_dir)

    with pytest.raises(RuntimeError, match="模拟中断"):
        collect_study(
            FakeFlyAIClient(fail_on_call=2),
            _config(2, target=2, block_count=1),
            study_label="study",
            target_dates_path=target_path,
        )

    resumed = FakeFlyAIClient()
    result = collect_study(
        resumed,
        _config(2, target=2, block_count=1),
        study_label="study",
        target_dates_path=target_path,
    )
    exposures = pd.read_csv(data_dir / "interim" / "search_exposures_raw.csv")

    assert resumed.calls == 1
    assert result["resumed_contexts"] == 1
    assert len(exposures) == 2


def test_unmet_target_enters_next_block_and_stops_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "dates.csv"
    _write_inputs(data_dir, target_path)
    _patch_data_dirs(monkeypatch, data_dir)

    class SortHotelClient(FakeFlyAIClient):
        def search_hotels(self, **kwargs: object) -> dict[str, object]:
            self.calls += 1
            self.arguments.append(kwargs)
            shid = "1001" if kwargs["sort"] == "distance_asc" else "1002"
            return _hotel_payload(shid)

    client = SortHotelClient()
    result = collect_study(
        client,
        _config(target=2, block_count=3),
        study_label="study",
        target_dates_path=target_path,
    )
    block_metrics = pd.read_csv(data_dir / "processed" / "query_blocks.csv")

    assert client.calls == 2
    assert result["completed_blocks"] == 2
    assert result["canonical_priced_observations"] == 2
    assert block_metrics["new_canonical_observations"].tolist() == [1, 1]
    assert [call["sort"] for call in client.arguments] == [
        "distance_asc",
        "rate_desc",
    ]


def test_all_nine_blocks_exhaust_with_nonpassing_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "dates.csv"
    _write_inputs(data_dir, target_path)
    _patch_data_dirs(monkeypatch, data_dir)

    client = FakeFlyAIClient()
    result = collect_study(
        client,
        _config(target=99, block_count=9),
        study_label="study",
        target_dates_path=target_path,
    )

    assert client.calls == 9
    assert result["completed_blocks"] == 9
    assert result["status"] == "exhausted_below_target"
    assert result["canonical_priced_observations"] == 1


def test_risk_control_waits_repeatedly_then_retries_same_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "dates.csv"
    _write_inputs(data_dir, target_path)
    _patch_data_dirs(monkeypatch, data_dir)
    sleeps: list[float] = []
    monkeypatch.setattr(price_pipeline.time, "sleep", sleeps.append)

    class TwiceRiskControlled(FakeFlyAIClient):
        def search_hotels(self, **kwargs: object) -> dict[str, object]:
            self.calls += 1
            if self.calls <= 2:
                raise FlyAIRiskControlError("模拟风控")
            return _hotel_payload()

    client = TwiceRiskControlled()
    result = collect_study(
        client,
        _config(target=1, block_count=1),
        study_label="study",
        target_dates_path=target_path,
    )
    manifest = json.loads(
        (data_dir / "interim" / "study_runs" / "study.json").read_text(
            encoding="utf-8"
        )
    )

    assert client.calls == 3
    assert sleeps == [600, 600]
    assert manifest["risk_control_events"] == 2
    assert result["status"] == "target_met"


def test_fatal_error_stops_without_sleeping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "dates.csv"
    _write_inputs(data_dir, target_path)
    _patch_data_dirs(monkeypatch, data_dir)
    sleeps: list[float] = []
    monkeypatch.setattr(price_pipeline.time, "sleep", sleeps.append)

    class FatalClient(FakeFlyAIClient):
        def search_hotels(self, **kwargs: object) -> dict[str, object]:
            self.calls += 1
            raise FlyAIFatalError("鉴权失败")

    with pytest.raises(FlyAIFatalError, match="鉴权失败"):
        collect_study(
            FatalClient(),
            _config(block_count=1),
            study_label="study",
            target_dates_path=target_path,
        )
    assert sleeps == []


def test_plan_hash_rejects_changed_configuration_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "dates.csv"
    _write_inputs(data_dir, target_path, attraction_count=2)
    _patch_data_dirs(monkeypatch, data_dir)
    config = _config(2, target=2, block_count=1)

    with pytest.raises(RuntimeError, match="模拟中断"):
        collect_study(
            FakeFlyAIClient(fail_on_call=2),
            config,
            study_label="study",
            target_dates_path=target_path,
        )
    changed = {**config, "flyai_hotel_types": "客栈"}
    with pytest.raises(RuntimeError, match="避免混采"):
        collect_study(
            FakeFlyAIClient(),
            changed,
            study_label="study",
            target_dates_path=target_path,
        )


def test_expired_date_stops_before_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "dates.csv"
    _write_inputs(data_dir, target_path)
    frame = pd.read_csv(target_path)
    frame["checkin_date"] = "2020-01-01"
    frame["weekday_name"] = "星期三"
    frame.to_csv(target_path, index=False)
    _patch_data_dirs(monkeypatch, data_dir)
    client = FakeFlyAIClient()

    with pytest.raises(RuntimeError, match="不会自动改日期"):
        collect_study(
            client,
            _config(block_count=1),
            study_label="study",
            target_dates_path=target_path,
        )
    assert client.calls == 0


def test_legacy_snapshot_data_is_archived_without_deletion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "interim" / "flyai_runs").mkdir(parents=True)
    (data_dir / "interim" / "search_observations_raw.csv").write_text(
        "snapshot_label\nsnapshot_1\n", encoding="utf-8"
    )
    (data_dir / "processed").mkdir()
    (data_dir / "processed" / "hotels.csv").write_text(
        "flyai_shid\n1001\n", encoding="utf-8"
    )
    (data_dir / "logs").mkdir()
    (data_dir / "logs" / "pipeline.log").write_text("old", encoding="utf-8")
    (data_dir / "shanghai_hotel_prices.sqlite").write_bytes(b"legacy")
    monkeypatch.setattr(price_pipeline, "DATA_DIR", data_dir)

    result = archive_legacy_data()
    archive = data_dir / "archive" / "legacy_snapshot_1_20260726"

    assert result["archived"] is True
    assert (archive / "interim" / "search_observations_raw.csv").exists()
    assert (archive / "processed" / "hotels.csv").exists()
    assert (archive / "logs" / "pipeline.log").exists()
    assert (archive / "shanghai_hotel_prices.sqlite").exists()
    assert not (data_dir / "processed" / "hotels.csv").exists()
