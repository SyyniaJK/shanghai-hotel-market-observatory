from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from shanghai_hotel_data import cleaning, database, price_pipeline, storage
from shanghai_hotel_data.flyai import FlyAIRiskControlError
from shanghai_hotel_data.price_pipeline import (
    collect_prices,
    load_target_dates,
    validate_snapshot_label,
)


def _hotel_payload(price: str | None = "¥500") -> dict[str, object]:
    item: dict[str, object] = {
        "shId": "1001",
        "name": "测试酒店",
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

    def search_hotels(self, **kwargs: object) -> dict[str, object]:
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise RuntimeError("模拟中断")
        return _hotel_payload()


def _write_inputs(data_dir: Path, target_path: Path, attraction_count: int = 2) -> None:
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
                "weekday_name": {
                    0: "星期一",
                    1: "星期二",
                    2: "星期三",
                    3: "星期四",
                    4: "星期五",
                    5: "星期六",
                    6: "星期日",
                }[checkin.weekday()],
                "is_holiday": "false",
            }
        ]
    ).to_csv(target_path, index=False)


def _config() -> dict[str, object]:
    return {
        "flyai_destination_name": "上海",
        "flyai_hotel_types": "酒店",
        "flyai_sort": "distance_asc",
        "flyai_max_results_per_query": 10,
        "request_interval_seconds": 0,
        "minimum_snapshot_interval_hours": 0,
        "maximum_snapshot_interval_hours": 1000000,
    }


def test_target_dates_are_unique_and_match_2400_maximum_plan() -> None:
    dates = load_target_dates()
    assert len(dates) == 24
    assert dates["checkin_date"].is_unique
    assert 5 * len(dates) * 2 * 10 == 2400


def test_snapshot_label_validation() -> None:
    assert validate_snapshot_label("snapshot_2") == "snapshot_2"
    with pytest.raises(ValueError):
        validate_snapshot_label("../bad label")


def test_interrupted_snapshot_resumes_without_repeating_completed_context(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "target_dates.csv"
    _write_inputs(data_dir, target_path)
    monkeypatch.setattr(price_pipeline, "DATA_DIR", data_dir)
    monkeypatch.setattr(storage, "DATA_DIR", data_dir)
    monkeypatch.setattr(price_pipeline.time, "sleep", lambda _: None)

    first_client = FakeFlyAIClient(fail_on_call=2)
    with pytest.raises(RuntimeError, match="模拟中断"):
        collect_prices(
            first_client,
            _config(),
            snapshot_label="snapshot_1",
            target_dates_path=target_path,
        )
    assert first_client.calls == 2

    second_client = FakeFlyAIClient()
    result = collect_prices(
        second_client,
        _config(),
        snapshot_label="snapshot_1",
        target_dates_path=target_path,
    )
    rows = pd.read_csv(data_dir / "interim" / "search_observations_raw.csv")

    assert result["resumed_contexts"] == 1
    assert result["query_contexts_completed"] == 2
    assert second_client.calls == 1
    assert len(rows) == 2
    assert rows["attraction_id"].nunique() == 2
    assert rows["flyai_shid"].nunique() == 1


def test_collection_applies_interval_and_batch_cooldown(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "target_dates.csv"
    _write_inputs(data_dir, target_path, attraction_count=3)
    monkeypatch.setattr(price_pipeline, "DATA_DIR", data_dir)
    monkeypatch.setattr(storage, "DATA_DIR", data_dir)
    sleeps: list[float] = []
    monkeypatch.setattr(price_pipeline.time, "sleep", sleeps.append)
    config = {
        **_config(),
        "request_interval_seconds": 6,
        "request_batch_size": 2,
        "request_batch_pause_seconds": 60,
    }

    collect_prices(
        FakeFlyAIClient(),
        config,
        snapshot_label="snapshot_1",
        target_dates_path=target_path,
    )

    assert sleeps == [6, 60]


def test_risk_control_records_cooldown_and_blocks_immediate_resume(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "target_dates.csv"
    _write_inputs(data_dir, target_path, attraction_count=1)
    monkeypatch.setattr(price_pipeline, "DATA_DIR", data_dir)
    monkeypatch.setattr(storage, "DATA_DIR", data_dir)

    class RiskControlledClient(FakeFlyAIClient):
        def search_hotels(self, **kwargs: object) -> dict[str, object]:
            self.calls += 1
            raise FlyAIRiskControlError("模拟风控")

    config = {**_config(), "risk_control_cooldown_seconds": 1800}
    first_client = RiskControlledClient()
    with pytest.raises(FlyAIRiskControlError, match="安全保存 0/1"):
        collect_prices(
            first_client,
            config,
            snapshot_label="snapshot_1",
            target_dates_path=target_path,
        )

    manifest = pd.read_json(
        data_dir / "interim" / "flyai_runs" / "snapshot_1.json",
        typ="series",
    )
    assert manifest["last_error_type"] == "risk_control"
    assert manifest["risk_control_detected_at"]

    second_client = FakeFlyAIClient()
    with pytest.raises(RuntimeError, match="请约 30 分钟后"):
        collect_prices(
            second_client,
            config,
            snapshot_label="snapshot_1",
            target_dates_path=target_path,
        )
    assert second_client.calls == 0


def test_expired_date_stops_before_any_request(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "target_dates.csv"
    _write_inputs(data_dir, target_path, attraction_count=1)
    frame = pd.read_csv(target_path)
    past = pd.Timestamp("2020-01-01")
    frame["checkin_date"] = past.date().isoformat()
    frame["weekday_name"] = "星期三"
    frame.to_csv(target_path, index=False)
    monkeypatch.setattr(price_pipeline, "DATA_DIR", data_dir)
    monkeypatch.setattr(storage, "DATA_DIR", data_dir)
    client = FakeFlyAIClient()

    with pytest.raises(RuntimeError, match="不会自动改日期"):
        collect_prices(
            client,
            _config(),
            snapshot_label="snapshot_1",
            target_dates_path=target_path,
        )
    assert client.calls == 0


def test_two_snapshot_pipeline_cleans_compares_and_loads_database(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    target_path = tmp_path / "target_dates.csv"
    _write_inputs(data_dir, target_path, attraction_count=1)
    for module in (price_pipeline, storage, cleaning, database):
        monkeypatch.setattr(module, "DATA_DIR", data_dir)
    monkeypatch.setattr(price_pipeline.time, "sleep", lambda _: None)

    collect_prices(
        FakeFlyAIClient(),
        _config(),
        snapshot_label="snapshot_1",
        target_dates_path=target_path,
    )
    collect_prices(
        FakeFlyAIClient(),
        _config(),
        snapshot_label="snapshot_2",
        target_dates_path=target_path,
    )
    cleaned = cleaning.clean_search_data()
    loaded = database.load_database(data_dir / "result.sqlite")
    changes = pd.read_csv(data_dir / "processed" / "search_changes.csv")

    assert cleaned["clean_rows"] == 2
    assert cleaned["search_changes"] == 1
    assert changes.iloc[0]["visibility_change"] == "visible_both"
    assert loaded["database_tables"] == 6
    assert loaded["search_observations"] == 2
