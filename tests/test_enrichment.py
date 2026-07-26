from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from shanghai_hotel_data import enrichment, storage
from shanghai_hotel_data.enrichment import (
    HOTEL_ENRICHMENT_COLUMNS,
    _exclude_current_hotel,
    _search_city,
    enrich_accessibility,
    enrich_hotels_amap,
    merge_enrichment_into_frames,
    normalize_metro_station_name,
    score_hotel_candidate,
)


def test_candidate_scoring_and_metro_exit_normalization() -> None:
    scored = score_hotel_candidate(
        {
            "hotel_name": "上海测试酒店（外滩店）",
            "address": "上海市黄浦区测试路1号",
            "longitude": 121.5,
            "latitude": 31.23,
        },
        {
            "name_raw": "测试酒店",
            "address": "黄浦区测试路1号",
            "typecode": "100100",
            "province_name": "上海市",
            "city_name": "上海市",
            "district_name": "黄浦区",
            "longitude": 121.5,
            "latitude": 31.23,
        },
    )

    assert scored["match_score"] >= 0.9
    assert normalize_metro_station_name("人民广场地铁站-1号口") == "人民广场"
    assert normalize_metro_station_name("人民广场地铁站出入口") == "人民广场"
    assert normalize_metro_station_name("人民广场(地铁站)") == "人民广场"
    assert normalize_metro_station_name("徐家汇站") == "徐家汇"


def test_city_hint_does_not_confuse_shanghai_xiaokunshan_with_kunshan() -> None:
    config = {
        "default_city": "310000",
        "city_hints": {"昆山市": "320500", "江苏省": "320000"},
    }

    assert (
        _search_city(
            {"address": "上海市松江区小昆山镇昆港公路2100弄"}, config
        )
        == "310000"
    )
    assert (
        _search_city({"address": "江苏省昆山市花桥镇"}, config)
        == "320500"
    )


def test_geocode_fallback_nearby_count_excludes_likely_current_hotel() -> None:
    pois = [
        {
            "amap_poi_id": "SELF",
            "name_raw": "测试酒店",
            "address": "测试路1号",
            "amap_distance_m": 5,
        },
        {
            "amap_poi_id": "OTHER",
            "name_raw": "另一酒店",
            "address": "测试路2号",
            "amap_distance_m": 80,
        },
    ]

    result = _exclude_current_hotel(
        pois,
        {"amap_hotel_poi_id": ""},
        source_hotel_name="上海测试酒店",
        source_address="上海市测试路1号",
    )

    assert [poi["amap_poi_id"] for poi in result] == ["OTHER"]


def test_merge_enrichment_preserves_rows_and_adds_derived_fields() -> None:
    hotels = pd.DataFrame(
        [{"flyai_shid": "1", "hotel_name": "测试酒店"}]
    )
    observations = pd.DataFrame(
        [
            {
                "flyai_shid": "1",
                "attraction_id": "A1",
                "checkin_date": "2026-08-04",
                "collected_at": "2026-07-26T10:00:00+08:00",
            }
        ]
    )
    exposures = observations.copy()
    attractions = pd.DataFrame(
        [{"attraction_id": "A1", "longitude": 121.51, "latitude": 31.23}]
    )
    master = pd.DataFrame(
        [
            {
                **{column: None for column in HOTEL_ENRICHMENT_COLUMNS},
                "flyai_shid": "1",
                "amap_hotel_longitude": 121.5,
                "amap_hotel_latitude": 31.23,
                "amap_match_confidence": "high",
            }
        ]
    )

    enriched_hotels, enriched_observations, enriched_exposures, stats = (
        merge_enrichment_into_frames(
            hotels, observations, exposures, attractions, master
        )
    )

    assert len(enriched_hotels) == len(hotels)
    assert len(enriched_observations) == len(observations)
    assert len(enriched_exposures) == len(exposures)
    assert enriched_observations.loc[0, "booking_lead_days"] == 9
    assert bool(enriched_observations.loc[0, "is_weekend"]) is False
    assert enriched_observations.loc[0, "attraction_distance_km"] > 0
    assert stats["observation_rows_preserved"] is True


def test_merge_enrichment_rejects_one_to_many_hotel_join() -> None:
    hotels = pd.DataFrame([{"flyai_shid": "1"}])
    empty_observations = pd.DataFrame(
        columns=["flyai_shid", "attraction_id", "checkin_date", "collected_at"]
    )
    duplicate_master = pd.DataFrame(
        [
            {"flyai_shid": "1"},
            {"flyai_shid": "1"},
        ]
    )

    with pytest.raises(RuntimeError, match="不是一对一"):
        merge_enrichment_into_frames(
            hotels,
            empty_observations,
            empty_observations.copy(),
            pd.DataFrame(),
            duplicate_master,
        )


class FakeAmapClient:
    def __init__(self) -> None:
        self.retry_count = 0
        self.text_calls = 0
        self.around_calls: list[str] = []

    def text_search(self, keyword: str, **kwargs: Any) -> dict[str, Any]:
        self.text_calls += 1
        return {
            "status": "1",
            "count": "1",
            "pois": [
                {
                    "id": "HOTEL-1",
                    "name": keyword,
                    "type": "住宿服务;宾馆酒店;宾馆酒店",
                    "typecode": "100100",
                    "address": "黄浦区测试路1号",
                    "location": "121.500000,31.230000",
                    "pname": "上海市",
                    "cityname": "上海市",
                    "adname": "黄浦区",
                    "adcode": "310101",
                    "business_area": "人民广场",
                    "biz_ext": {"rating": "4.6"},
                }
            ],
        }

    def geocode(self, address: str, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("高置信度POI不应触发地理编码回退")

    def around_search(
        self,
        longitude: float,
        latitude: float,
        **kwargs: Any,
    ) -> dict[str, Any]:
        typecode = str(kwargs.get("types"))
        self.around_calls.append(typecode)
        if typecode == "100000":
            pois = [
                _around_poi("HOTEL-1", "测试酒店", "100100", longitude, latitude),
                _around_poi(
                    "HOTEL-2", "另一酒店", "100100", longitude + 0.001, latitude
                ),
            ]
        elif typecode == "050000":
            pois = [
                _around_poi(
                    "FOOD-1", "餐厅一", "050100", longitude + 0.001, latitude
                ),
                _around_poi(
                    "FOOD-2", "餐厅二", "050100", longitude + 0.002, latitude
                ),
            ]
        elif typecode == "060200":
            pois = [
                _around_poi(
                    "SHOP-1", "便利店", "060200", longitude + 0.001, latitude
                )
            ]
        else:
            pois = [
                _around_poi(
                    "METRO-1",
                    "人民广场地铁站-1号口",
                    "150501",
                    longitude + 0.001,
                    latitude,
                ),
                _around_poi(
                    "METRO-2",
                    "人民广场地铁站-2号口",
                    "150501",
                    longitude + 0.0012,
                    latitude,
                ),
                _around_poi(
                    "METRO-3",
                    "南京东路地铁站-1号口",
                    "150501",
                    longitude + 0.005,
                    latitude,
                ),
            ]
        return {"status": "1", "count": str(len(pois)), "pois": pois}


def _around_poi(
    poi_id: str,
    name: str,
    typecode: str,
    longitude: float,
    latitude: float,
) -> dict[str, Any]:
    return {
        "id": poi_id,
        "name": name,
        "typecode": typecode,
        "type": "测试类型",
        "address": "测试地址",
        "location": f"{longitude:.6f},{latitude:.6f}",
        "distance": "100",
    }


def _prepare_processed_data(data_dir: Path) -> None:
    processed = data_dir / "processed"
    processed.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "hotel_id": "H1",
                "flyai_shid": "1",
                "hotel_name": "测试酒店",
                "address": "上海市黄浦区测试路1号",
                "longitude": 121.5,
                "latitude": 31.23,
            }
        ]
    ).to_csv(processed / "hotels.csv", index=False)
    observation = {
        "search_observation_id": "O1",
        "study_label": "study",
        "attraction_id": "A1",
        "checkin_date": "2026-08-04",
        "flyai_shid": "1",
        "collected_at": "2026-07-26T10:00:00+08:00",
    }
    pd.DataFrame([observation]).to_csv(
        processed / "search_observations.csv", index=False
    )
    pd.DataFrame([{**observation, "query_block": "q1"}]).to_csv(
        processed / "search_exposures.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "attraction_id": "A1",
                "longitude": 121.51,
                "latitude": 31.23,
                "coordinate_system": "GCJ-02",
            }
        ]
    ).to_csv(processed / "attractions.csv", index=False)


def test_enrichment_commands_resume_and_materialize_without_live_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    _prepare_processed_data(data_dir)
    monkeypatch.setattr(enrichment, "DATA_DIR", data_dir)
    monkeypatch.setattr(storage, "DATA_DIR", data_dir)
    client = FakeAmapClient()
    config = {
        "amap_enrichment": {
            "default_city": "310000",
            "hotel_type": "100000",
            "restaurant_type": "050000",
            "convenience_store_type": "060200",
            "metro_type": "150500",
            "request_interval_seconds": 0,
            "around_max_records": 20,
        }
    }

    first = enrich_hotels_amap(client, config)
    accessibility = enrich_accessibility(client, config)
    calls_after_first_pass = (client.text_calls, len(client.around_calls))
    resumed = enrich_hotels_amap(client, config)

    assert first["matched_with_coordinates"] == 1
    assert first["materialization"]["search_observations"] == 1
    assert accessibility["hotels_with_nearest_metro"] == 1
    assert resumed["processed_this_run"] == 0
    assert (client.text_calls, len(client.around_calls)) == calls_after_first_pass

    hotels = pd.read_csv(data_dir / "processed" / "hotels.csv")
    observations = pd.read_csv(
        data_dir / "processed" / "search_observations.csv"
    )
    assert hotels.loc[0, "nearby_hotel_count_1km"] == 1
    assert hotels.loc[0, "restaurant_count_500m"] == 2
    assert hotels.loc[0, "convenience_store_count_500m"] == 1
    assert hotels.loc[0, "metro_station_count_1km"] == 2
    assert hotels.loc[0, "nearest_metro_station_name"] == "人民广场"
    assert observations.loc[0, "booking_lead_days"] == 9
    assert observations.loc[0, "attraction_distance_km"] > 0

    checkpoint = json.loads(
        (
            data_dir
            / "interim"
            / "enrichment_runs"
            / "amap_hotel_enrichment.json"
        ).read_text(encoding="utf-8")
    )
    assert checkpoint["hotels"]["1"]["accessibility_status"] == "enriched"
