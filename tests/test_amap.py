from __future__ import annotations

import json
from pathlib import Path

import requests

from shanghai_hotel_data.amap import (
    AmapClient,
    iter_around_pages,
    iter_text_pages,
    parse_geocodes,
    parse_poi,
    parse_pois,
)


FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_amap_pois() -> None:
    payload = json.loads((FIXTURES / "amap_response.json").read_text(encoding="utf-8"))
    rows = parse_pois(payload)

    assert len(rows) == 2
    assert rows[0]["amap_poi_id"] == "B001TEST001"
    assert rows[0]["longitude"] == 121.5
    assert rows[0]["latitude"] == 31.23
    assert rows[0]["amap_distance_m"] == 120.0
    assert rows[0]["coordinate_system"] == "GCJ-02"
    assert rows[1]["telephone"] == ""


def test_parse_poi_accepts_enrichment_response_variants() -> None:
    row = parse_poi(
        {
            "id": "B001",
            "name": "测试酒店",
            "type": "住宿服务;宾馆酒店;宾馆酒店",
            "typecode": "100100",
            "address": "测试路1号",
            "location": "121.500000,31.230000",
            "pname": "上海市",
            "cityname": [],
            "adname": "黄浦区",
            "adcode": "310101",
            "business_area": "人民广场",
            "entr_location": "121.500100,31.230100",
            "business": {"rating": "4.7"},
        }
    )

    assert row["business_area"] == "人民广场"
    assert row["rating"] == 4.7
    assert row["city_name"] == ""
    assert row["entr_location"] == "121.500100,31.230100"


def test_parse_geocodes_keeps_precision_level() -> None:
    rows = parse_geocodes(
        {
            "status": "1",
            "geocodes": [
                {
                    "formatted_address": "上海市黄浦区测试路1号",
                    "province": "上海市",
                    "city": "上海市",
                    "district": "黄浦区",
                    "adcode": "310101",
                    "location": "121.500000,31.230000",
                    "level": "门牌号",
                }
            ],
        }
    )

    assert rows[0]["level"] == "门牌号"
    assert rows[0]["longitude"] == 121.5
    assert rows[0]["coordinate_system"] == "GCJ-02"


class FakeAmapClient:
    def __init__(self) -> None:
        self.text_calls: list[dict[str, object]] = []
        self.around_calls: list[dict[str, object]] = []

    def text_search(self, keyword: str, **kwargs: object) -> dict[str, object]:
        self.text_calls.append({"keyword": keyword, **kwargs})
        page = int(kwargs["page"])
        return {
            "status": "1",
            "count": "3",
            "pois": [{"id": "1"}, {"id": "2"}] if page == 1 else [{"id": "3"}],
        }

    def around_search(
        self, longitude: float, latitude: float, **kwargs: object
    ) -> dict[str, object]:
        self.around_calls.append(
            {"longitude": longitude, "latitude": latitude, **kwargs}
        )
        page = int(kwargs["page"])
        return {
            "status": "1",
            "count": "4",
            "pois": [{"id": "1"}, {"id": "2"}] if page == 1 else [
                {"id": "3"},
                {"id": "4"},
            ],
        }


def test_text_pagination_stops_at_api_count() -> None:
    client = FakeAmapClient()
    pages = list(
        iter_text_pages(client, "测试酒店", city="310000", max_records=20)
    )

    assert [number for number, _ in pages] == [1, 2]
    assert [call["page"] for call in client.text_calls] == [1, 2]
    assert all(int(call["offset"]) <= 25 for call in client.text_calls)


def test_around_pagination_respects_max_records() -> None:
    client = FakeAmapClient()
    pages = list(
        iter_around_pages(
            client,
            121.5,
            31.23,
            radius_m=3000,
            max_records=3,
        )
    )

    assert [number for number, _ in pages] == [1, 2]
    assert client.around_calls[0]["radius_m"] == 3000
    assert client.around_calls[0]["types"] == "100000"
    assert client.around_calls[0]["keywords"] is None
    assert client.around_calls[1]["offset"] == 1


def test_text_pagination_forwards_types_and_city_limit() -> None:
    client = FakeAmapClient()
    list(
        iter_text_pages(
            client,
            "测试酒店",
            city="310000",
            max_records=2,
            types="100000",
            citylimit=False,
        )
    )

    assert client.text_calls[0]["types"] == "100000"
    assert client.text_calls[0]["citylimit"] is False


class SuccessfulResponse:
    status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return {"status": "1", "count": "0", "pois": []}


class RetryOnceSession:
    def __init__(self) -> None:
        self.calls = 0
        self.headers: dict[str, str] = {}

    def get(self, *args: object, **kwargs: object) -> SuccessfulResponse:
        self.calls += 1
        if self.calls == 1:
            raise requests.Timeout("offline timeout fixture")
        return SuccessfulResponse()


def test_amap_transient_timeout_retries_and_counts() -> None:
    client = AmapClient(
        "test-key", max_retries=2, retry_backoff_seconds=0
    )
    fake_session = RetryOnceSession()
    client.session = fake_session  # type: ignore[assignment]

    payload = client.text_search("测试")

    assert payload["status"] == "1"
    assert fake_session.calls == 2
    assert client.retry_count == 1
