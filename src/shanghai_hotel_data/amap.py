from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import requests

from .utils import parse_location, to_float


AMAP_BASE_URL = "https://restapi.amap.com/v3/place"
LODGING_TYPE_CODE = "100000"


class AmapApiError(RuntimeError):
    pass


@dataclass
class AmapClient:
    key: str
    timeout_seconds: float = 15
    max_retries: int = 2
    retry_backoff_seconds: float = 0.5
    retry_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "ShanghaiHotelCourseProject/0.1 (educational use)"}
        )

    def _get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        query = {"key": self.key, "output": "JSON", **params}
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(
                    f"{AMAP_BASE_URL}/{endpoint}",
                    params=query,
                    timeout=self.timeout_seconds,
                )
                response.raise_for_status()
                payload = response.json()
                break
            except (requests.RequestException, ValueError) as exc:
                status = (
                    exc.response.status_code
                    if isinstance(exc, requests.HTTPError)
                    and exc.response is not None
                    else None
                )
                retryable = status is None or status == 429 or status >= 500
                if attempt >= self.max_retries or not retryable:
                    raise AmapApiError(f"高德请求失败: {exc}") from exc
                self.retry_count += 1
                time.sleep(self.retry_backoff_seconds * (2**attempt))
        if str(payload.get("status")) != "1":
            raise AmapApiError(
                "高德API返回错误: "
                f"info={payload.get('info')}, infocode={payload.get('infocode')}"
            )
        return payload

    def text_search(
        self,
        keyword: str,
        *,
        city: str = "310000",
        page: int = 1,
        offset: int = 20,
        extensions: str = "all",
    ) -> dict[str, Any]:
        return self._get(
            "text",
            {
                "keywords": keyword,
                "city": city,
                "citylimit": "true",
                "page": page,
                "offset": min(max(offset, 1), 25),
                "extensions": extensions,
            },
        )

    def around_search(
        self,
        longitude: float,
        latitude: float,
        *,
        radius_m: int = 3000,
        page: int = 1,
        offset: int = 20,
        types: str = LODGING_TYPE_CODE,
        extensions: str = "all",
    ) -> dict[str, Any]:
        return self._get(
            "around",
            {
                "location": f"{longitude:.6f},{latitude:.6f}",
                "types": types,
                "radius": min(max(radius_m, 0), 50_000),
                "sortrule": "distance",
                "page": page,
                "offset": min(max(offset, 1), 25),
                "extensions": extensions,
            },
        )


def _biz_value(poi: dict[str, Any], key: str) -> Any:
    biz_ext = poi.get("biz_ext")
    if isinstance(biz_ext, dict):
        return biz_ext.get(key)
    return None


def parse_poi(poi: dict[str, Any]) -> dict[str, Any]:
    longitude, latitude = parse_location(poi.get("location"))
    address = poi.get("address")
    if isinstance(address, list):
        address = " ".join(str(part) for part in address)
    return {
        "amap_poi_id": str(poi.get("id") or ""),
        "name_raw": str(poi.get("name") or "").strip(),
        "type": str(poi.get("type") or ""),
        "typecode": str(poi.get("typecode") or ""),
        "address": str(address or "").strip(),
        "province_name": str(poi.get("pname") or ""),
        "city_name": str(poi.get("cityname") or ""),
        "district_name": str(poi.get("adname") or ""),
        "adcode": str(poi.get("adcode") or ""),
        "longitude": longitude,
        "latitude": latitude,
        "telephone": str(poi.get("tel") or ""),
        "amap_distance_m": to_float(poi.get("distance")),
        "rating": to_float(_biz_value(poi, "rating")),
        "amap_cost": to_float(_biz_value(poi, "cost")),
        "coordinate_system": "GCJ-02",
    }


def parse_pois(payload: dict[str, Any]) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for poi in payload.get("pois") or []:
        try:
            parsed.append(parse_poi(poi))
        except (TypeError, ValueError):
            continue
    return parsed


def iter_text_pages(
    client: AmapClient,
    keyword: str,
    *,
    city: str,
    max_records: int,
) -> Iterator[tuple[int, dict[str, Any]]]:
    page = 1
    collected = 0
    while collected < max_records:
        payload = client.text_search(
            keyword, city=city, page=page, offset=min(25, max_records - collected)
        )
        pois = payload.get("pois") or []
        yield page, payload
        if not pois:
            break
        collected += len(pois)
        if collected >= int(payload.get("count") or 0):
            break
        page += 1


def iter_around_pages(
    client: AmapClient,
    longitude: float,
    latitude: float,
    *,
    radius_m: int,
    max_records: int,
) -> Iterator[tuple[int, dict[str, Any]]]:
    page = 1
    collected = 0
    while collected < max_records:
        payload = client.around_search(
            longitude,
            latitude,
            radius_m=radius_m,
            page=page,
            offset=min(25, max_records - collected),
        )
        pois = payload.get("pois") or []
        yield page, payload
        if not pois:
            break
        collected += len(pois)
        if collected >= int(payload.get("count") or 0):
            break
        page += 1
