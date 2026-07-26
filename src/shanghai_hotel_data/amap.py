from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import requests

from .utils import parse_location, to_float


AMAP_PLACE_BASE_URL = "https://restapi.amap.com/v3/place"
AMAP_GEOCODE_URL = "https://restapi.amap.com/v3/geocode/geo"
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

    def _get_url(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        query = {"key": self.key, "output": "JSON", **params}
        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(
                    url,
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

    def _get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        return self._get_url(f"{AMAP_PLACE_BASE_URL}/{endpoint}", params)

    def text_search(
        self,
        keyword: str,
        *,
        city: str = "310000",
        citylimit: bool = True,
        page: int = 1,
        offset: int = 20,
        types: str | None = None,
        extensions: str = "all",
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "keywords": keyword,
            "city": city,
            "citylimit": str(citylimit).lower(),
            "page": page,
            "offset": min(max(offset, 1), 25),
            "extensions": extensions,
        }
        if types:
            params["types"] = types
        return self._get(
            "text",
            params,
        )

    def around_search(
        self,
        longitude: float,
        latitude: float,
        *,
        radius_m: int = 3000,
        page: int = 1,
        offset: int = 20,
        types: str | None = LODGING_TYPE_CODE,
        keywords: str | None = None,
        extensions: str = "all",
    ) -> dict[str, Any]:
        if not types and not keywords:
            raise ValueError("高德周边搜索的 types 和 keywords 至少需要一个")
        params: dict[str, Any] = {
            "location": f"{longitude:.6f},{latitude:.6f}",
            "radius": min(max(radius_m, 0), 50_000),
            "sortrule": "distance",
            "page": page,
            "offset": min(max(offset, 1), 25),
            "extensions": extensions,
        }
        if types:
            params["types"] = types
        if keywords:
            params["keywords"] = keywords
        return self._get(
            "around",
            params,
        )

    def geocode(
        self,
        address: str,
        *,
        city: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"address": address}
        if city:
            params["city"] = city
        return self._get_url(
            AMAP_GEOCODE_URL,
            params,
        )


def _biz_value(poi: dict[str, Any], key: str) -> Any:
    biz_ext = poi.get("biz_ext")
    if isinstance(biz_ext, dict):
        return biz_ext.get(key)
    return None


def _scalar_text(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, list):
        return "|".join(str(part).strip() for part in value if str(part).strip())
    return str(value).strip()


def _business_area(poi: dict[str, Any]) -> str:
    direct = poi.get("business_area") or poi.get("businessarea")
    if direct not in (None, "", [], {}):
        return _scalar_text(direct)
    areas = poi.get("business_areas") or poi.get("businessAreas")
    if isinstance(areas, list):
        names = [
            _scalar_text(area.get("name"))
            for area in areas
            if isinstance(area, dict) and _scalar_text(area.get("name"))
        ]
        return "|".join(dict.fromkeys(names))
    return ""


def _rating(poi: dict[str, Any]) -> float | None:
    candidates = [
        _biz_value(poi, "rating"),
        poi.get("rating"),
    ]
    business = poi.get("business")
    if isinstance(business, dict):
        candidates.append(business.get("rating"))
    for value in candidates:
        parsed = to_float(value)
        if parsed is not None:
            return parsed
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
        "city_name": _scalar_text(poi.get("cityname")),
        "district_name": _scalar_text(poi.get("adname")),
        "adcode": _scalar_text(poi.get("adcode")),
        "longitude": longitude,
        "latitude": latitude,
        "telephone": str(poi.get("tel") or ""),
        "amap_distance_m": to_float(poi.get("distance")),
        "rating": _rating(poi),
        "amap_cost": to_float(_biz_value(poi, "cost")),
        "business_area": _business_area(poi),
        "entr_location": _scalar_text(poi.get("entr_location")),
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


def parse_geocodes(payload: dict[str, Any]) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for item in payload.get("geocodes") or []:
        if not isinstance(item, dict):
            continue
        try:
            longitude, latitude = parse_location(item.get("location"))
        except (TypeError, ValueError):
            continue
        parsed.append(
            {
                "formatted_address": _scalar_text(item.get("formatted_address")),
                "province_name": _scalar_text(item.get("province")),
                "city_name": _scalar_text(item.get("city")),
                "district_name": _scalar_text(item.get("district")),
                "adcode": _scalar_text(item.get("adcode")),
                "longitude": longitude,
                "latitude": latitude,
                "level": _scalar_text(item.get("level")),
                "coordinate_system": "GCJ-02",
            }
        )
    return parsed


def iter_text_pages(
    client: AmapClient,
    keyword: str,
    *,
    city: str,
    max_records: int,
    types: str | None = None,
    citylimit: bool = True,
) -> Iterator[tuple[int, dict[str, Any]]]:
    page = 1
    collected = 0
    while collected < max_records:
        payload = client.text_search(
            keyword,
            city=city,
            citylimit=citylimit,
            page=page,
            offset=min(25, max_records - collected),
            types=types,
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
    types: str | None = LODGING_TYPE_CODE,
    keywords: str | None = None,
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
            types=types,
            keywords=keywords,
        )
        pois = payload.get("pois") or []
        yield page, payload
        if not pois:
            break
        collected += len(pois)
        if collected >= int(payload.get("count") or 0):
            break
        page += 1
