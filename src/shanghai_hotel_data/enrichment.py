from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd

from .amap import AmapClient, iter_around_pages, parse_geocodes, parse_pois
from .settings import DATA_DIR
from .storage import RunTracker, save_raw_json
from .utils import haversine_m, iso_timestamp, normalize_name


LOGGER = logging.getLogger("shanghai_hotel_data")

ENRICHMENT_STATE_RELATIVE = Path(
    "interim/enrichment_runs/amap_hotel_enrichment.json"
)
ENRICHMENT_MASTER_RELATIVE = Path("interim/amap_hotel_enrichment.csv")
MATCH_REVIEW_RELATIVE = Path("interim/amap_hotel_match_review.csv")
MATCH_DECISIONS_RELATIVE = Path("interim/amap_hotel_match_decisions.csv")

HOTEL_ENRICHMENT_COLUMNS = [
    "flyai_shid",
    "amap_hotel_poi_id",
    "amap_hotel_name_raw",
    "amap_hotel_address_raw",
    "amap_hotel_longitude",
    "amap_hotel_latitude",
    "amap_coordinate_system",
    "amap_match_method",
    "amap_match_confidence",
    "amap_match_score",
    "amap_match_reviewed",
    "amap_enriched_at",
    "amap_rating",
    "business_area",
    "hotel_typecode",
    "province_name_amap",
    "city_name_amap",
    "district_name_amap",
    "adcode_amap",
    "geocode_level",
    "nearest_metro_station_name",
    "nearest_metro_entrance_name",
    "nearest_metro_distance_m",
    "metro_station_count_1km",
    "metro_search_radius_m",
    "nearby_hotel_count_1km",
    "nearby_hotel_count_1km_truncated",
    "restaurant_count_500m",
    "restaurant_count_500m_truncated",
    "convenience_store_count_500m",
    "convenience_store_count_500m_truncated",
    "nearby_counts_truncated",
]
OBSERVATION_ENRICHMENT_COLUMNS = [
    "booking_lead_days",
    "is_weekend",
    "attraction_distance_km",
]

ACCEPTABLE_GEOCODE_LEVELS = {
    "兴趣点",
    "门牌号",
    "道路",
    "住宅区",
    "商务大厦",
    "楼号",
}

_ADDRESS_NOISE_RE = re.compile(
    r"[\s·•・\-—_（）()【】\[\]<>《》,，.。/\\:：;；、]+"
)
_METRO_EXIT_RE = re.compile(
    r"(?:地铁站)?(?:[-—－]\s*)?"
    r"(?:\(?[A-ZＡ-Ｚ0-9０-９一二三四五六七八九十]+号?\)?出?口)$",
    re.IGNORECASE,
)
_METRO_LINE_RE = re.compile(r"(?:地铁)?[0-9０-９一二三四五六七八九十]+号线")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is pd.NA or value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def normalize_address(value: Any) -> str:
    text = str(value or "").strip().lower()
    # OTA 与地图常在门牌后附加“近某路/某地铁口/步行多少米”等检索提示；
    # 这些括号说明不是地址主体，不应压低同一门牌的匹配分数。
    text = re.sub(r"[\(（【\[].*?[\)）】\]]", "", text)
    text = _ADDRESS_NOISE_RE.sub("", text)
    for prefix in ("中华人民共和国", "上海市", "上海", "江苏省", "江苏"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    return text


def address_similarity(left: Any, right: Any) -> float:
    a = normalize_address(left)
    b = normalize_address(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.94
    return SequenceMatcher(None, a, b).ratio()


def normalize_metro_station_name(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[\(（]地铁站[\)）]$", "", text)
    text = re.sub(r"地铁站出入口$", "", text)
    text = _METRO_EXIT_RE.sub("", text)
    text = re.sub(r"(?:地铁)?站$", "", text)
    text = _METRO_LINE_RE.sub("", text)
    text = re.sub(r"[-—－()（）]+$", "", text)
    return text.strip()


def _valid_coordinates(longitude: Any, latitude: Any) -> bool:
    try:
        lon = float(longitude)
        lat = float(latitude)
    except (TypeError, ValueError):
        return False
    return -180 <= lon <= 180 and -90 <= lat <= 90


def score_hotel_candidate(
    hotel: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    name_score = SequenceMatcher(
        None,
        normalize_name(hotel.get("hotel_name")),
        normalize_name(candidate.get("name_raw")),
    ).ratio()
    normalized_source_name = normalize_name(hotel.get("hotel_name"))
    normalized_candidate_name = normalize_name(candidate.get("name_raw"))
    if normalized_source_name and normalized_candidate_name:
        if normalized_source_name == normalized_candidate_name:
            name_score = 1.0
        elif (
            normalized_source_name in normalized_candidate_name
            or normalized_candidate_name in normalized_source_name
        ):
            name_score = max(name_score, 0.94)
    address_score = address_similarity(
        hotel.get("address"), candidate.get("address")
    )
    typecode = str(candidate.get("typecode") or "")
    type_score = (
        1.0
        if any(part.strip().startswith("10") for part in typecode.split("|"))
        else 0.0
    )
    source_address = normalize_address(hotel.get("address"))
    admin_values = [
        candidate.get("province_name"),
        candidate.get("city_name"),
        candidate.get("district_name"),
    ]
    admin_score = (
        1.0
        if any(
            normalize_address(value)
            and normalize_address(value) in source_address
            for value in admin_values
        )
        else 0.0
    )
    coordinate_score = 0.0
    approximate_distance_m: float | None = None
    if _valid_coordinates(
        hotel.get("longitude"), hotel.get("latitude")
    ) and _valid_coordinates(
        candidate.get("longitude"), candidate.get("latitude")
    ):
        approximate_distance_m = haversine_m(
            float(hotel["longitude"]),
            float(hotel["latitude"]),
            float(candidate["longitude"]),
            float(candidate["latitude"]),
        )
        if approximate_distance_m <= 300:
            coordinate_score = 1.0
        elif approximate_distance_m <= 1_000:
            coordinate_score = 0.6
        elif approximate_distance_m <= 5_000:
            coordinate_score = 0.2
    total = (
        name_score * 0.55
        + address_score * 0.25
        + type_score * 0.10
        + admin_score * 0.05
        + coordinate_score * 0.05
    )
    result = dict(candidate)
    result.update(
        {
            "name_match_score": round(name_score, 4),
            "address_match_score": round(address_score, 4),
            "lodging_type_score": round(type_score, 4),
            "admin_match_score": round(admin_score, 4),
            "coordinate_aux_score": round(coordinate_score, 4),
            "approximate_source_distance_m": (
                round(approximate_distance_m, 1)
                if approximate_distance_m is not None
                else None
            ),
            "match_score": round(total, 4),
        }
    )
    return result


def classify_candidate(
    candidate: dict[str, Any] | None,
    config: dict[str, Any],
) -> str:
    if not candidate:
        return "unmatched"
    high_threshold = float(config.get("match_high_threshold", 0.80))
    medium_threshold = float(config.get("match_medium_threshold", 0.62))
    name_score = float(candidate.get("name_match_score") or 0)
    address_score = float(candidate.get("address_match_score") or 0)
    lodging = float(candidate.get("lodging_type_score") or 0) == 1.0
    admin = float(candidate.get("admin_match_score") or 0) > 0
    total = float(candidate.get("match_score") or 0)
    if (
        total >= high_threshold
        and name_score >= float(config.get("match_high_name_threshold", 0.80))
        and lodging
        and (address_score >= 0.35 or admin)
    ):
        return "high"
    if (
        total >= medium_threshold
        and name_score >= float(config.get("match_medium_name_threshold", 0.55))
        and lodging
    ):
        return "medium"
    return "low"


def _blank_enrichment_row(
    flyai_shid: str,
    *,
    confidence: str = "",
    score: float | None = None,
) -> dict[str, Any]:
    row = {column: None for column in HOTEL_ENRICHMENT_COLUMNS}
    row["flyai_shid"] = str(flyai_shid)
    row["amap_match_confidence"] = confidence
    row["amap_match_score"] = score
    row["amap_match_reviewed"] = False
    return row


def _candidate_to_enrichment(
    flyai_shid: str,
    candidate: dict[str, Any],
    *,
    confidence: str,
    method: str,
    reviewed: bool,
) -> dict[str, Any]:
    row = _blank_enrichment_row(
        flyai_shid,
        confidence=confidence,
        score=float(candidate.get("match_score") or 0),
    )
    row.update(
        {
            "amap_hotel_poi_id": candidate.get("amap_poi_id"),
            "amap_hotel_name_raw": candidate.get("name_raw"),
            "amap_hotel_address_raw": candidate.get("address"),
            "amap_hotel_longitude": candidate.get("longitude"),
            "amap_hotel_latitude": candidate.get("latitude"),
            "amap_coordinate_system": "GCJ-02",
            "amap_match_method": method,
            "amap_match_reviewed": reviewed,
            "amap_enriched_at": iso_timestamp(),
            "amap_rating": candidate.get("rating"),
            "business_area": candidate.get("business_area"),
            "hotel_typecode": candidate.get("typecode"),
            "province_name_amap": candidate.get("province_name"),
            "city_name_amap": candidate.get("city_name"),
            "district_name_amap": candidate.get("district_name"),
            "adcode_amap": candidate.get("adcode"),
        }
    )
    return row


def _geocode_to_enrichment(
    flyai_shid: str,
    geocode: dict[str, Any],
    *,
    reviewed: bool,
) -> dict[str, Any]:
    row = _blank_enrichment_row(flyai_shid, confidence="medium")
    row.update(
        {
            "amap_hotel_address_raw": geocode.get("formatted_address"),
            "amap_hotel_longitude": geocode.get("longitude"),
            "amap_hotel_latitude": geocode.get("latitude"),
            "amap_coordinate_system": "GCJ-02",
            "amap_match_method": "address_geocode",
            "amap_match_reviewed": reviewed,
            "amap_enriched_at": iso_timestamp(),
            "province_name_amap": geocode.get("province_name"),
            "city_name_amap": geocode.get("city_name"),
            "district_name_amap": geocode.get("district_name"),
            "adcode_amap": geocode.get("adcode"),
            "geocode_level": geocode.get("level"),
        }
    )
    return row


def _raw_relative(path: Path) -> str:
    try:
        return str(path.relative_to(DATA_DIR)).replace("\\", "/")
    except ValueError:
        return str(path)


def _pause(config: dict[str, Any]) -> None:
    seconds = float(config.get("request_interval_seconds", 0.25))
    if seconds > 0:
        time.sleep(seconds)


def _search_city(hotel: dict[str, Any], config: dict[str, Any]) -> str:
    address = str(hotel.get("address") or "")
    hints = (config.get("city_hints") or {}).items()
    for hint, city in sorted(
        hints, key=lambda item: len(str(item[0])), reverse=True
    ):
        if str(hint) in address:
            return str(city)
    return str(config.get("default_city", "310000"))


def _search_hotel_candidates(
    client: AmapClient,
    hotel: dict[str, Any],
    config: dict[str, Any],
    *,
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[str]]:
    keyword = str(hotel.get("hotel_name") or "").strip()
    city = _search_city(hotel, config)
    hotel_type = str(config.get("hotel_type", "100000"))
    raw_files: list[str] = []
    candidates: dict[str, dict[str, Any]] = {}

    def collect(citylimit: bool, operation: str) -> None:
        payload = client.text_search(
            keyword,
            city=city,
            citylimit=citylimit,
            types=hotel_type,
            offset=int(config.get("hotel_match_candidate_limit", 20)),
            extensions="all",
        )
        raw_path = save_raw_json(
            "amap",
            operation,
            payload,
            run_id=run_id,
            metadata={
                "flyai_shid": str(hotel["flyai_shid"]),
                "keyword": keyword,
                "city": city,
                "citylimit": citylimit,
                "types": hotel_type,
            },
        )
        raw_files.append(_raw_relative(raw_path))
        for parsed in parse_pois(payload):
            key = str(parsed.get("amap_poi_id") or "")
            if key:
                candidates.setdefault(
                    key, score_hotel_candidate(hotel, parsed)
                )
        _pause(config)

    collect(True, "hotel_text_search")
    ranked = sorted(
        candidates.values(),
        key=lambda item: float(item.get("match_score") or 0),
        reverse=True,
    )
    if not ranked or classify_candidate(ranked[0], config) in {"low", "unmatched"}:
        collect(False, "hotel_text_search_relaxed")
        ranked = sorted(
            candidates.values(),
            key=lambda item: float(item.get("match_score") or 0),
            reverse=True,
        )

    geocode: dict[str, Any] | None = None
    if not ranked or classify_candidate(ranked[0], config) in {"low", "unmatched"}:
        structured_address = " ".join(
            part
            for part in (
                str(hotel.get("address") or "").strip(),
                keyword,
            )
            if part
        )
        payload = client.geocode(structured_address, city=city)
        raw_path = save_raw_json(
            "amap",
            "hotel_geocode",
            payload,
            run_id=run_id,
            metadata={
                "flyai_shid": str(hotel["flyai_shid"]),
                "address": structured_address,
                "city": city,
            },
        )
        raw_files.append(_raw_relative(raw_path))
        parsed_geocodes = parse_geocodes(payload)
        if parsed_geocodes and str(parsed_geocodes[0].get("level")) in (
            config.get("acceptable_geocode_levels") or ACCEPTABLE_GEOCODE_LEVELS
        ):
            geocode = parsed_geocodes[0]
        _pause(config)
    return ranked[:3], geocode, raw_files


def _load_review_decisions(path: Path) -> dict[str, dict[str, str]]:
    decisions: dict[str, dict[str, str]] = {}
    # 复核展示表会由程序重建；单独的决定覆盖文件便于版本控制和审计，
    # 也避免重建候选时误抹人工判断。
    for current in (
        path,
        path.parent / MATCH_DECISIONS_RELATIVE.name,
    ):
        if not current.exists():
            continue
        try:
            frame = pd.read_csv(current, dtype=str, keep_default_na=False)
        except (OSError, pd.errors.ParserError):
            continue
        for row in frame.to_dict("records"):
            shid = str(row.get("flyai_shid") or "").strip()
            decision = str(row.get("review_decision") or "").strip()
            if shid and decision:
                decisions[shid] = {
                    "review_decision": decision,
                    "review_note": str(row.get("review_note") or "").strip(),
                }
    return decisions


def _manual_selection(
    candidates: list[dict[str, Any]],
    geocode: dict[str, Any] | None,
    decision: str,
) -> tuple[str, dict[str, Any] | None]:
    normalized = decision.strip().lower()
    if normalized in {"reject", "拒绝", "unmatched"}:
        return "reject", None
    if normalized in {"accept_geocode", "geocode", "接受地理编码"}:
        return ("geocode", geocode) if geocode else ("invalid", None)
    if normalized in {"accept", "accept_suggested", "接受建议"}:
        return ("candidate", candidates[0]) if candidates else ("invalid", None)
    match = re.fullmatch(r"(?:accept_?)?([123])", normalized)
    if match:
        index = int(match.group(1)) - 1
        if index < len(candidates):
            return "candidate", candidates[index]
    return "invalid", None


def _review_record(
    hotel: dict[str, Any],
    entry: dict[str, Any],
    previous: dict[str, str] | None,
) -> dict[str, Any]:
    candidates = entry.get("candidates") or []
    record: dict[str, Any] = {
        "flyai_shid": str(hotel["flyai_shid"]),
        "flyai_hotel_name": hotel.get("hotel_name"),
        "flyai_address": hotel.get("address"),
        "automatic_status": entry.get("status", "pending"),
        "suggested_confidence": entry.get("suggested_confidence", ""),
        "suggested_candidate_rank": 1 if candidates else "",
        "geocode_available": bool(entry.get("geocode_candidate")),
        "review_decision": (previous or {}).get("review_decision", ""),
        "review_note": (previous or {}).get("review_note", ""),
    }
    for rank in range(1, 4):
        candidate = candidates[rank - 1] if len(candidates) >= rank else {}
        prefix = f"candidate_{rank}_"
        record.update(
            {
                prefix + "poi_id": candidate.get("amap_poi_id", ""),
                prefix + "name": candidate.get("name_raw", ""),
                prefix + "address": candidate.get("address", ""),
                prefix + "type": candidate.get("type", ""),
                prefix + "typecode": candidate.get("typecode", ""),
                prefix + "longitude": candidate.get("longitude", ""),
                prefix + "latitude": candidate.get("latitude", ""),
                prefix + "score": candidate.get("match_score", ""),
                prefix + "name_score": candidate.get("name_match_score", ""),
                prefix + "address_score": candidate.get(
                    "address_match_score", ""
                ),
            }
        )
    geocode = entry.get("geocode_candidate") or {}
    record.update(
        {
            "geocode_formatted_address": geocode.get("formatted_address", ""),
            "geocode_longitude": geocode.get("longitude", ""),
            "geocode_latitude": geocode.get("latitude", ""),
            "geocode_level": geocode.get("level", ""),
        }
    )
    return record


def _collect_around(
    client: AmapClient,
    *,
    longitude: float,
    latitude: float,
    radius_m: int,
    types: str,
    max_records: int,
    operation: str,
    flyai_shid: str,
    run_id: str,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool, list[str]]:
    unique: dict[str, dict[str, Any]] = {}
    raw_files: list[str] = []
    returned_rows = 0
    api_count = 0
    for page, payload in iter_around_pages(
        client,
        longitude,
        latitude,
        radius_m=radius_m,
        max_records=max_records,
        types=types,
    ):
        raw_path = save_raw_json(
            "amap",
            operation,
            payload,
            run_id=run_id,
            metadata={
                "flyai_shid": flyai_shid,
                "radius_m": radius_m,
                "types": types,
                "page": page,
            },
        )
        raw_files.append(_raw_relative(raw_path))
        rows = payload.get("pois") or []
        returned_rows += len(rows)
        try:
            api_count = max(api_count, int(payload.get("count") or 0))
        except (TypeError, ValueError):
            pass
        for poi in parse_pois(payload):
            poi_id = str(poi.get("amap_poi_id") or "")
            if poi_id:
                unique.setdefault(poi_id, poi)
        _pause(config)
    return list(unique.values()), api_count > returned_rows, raw_files


def _add_nearby_counts(
    client: AmapClient,
    result: dict[str, Any],
    config: dict[str, Any],
    *,
    flyai_shid: str,
    run_id: str,
    source_hotel_name: str,
    source_address: str,
) -> tuple[dict[str, Any], list[str]]:
    longitude = float(result["amap_hotel_longitude"])
    latitude = float(result["amap_hotel_latitude"])
    max_records = int(config.get("around_max_records", 200))
    searches = [
        (
            "nearby_hotel_count_1km",
            int(config.get("hotel_radius_m", 1000)),
            str(config.get("hotel_type", "100000")),
            "hotel_nearby_hotel",
        ),
        (
            "restaurant_count_500m",
            int(config.get("restaurant_radius_m", 500)),
            str(config.get("restaurant_type", "050000")),
            "hotel_restaurant",
        ),
        (
            "convenience_store_count_500m",
            int(config.get("convenience_store_radius_m", 500)),
            str(config.get("convenience_store_type", "060200")),
            "hotel_convenience_store",
        ),
    ]
    raw_files: list[str] = []
    truncated_values: list[bool] = []
    updated = dict(result)
    for field, radius, types, operation in searches:
        pois, truncated, paths = _collect_around(
            client,
            longitude=longitude,
            latitude=latitude,
            radius_m=radius,
            types=types,
            max_records=max_records,
            operation=operation,
            flyai_shid=flyai_shid,
            run_id=run_id,
            config=config,
        )
        raw_files.extend(paths)
        if field == "nearby_hotel_count_1km":
            pois = _exclude_current_hotel(
                pois,
                result,
                source_hotel_name=source_hotel_name,
                source_address=source_address,
            )
        updated[field] = len(pois)
        updated[f"{field}_truncated"] = truncated
        truncated_values.append(truncated)
    updated["nearby_counts_truncated"] = any(truncated_values)
    return updated, raw_files


def _exclude_current_hotel(
    pois: list[dict[str, Any]],
    result: dict[str, Any],
    *,
    source_hotel_name: str,
    source_address: str,
) -> list[dict[str, Any]]:
    current_id = str(result.get("amap_hotel_poi_id") or "")
    if current_id:
        return [
            poi
            for poi in pois
            if str(poi.get("amap_poi_id") or "") != current_id
        ]
    if not pois:
        return pois
    source_name = normalize_name(source_hotel_name)

    def self_score(poi: dict[str, Any]) -> tuple[float, float, float]:
        candidate_name = normalize_name(poi.get("name_raw"))
        name_score = (
            SequenceMatcher(None, source_name, candidate_name).ratio()
            if source_name and candidate_name
            else 0.0
        )
        if source_name and candidate_name and (
            source_name in candidate_name or candidate_name in source_name
        ):
            name_score = max(name_score, 0.94)
        address_score = address_similarity(
            source_address, poi.get("address")
        )
        distance = float(poi.get("amap_distance_m") or 999_999)
        return name_score, address_score, -distance

    likely_self = max(pois, key=self_score)
    name_score, address_score, negative_distance = self_score(likely_self)
    if name_score >= 0.75 and (
        address_score >= 0.35 or -negative_distance <= 100
    ):
        likely_id = str(likely_self.get("amap_poi_id") or "")
        return [
            poi
            for poi in pois
            if str(poi.get("amap_poi_id") or "") != likely_id
        ]
    return pois


def _saved_nearby_metrics(entry: dict[str, Any]) -> dict[str, Any]:
    operation_fields = {
        "hotel_nearby_hotel": (
            "nearby_hotel_count_1km",
            "nearby_hotel_count_1km_truncated",
        ),
        "hotel_restaurant": (
            "restaurant_count_500m",
            "restaurant_count_500m_truncated",
        ),
        "hotel_convenience_store": (
            "convenience_store_count_500m",
            "convenience_store_count_500m_truncated",
        ),
    }
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for relative in entry.get("raw_files") or []:
        path = DATA_DIR / str(relative)
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        operation = str(envelope.get("operation") or "")
        if operation not in operation_fields:
            continue
        run_id = str(envelope.get("run_id") or "")
        group = groups.setdefault(
            (operation, run_id),
            {
                "returned": 0,
                "api_count": 0,
                "collected_at": "",
                "pois": {},
            },
        )
        payload = envelope.get("payload") or {}
        group["returned"] += len(payload.get("pois") or [])
        try:
            group["api_count"] = max(
                int(group["api_count"]), int(payload.get("count") or 0)
            )
        except (TypeError, ValueError):
            pass
        for poi in parse_pois(payload):
            poi_id = str(poi.get("amap_poi_id") or "")
            if poi_id:
                group["pois"].setdefault(poi_id, poi)
        group["collected_at"] = max(
            str(group["collected_at"]),
            str(envelope.get("collected_at") or ""),
        )

    metrics: dict[str, Any] = {}
    for operation, (count_field, flag_field) in operation_fields.items():
        candidates = [
            group
            for (current_operation, _), group in groups.items()
            if current_operation == operation
        ]
        if not candidates:
            continue
        latest = max(candidates, key=lambda item: str(item["collected_at"]))
        pois = list(latest["pois"].values())
        if operation == "hotel_nearby_hotel":
            pois = _exclude_current_hotel(
                pois,
                entry.get("result") or {},
                source_hotel_name=str(
                    entry.get("source_hotel_name") or ""
                ),
                source_address=str(entry.get("source_address") or ""),
            )
        metrics[count_field] = len(pois)
        metrics[flag_field] = (
            int(latest["api_count"]) > int(latest["returned"])
        )
    flag_fields = [value[1] for value in operation_fields.values()]
    if any(field in metrics for field in flag_fields):
        metrics["nearby_counts_truncated"] = any(
            bool(metrics.get(field)) for field in flag_fields
        )
    return metrics


def _state_rows(
    hotels: pd.DataFrame,
    state: dict[str, Any],
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    entries = state.get("hotels") or {}
    for shid in hotels["flyai_shid"].astype(str):
        entry = entries.get(shid) or {}
        result = entry.get("result")
        if not isinstance(result, dict):
            result = _blank_enrichment_row(
                shid,
                confidence=str(entry.get("suggested_confidence") or ""),
                score=(
                    float((entry.get("candidates") or [{}])[0].get("match_score"))
                    if entry.get("candidates")
                    else None
                ),
            )
        else:
            result = dict(result)
            inferred_nearby = _saved_nearby_metrics(entry)
            if inferred_nearby:
                result.update(inferred_nearby)
                entry["result"] = result
        records.append(
            {
                column: result.get(column)
                for column in HOTEL_ENRICHMENT_COLUMNS
            }
        )
    return pd.DataFrame(records).reindex(columns=HOTEL_ENRICHMENT_COLUMNS)


def _write_state_outputs(
    hotels: pd.DataFrame,
    state: dict[str, Any],
    decisions: dict[str, dict[str, str]],
) -> pd.DataFrame:
    entries = state.get("hotels") or {}
    review_records = [
        _review_record(
            hotel,
            entries.get(str(hotel["flyai_shid"])) or {},
            decisions.get(str(hotel["flyai_shid"])),
        )
        for hotel in hotels.to_dict("records")
    ]
    review = pd.DataFrame(review_records)
    master = _state_rows(hotels, state)
    _atomic_write_csv(master, DATA_DIR / ENRICHMENT_MASTER_RELATIVE)
    _atomic_write_csv(review, DATA_DIR / MATCH_REVIEW_RELATIVE)
    _atomic_write_json(DATA_DIR / ENRICHMENT_STATE_RELATIVE, state)
    return master


def _read_hotels() -> pd.DataFrame:
    path = DATA_DIR / "processed" / "hotels.csv"
    if not path.exists():
        raise FileNotFoundError("缺少 processed/hotels.csv，请先运行 hotel-data clean")
    hotels = pd.read_csv(path, dtype={"flyai_shid": "string"})
    if "flyai_shid" not in hotels or hotels["flyai_shid"].duplicated().any():
        raise RuntimeError("hotels.csv 的 flyai_shid 缺失或不唯一，停止高德增强")
    hotels["flyai_shid"] = hotels["flyai_shid"].astype(str)
    return hotels


def enrich_hotels_amap(
    client: AmapClient,
    project_config: dict[str, Any],
    *,
    review_only: bool = False,
    include_nearby: bool = True,
    force: bool = False,
    limit: int | None = None,
    shids: list[str] | None = None,
) -> dict[str, Any]:
    hotels = _read_hotels()
    config = dict(project_config.get("amap_enrichment") or {})
    state_path = DATA_DIR / ENRICHMENT_STATE_RELATIVE
    review_path = DATA_DIR / MATCH_REVIEW_RELATIVE
    state = _load_json(state_path)
    if not state:
        state = {
            "version": 1,
            "started_at": iso_timestamp(),
            "source_hotel_count": len(hotels),
            "hotels": {},
        }
    state.setdefault("hotels", {})
    state["source_hotel_count"] = len(hotels)
    decisions = _load_review_decisions(review_path)
    selected_hotels = hotels
    if shids:
        requested = {str(value) for value in shids}
        available = set(hotels["flyai_shid"])
        missing = sorted(requested - available)
        if missing:
            raise ValueError("找不到 flyai_shid：" + "、".join(missing))
        selected_hotels = hotels.loc[
            hotels["flyai_shid"].isin(requested)
        ].copy()
    if limit:
        if limit <= 0:
            raise ValueError("--limit 必须是正整数")
        selected_hotels = selected_hotels.head(limit)
    processed_count = 0

    with RunTracker("enrich-hotels-amap") as tracker:
        tracker.track_retries(client)
        state["last_run_id"] = tracker.run_id
        for hotel in selected_hotels.to_dict("records"):
            shid = str(hotel["flyai_shid"])
            entry = state["hotels"].get(shid) or {}
            decision = (decisions.get(shid) or {}).get("review_decision", "")
            already_complete = (
                entry.get("status") == "enriched"
                and not force
                and (
                    not decision
                    or entry.get("applied_review_decision") == decision
                )
            )
            if already_complete:
                continue
            try:
                if force or not entry.get("candidates"):
                    candidates, geocode, raw_files = _search_hotel_candidates(
                        client,
                        hotel,
                        config,
                        run_id=tracker.run_id,
                    )
                    entry.update(
                        {
                            "source_hotel_name": hotel.get("hotel_name"),
                            "source_address": hotel.get("address"),
                            "candidates": candidates,
                            "geocode_candidate": geocode,
                            "raw_files": raw_files,
                        }
                    )
                candidates = [
                    score_hotel_candidate(hotel, candidate)
                    for candidate in (entry.get("candidates") or [])
                ]
                candidates.sort(
                    key=lambda item: float(item.get("match_score") or 0),
                    reverse=True,
                )
                entry["candidates"] = candidates
                geocode = entry.get("geocode_candidate")
                confidence = classify_candidate(
                    candidates[0] if candidates else None, config
                )
                entry["suggested_confidence"] = confidence
                result: dict[str, Any] | None = None
                if decision:
                    selection_type, selected = _manual_selection(
                        candidates, geocode, decision
                    )
                    entry["review_decision"] = decision
                    entry["applied_review_decision"] = decision
                    entry["review_note"] = (
                        decisions.get(shid) or {}
                    ).get("review_note", "")
                    if selection_type == "candidate" and selected:
                        result = _candidate_to_enrichment(
                            shid,
                            selected,
                            confidence="high",
                            method="manual",
                            reviewed=True,
                        )
                    elif selection_type == "geocode" and selected:
                        result = _geocode_to_enrichment(
                            shid, selected, reviewed=True
                        )
                    elif selection_type == "reject":
                        result = _blank_enrichment_row(
                            shid, confidence="unmatched"
                        )
                        result["amap_match_reviewed"] = True
                        entry["status"] = "unmatched"
                    else:
                        entry["status"] = "needs_review"
                elif confidence == "high" and candidates:
                    result = _candidate_to_enrichment(
                        shid,
                        candidates[0],
                        confidence="high",
                        method="poi_text",
                        reviewed=False,
                    )
                elif confidence in {"medium", "low"} or geocode:
                    result = _blank_enrichment_row(
                        shid,
                        confidence=confidence if candidates else "medium",
                        score=(
                            float(candidates[0].get("match_score") or 0)
                            if candidates
                            else None
                        ),
                    )
                    entry["status"] = "needs_review"
                else:
                    result = _blank_enrichment_row(
                        shid, confidence="unmatched"
                    )
                    entry["status"] = "unmatched"

                if result and _valid_coordinates(
                    result.get("amap_hotel_longitude"),
                    result.get("amap_hotel_latitude"),
                ):
                    entry["status"] = "matched"
                    if include_nearby and not review_only:
                        result, nearby_raw = _add_nearby_counts(
                            client,
                            result,
                            config,
                            flyai_shid=shid,
                            run_id=tracker.run_id,
                            source_hotel_name=str(
                                hotel.get("hotel_name") or ""
                            ),
                            source_address=str(hotel.get("address") or ""),
                        )
                        entry.setdefault("raw_files", []).extend(nearby_raw)
                        entry["status"] = "enriched"
                entry["result"] = result
                entry["updated_at"] = iso_timestamp()
                entry.pop("last_error", None)
                processed_count += 1
                tracker.record.success_count += 1
            except Exception as exc:
                entry["status"] = "failed"
                entry["last_error"] = str(exc)
                entry["updated_at"] = iso_timestamp()
                tracker.record.error_count += 1
                LOGGER.error("高德酒店增强失败 flyai_shid=%s: %s", shid, exc)
            state["hotels"][shid] = entry
            state["updated_at"] = iso_timestamp()
            _atomic_write_json(state_path, state)

        master = _write_state_outputs(hotels, state, decisions)
        materialization = materialize_enrichment()
        state["last_materialization"] = materialization
        state["updated_at"] = iso_timestamp()
        _atomic_write_json(state_path, state)

    confidence_counts = (
        master["amap_match_confidence"].fillna("").value_counts().to_dict()
    )
    return {
        "source_hotels": len(hotels),
        "processed_this_run": processed_count,
        "matched_with_coordinates": int(
            (
                master["amap_hotel_longitude"].notna()
                & master["amap_hotel_latitude"].notna()
            ).sum()
        ),
        "match_confidence": confidence_counts,
        "review_file": str(review_path),
        "enrichment_master": str(DATA_DIR / ENRICHMENT_MASTER_RELATIVE),
        "checkpoint": str(state_path),
        "review_only": review_only,
        "nearby_counts_requested": include_nearby and not review_only,
        "materialization": materialization,
    }


def _metro_metrics(
    hotel_longitude: float,
    hotel_latitude: float,
    pois: list[dict[str, Any]],
    *,
    count_radius_m: int,
    search_radius_m: int,
) -> dict[str, Any]:
    stations: dict[str, float] = {}
    nearest: tuple[float, dict[str, Any], str] | None = None
    for poi in pois:
        if not _valid_coordinates(poi.get("longitude"), poi.get("latitude")):
            continue
        distance = haversine_m(
            hotel_longitude,
            hotel_latitude,
            float(poi["longitude"]),
            float(poi["latitude"]),
        )
        station_name = normalize_metro_station_name(poi.get("name_raw"))
        if not station_name:
            continue
        current = stations.get(station_name)
        if current is None or distance < current:
            stations[station_name] = distance
        if nearest is None or distance < nearest[0]:
            nearest = (distance, poi, station_name)
    within_count = sum(distance <= count_radius_m for distance in stations.values())
    return {
        "nearest_metro_station_name": nearest[2] if nearest else None,
        "nearest_metro_entrance_name": (
            nearest[1].get("name_raw") if nearest else None
        ),
        "nearest_metro_distance_m": (
            round(nearest[0], 1) if nearest else None
        ),
        "metro_station_count_1km": within_count,
        "metro_search_radius_m": search_radius_m,
    }


def _saved_metro_pois(entry: dict[str, Any]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for relative in entry.get("raw_files") or []:
        if "hotel_metro_around" not in str(relative):
            continue
        path = DATA_DIR / str(relative)
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for poi in parse_pois((envelope.get("payload") or {})):
            poi_id = str(poi.get("amap_poi_id") or "")
            if poi_id:
                unique.setdefault(poi_id, poi)
    return list(unique.values())


def enrich_accessibility(
    client: AmapClient,
    project_config: dict[str, Any],
    *,
    force: bool = False,
    limit: int | None = None,
    shids: list[str] | None = None,
) -> dict[str, Any]:
    hotels = _read_hotels()
    config = dict(project_config.get("amap_enrichment") or {})
    state_path = DATA_DIR / ENRICHMENT_STATE_RELATIVE
    state = _load_json(state_path)
    if not state:
        raise FileNotFoundError(
            "缺少高德酒店增强断点，请先运行 hotel-data enrich-hotels-amap"
        )
    entries = state.get("hotels") or {}
    eligible = [
        hotel
        for hotel in hotels.to_dict("records")
        if _valid_coordinates(
            (entries.get(str(hotel["flyai_shid"])) or {})
            .get("result", {})
            .get("amap_hotel_longitude"),
            (entries.get(str(hotel["flyai_shid"])) or {})
            .get("result", {})
            .get("amap_hotel_latitude"),
        )
    ]
    if shids:
        requested = {str(value) for value in shids}
        available = {str(hotel["flyai_shid"]) for hotel in eligible}
        missing = sorted(requested - available)
        if missing:
            raise ValueError(
                "以下酒店尚无可用高德坐标：" + "、".join(missing)
            )
        eligible = [
            hotel
            for hotel in eligible
            if str(hotel["flyai_shid"]) in requested
        ]
    if limit:
        if limit <= 0:
            raise ValueError("--limit 必须是正整数")
        eligible = eligible[:limit]
    processed_count = 0
    count_radius = int(config.get("metro_count_radius_m", 1000))
    maximum_search_radius = int(
        config.get("metro_max_search_radius_m", 5000)
    )
    configured_radii = [
        int(value)
        for value in (
            config.get("metro_search_radii_m")
            or [count_radius, 3000, maximum_search_radius]
        )
    ]
    search_radii = sorted(
        {
            min(max(value, count_radius), maximum_search_radius)
            for value in configured_radii
        }
    )
    max_records = int(config.get("around_max_records", 200))
    metro_type = str(config.get("metro_type", "150500"))

    with RunTracker("enrich-accessibility") as tracker:
        tracker.track_retries(client)
        state["last_accessibility_run_id"] = tracker.run_id
        for hotel in eligible:
            shid = str(hotel["flyai_shid"])
            entry = entries[shid]
            if entry.get("accessibility_status") == "enriched" and not force:
                saved_pois = _saved_metro_pois(entry)
                if saved_pois:
                    result = dict(entry["result"])
                    saved_search_radius = int(
                        result.get("metro_search_radius_m")
                        or maximum_search_radius
                    )
                    result.update(
                        _metro_metrics(
                            float(result["amap_hotel_longitude"]),
                            float(result["amap_hotel_latitude"]),
                            saved_pois,
                            count_radius_m=count_radius,
                            search_radius_m=saved_search_radius,
                        )
                    )
                    entry["result"] = result
                    entry["updated_at"] = iso_timestamp()
                    entries[shid] = entry
                continue
            result = dict(entry["result"])
            try:
                pois: list[dict[str, Any]] = []
                truncated = False
                raw_files: list[str] = []
                actual_search_radius = maximum_search_radius
                for search_radius in search_radii:
                    (
                        pois,
                        truncated,
                        radius_raw_files,
                    ) = _collect_around(
                        client,
                        longitude=float(result["amap_hotel_longitude"]),
                        latitude=float(result["amap_hotel_latitude"]),
                        radius_m=search_radius,
                        types=metro_type,
                        max_records=max_records,
                        operation="hotel_metro_around",
                        flyai_shid=shid,
                        run_id=tracker.run_id,
                        config=config,
                    )
                    raw_files.extend(radius_raw_files)
                    actual_search_radius = search_radius
                    if pois:
                        break
                result.update(
                    _metro_metrics(
                        float(result["amap_hotel_longitude"]),
                        float(result["amap_hotel_latitude"]),
                        pois,
                        count_radius_m=count_radius,
                        search_radius_m=actual_search_radius,
                    )
                )
                if truncated:
                    entry["metro_search_truncated"] = True
                entry.setdefault("raw_files", []).extend(raw_files)
                entry["result"] = result
                entry["accessibility_status"] = "enriched"
                entry["updated_at"] = iso_timestamp()
                entry.pop("last_error", None)
                tracker.record.success_count += 1
                processed_count += 1
            except Exception as exc:
                entry["accessibility_status"] = "failed"
                entry["last_error"] = str(exc)
                entry["updated_at"] = iso_timestamp()
                tracker.record.error_count += 1
                LOGGER.error("地铁便利度增强失败 flyai_shid=%s: %s", shid, exc)
            entries[shid] = entry
            state["hotels"] = entries
            state["updated_at"] = iso_timestamp()
            _atomic_write_json(state_path, state)

        decisions = _load_review_decisions(DATA_DIR / MATCH_REVIEW_RELATIVE)
        master = _write_state_outputs(hotels, state, decisions)
        materialization = materialize_enrichment()
        state["last_materialization"] = materialization
        state["updated_at"] = iso_timestamp()
        _atomic_write_json(state_path, state)

    distance_rows = materialization.get("observation_attraction_distances", 0)
    return {
        "eligible_matched_hotels": len(eligible),
        "processed_this_run": processed_count,
        "hotels_with_nearest_metro": int(
            master["nearest_metro_distance_m"].notna().sum()
        ),
        "observation_attraction_distances": distance_rows,
        "checkpoint": str(state_path),
        "materialization": materialization,
    }


def _derived_observation_fields(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    checkin = pd.to_datetime(result.get("checkin_date"), errors="coerce")
    collected = pd.to_datetime(
        result.get("collected_at"), errors="coerce", utc=True
    ).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    result["booking_lead_days"] = (
        checkin.dt.normalize() - collected.dt.normalize()
    ).dt.days.astype("Int64")
    result["is_weekend"] = checkin.dt.dayofweek.ge(5).astype("boolean")
    return result


def _add_attraction_distances(
    frame: pd.DataFrame,
    hotel_enrichment: pd.DataFrame,
    attractions: pd.DataFrame,
) -> pd.DataFrame:
    result = frame.copy()
    hotel_coordinates: dict[str, tuple[float, float]] = {}
    if not hotel_enrichment.empty:
        for row in hotel_enrichment.to_dict("records"):
            if _valid_coordinates(
                row.get("amap_hotel_longitude"),
                row.get("amap_hotel_latitude"),
            ):
                hotel_coordinates[str(row["flyai_shid"])] = (
                    float(row["amap_hotel_longitude"]),
                    float(row["amap_hotel_latitude"]),
                )
    attraction_coordinates: dict[str, tuple[float, float]] = {}
    if not attractions.empty:
        for row in attractions.to_dict("records"):
            if _valid_coordinates(row.get("longitude"), row.get("latitude")):
                attraction_coordinates[str(row["attraction_id"])] = (
                    float(row["longitude"]),
                    float(row["latitude"]),
                )

    def distance(row: pd.Series) -> float | None:
        hotel_coordinate = hotel_coordinates.get(str(row.get("flyai_shid")))
        attraction_coordinate = attraction_coordinates.get(
            str(row.get("attraction_id"))
        )
        if not hotel_coordinate or not attraction_coordinate:
            return None
        return round(
            haversine_m(
                hotel_coordinate[0],
                hotel_coordinate[1],
                attraction_coordinate[0],
                attraction_coordinate[1],
            )
            / 1000,
            3,
        )

    result["attraction_distance_km"] = result.apply(distance, axis=1)
    return result


def merge_enrichment_into_frames(
    hotels: pd.DataFrame,
    observations: pd.DataFrame,
    exposures: pd.DataFrame,
    attractions: pd.DataFrame,
    enrichment: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int | bool]]:
    hotel_count = len(hotels)
    observation_count = len(observations)
    exposure_count = len(exposures)
    for frame in (hotels, observations, exposures, enrichment):
        if "flyai_shid" in frame:
            frame["flyai_shid"] = frame["flyai_shid"].astype(str)
    if not enrichment.empty and enrichment["flyai_shid"].duplicated().any():
        raise RuntimeError("高德增强主数据的 flyai_shid 不是一对一，拒绝连接")
    normalized_enrichment = enrichment.reindex(columns=HOTEL_ENRICHMENT_COLUMNS)
    base_hotels = hotels.drop(
        columns=[
            column
            for column in HOTEL_ENRICHMENT_COLUMNS
            if column != "flyai_shid" and column in hotels
        ],
        errors="ignore",
    )
    if normalized_enrichment.empty:
        enriched_hotels = base_hotels.copy()
        for column in HOTEL_ENRICHMENT_COLUMNS[1:]:
            enriched_hotels[column] = pd.NA
    else:
        enriched_hotels = base_hotels.merge(
            normalized_enrichment,
            on="flyai_shid",
            how="left",
            validate="one_to_one",
        )

    enriched_observations = _derived_observation_fields(observations)
    enriched_exposures = _derived_observation_fields(exposures)
    enriched_observations = _add_attraction_distances(
        enriched_observations, normalized_enrichment, attractions
    )
    enriched_exposures = _add_attraction_distances(
        enriched_exposures, normalized_enrichment, attractions
    )
    if (
        len(enriched_hotels) != hotel_count
        or len(enriched_observations) != observation_count
        or len(enriched_exposures) != exposure_count
    ):
        raise RuntimeError("高德增强连接改变了正式数据行数，已中止写入")
    return (
        enriched_hotels,
        enriched_observations,
        enriched_exposures,
        {
            "hotel_rows_preserved": len(enriched_hotels) == hotel_count,
            "observation_rows_preserved": (
                len(enriched_observations) == observation_count
            ),
            "exposure_rows_preserved": len(enriched_exposures) == exposure_count,
            "hotels": len(enriched_hotels),
            "search_observations": len(enriched_observations),
            "search_exposures": len(enriched_exposures),
            "matched_hotels": int(
                enriched_hotels["amap_hotel_longitude"].notna().sum()
            ),
            "observation_attraction_distances": int(
                enriched_observations["attraction_distance_km"].notna().sum()
            ),
        },
    )


def materialize_enrichment() -> dict[str, int | bool]:
    processed = DATA_DIR / "processed"
    paths = {
        "hotels": processed / "hotels.csv",
        "observations": processed / "search_observations.csv",
        "exposures": processed / "search_exposures.csv",
        "attractions": processed / "attractions.csv",
    }
    missing = [
        str(path)
        for name, path in paths.items()
        if name != "attractions" and not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "缺少正式数据文件，无法写入高德增强：" + "、".join(missing)
        )
    hotels = pd.read_csv(paths["hotels"], dtype={"flyai_shid": "string"})
    observations = pd.read_csv(
        paths["observations"], dtype={"flyai_shid": "string"}
    )
    exposures = pd.read_csv(
        paths["exposures"], dtype={"flyai_shid": "string"}
    )
    attractions = (
        pd.read_csv(paths["attractions"])
        if paths["attractions"].exists()
        else pd.DataFrame()
    )
    master_path = DATA_DIR / ENRICHMENT_MASTER_RELATIVE
    enrichment = (
        pd.read_csv(master_path, dtype={"flyai_shid": "string"})
        if master_path.exists()
        else pd.DataFrame(columns=HOTEL_ENRICHMENT_COLUMNS)
    )
    (
        enriched_hotels,
        enriched_observations,
        enriched_exposures,
        stats,
    ) = merge_enrichment_into_frames(
        hotels,
        observations,
        exposures,
        attractions,
        enrichment,
    )
    _atomic_write_csv(enriched_hotels, paths["hotels"])
    _atomic_write_csv(enriched_observations, paths["observations"])
    _atomic_write_csv(enriched_exposures, paths["exposures"])
    return stats
