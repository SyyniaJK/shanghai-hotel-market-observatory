from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import unicodedata
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Iterator
from zoneinfo import ZoneInfo


SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
HOTEL_SUFFIX_RE = re.compile(
    r"(酒店|宾馆|饭店|旅馆|客栈|公寓|度假村|民宿|旗舰店|总店|分店|店)$"
)


def configure_console_encoding() -> None:
    """Keep Chinese CLI output readable under legacy Windows code pages."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def now_shanghai() -> datetime:
    return datetime.now(tz=SHANGHAI_TZ)


def iso_timestamp(value: datetime | None = None) -> str:
    return (value or now_shanghai()).isoformat(timespec="seconds")


def compact_timestamp(value: datetime | None = None) -> str:
    return (value or now_shanghai()).strftime("%Y%m%dT%H%M%S%f")


def normalize_name(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower()
    # OTA和地图平台经常一个保留“（上海外滩店）”，另一个只保留品牌名。
    # 括号内门店说明不参与自动匹配，但原始名称仍会单独保存。
    text = re.sub(r"[\(（【\[].*?[\)）】\]]", "", text)
    text = re.sub(r"[\s·•・\-—_（）()【】\[\]<>《》,，.。/\\]+", "", text)
    text = re.sub(r"^上海(?:市)?", "", text)
    previous = None
    while previous != text:
        previous = text
        text = HOTEL_SUFFIX_RE.sub("", text)
    return text


def similarity(left: Any, right: Any) -> float:
    a = normalize_name(left)
    b = normalize_name(right)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.94
    return SequenceMatcher(None, a, b).ratio()


def parse_location(value: Any) -> tuple[float, float]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return float(value[0]), float(value[1])
    if not isinstance(value, str) or "," not in value:
        raise ValueError(f"无效经纬度: {value!r}")
    longitude, latitude = value.split(",", maxsplit=1)
    return float(longitude), float(latitude)


def haversine_m(
    lon1: float, lat1: float, lon2: float, lat2: float
) -> float:
    radius = 6_371_008.8
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return 2 * radius * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def stable_hash(*parts: Any, length: int = 20) -> str:
    raw = "|".join("" if part is None else str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def iter_chunks(values: list[Any], size: int) -> Iterator[list[Any]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def recursive_find(data: Any, key: str) -> Iterator[Any]:
    if isinstance(data, dict):
        for current_key, value in data.items():
            if current_key == key:
                yield value
            yield from recursive_find(value, key)
    elif isinstance(data, list):
        for value in data:
            yield from recursive_find(value, key)


def ensure_list(value: Any, wrapper_key: str | None = None) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and wrapper_key and wrapper_key in value:
        return ensure_list(value[wrapper_key])
    return [value]


def parse_json_maybe(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def parse_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()[:10]
    return date.fromisoformat(text)


def to_float(value: Any) -> float | None:
    if value in (None, "", [], {}):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def redact_params(params: dict[str, Any]) -> dict[str, Any]:
    redacted = dict(params)
    for key in ("app_key", "sign", "session", "key"):
        if key in redacted and redacted[key]:
            value = str(redacted[key])
            redacted[key] = f"{value[:3]}***{value[-2:]}" if len(value) > 6 else "***"
    return redacted


def first_dict(values: Iterable[Any]) -> dict[str, Any] | None:
    for value in values:
        if isinstance(value, dict):
            return value
    return None
