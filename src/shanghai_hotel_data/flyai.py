from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from datetime import date
from pathlib import Path
from typing import Any

from .settings import PROJECT_ROOT
from .utils import stable_hash, to_float


class FlyAIError(RuntimeError):
    """飞猪AI命令调用失败。"""


class FlyAIFatalError(FlyAIError):
    """鉴权、参数或额度错误；重试不会解决。"""


class FlyAIRiskControlError(FlyAIFatalError):
    """服务端风控拒绝；继续自动请求可能延长限制。"""


ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PRICE_RE = re.compile(r"(?:¥|￥|RMB|CNY)?\s*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)", re.I)
NON_CNY_RE = re.compile(r"(?:USD|US\$|EUR|GBP|\$|€|£)", re.I)
RISK_CONTROL_MARKERS = (
    "abnormal access behavior detected by risk control",
    "forbidden.riskcontrol",
)
FATAL_ERROR_MARKERS = (
    "unauthorized",
    "authentication",
    "invalid api key",
    "invalid_api_key",
    "api key",
    "apikey",
    "鉴权",
    "认证失败",
    "密钥",
    "invalid parameter",
    "invalid argument",
    "unknown option",
    "error: option",
    "must be",
    "is required",
    "http 400",
    "http 401",
    "http 403",
    "http 429",
    "参数错误",
    "参数无效",
    "quota",
    "rate limit",
    "call limited",
    "额度",
    "限流",
)


def build_search_hotel_arguments(
    *,
    destination_name: str,
    poi_name: str,
    checkin_date: date | str,
    checkout_date: date | str,
    hotel_types: str = "酒店",
    sort: str = "distance_asc",
    hotel_stars: str = "",
) -> list[str]:
    arguments = [
        "search-hotel",
        "--dest-name",
        str(destination_name),
        "--poi-name",
        str(poi_name),
        "--hotel-types",
        str(hotel_types),
        "--sort",
        str(sort),
        "--check-in-date",
        str(checkin_date),
        "--check-out-date",
        str(checkout_date),
    ]
    if str(hotel_stars).strip():
        arguments.extend(["--hotel-stars", str(hotel_stars).strip()])
    return arguments


def parse_cny_price(value: Any) -> float | None:
    if value in (None, "", [], {}):
        return None
    if isinstance(value, (int, float)):
        return float(value) if float(value) > 0 else None
    text = str(value).strip()
    if not text:
        return None
    if NON_CNY_RE.search(text):
        return None
    match = PRICE_RE.search(text)
    if not match:
        return None
    amount = float(match.group(1).replace(",", ""))
    return amount if amount > 0 else None


def _extract_json(stdout: str) -> dict[str, Any]:
    text = ANSI_RE.sub("", stdout).strip()
    if not text:
        raise FlyAIError("飞猪AI CLI没有输出JSON")
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    candidates: list[tuple[int, dict[str, Any]]] = []
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, consumed = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            candidates.append((consumed, value))
    if not candidates:
        raise FlyAIError("无法从飞猪AI CLI输出中解析JSON")
    return max(candidates, key=lambda item: item[0])[1]


def _item_list(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data")
    if isinstance(data, dict) and isinstance(data.get("itemList"), list):
        return [item for item in data["itemList"] if isinstance(item, dict)]
    if isinstance(payload.get("itemList"), list):
        return [item for item in payload["itemList"] if isinstance(item, dict)]
    return []


def _is_explicitly_successful_search_response(payload: dict[str, Any]) -> bool:
    """Return whether a payload is a complete, successful hotel-search response."""
    data = payload.get("data")
    return (
        str(payload.get("status")).strip() == "0"
        and str(payload.get("message")).strip().lower() == "success"
        and isinstance(data, dict)
        and isinstance(data.get("itemList"), list)
    )


def parse_hotel_search_response(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    seen_shids: set[str] = set()
    missing_shid_count = 0
    for rank, item in enumerate(_item_list(payload), start=1):
        shid = str(item.get("shId") or item.get("shid") or "").strip()
        if not shid:
            missing_shid_count += 1
            continue
        if shid in seen_shids:
            continue
        seen_shids.add(shid)
        price_raw = item.get("price")
        price = parse_cny_price(price_raw)
        rows.append(
            {
                "flyai_shid": shid,
                "hotel_id": f"H_FLYAI_{stable_hash(shid, length=16)}",
                "hotel_name": str(item.get("name") or "").strip(),
                "address": str(item.get("address") or "").strip(),
                "brand_name": str(item.get("brandName") or "").strip(),
                "star_level": str(item.get("star") or "").strip(),
                "score": to_float(item.get("score")),
                "score_description": str(item.get("scoreDesc") or "").strip(),
                "review_text": str(item.get("review") or "").strip(),
                "interests_poi": str(item.get("interestsPoi") or "").strip(),
                "longitude": to_float(item.get("longitude")),
                "latitude": to_float(item.get("latitude")),
                "detail_url": str(item.get("detailUrl") or "").strip(),
                "main_image_url": str(item.get("mainPic") or "").strip(),
                "decoration_time": str(item.get("decorationTime") or "").strip(),
                "search_rank": rank,
                "display_price_raw": "" if price_raw is None else str(price_raw),
                "display_price": price,
                "price_visible": price is not None,
                "currency": "CNY" if price is not None else "",
                "price_basis": "flyai_search_display_price",
                "source": "flyai.search_hotels",
                "coordinate_system": "provider_unspecified",
            }
        )
    return rows, missing_shid_count


class FlyAIClient:
    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 60,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1,
        project_root: Path | None = None,
        node_executable: str | None = None,
    ) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.project_root = project_root or PROJECT_ROOT
        self.node_executable = node_executable
        self.retry_count = 0

    def _redact(self, value: str) -> str:
        return value.replace(self.api_key, "***") if self.api_key else value

    def _command_prefix(self) -> list[str]:
        node = self.node_executable or shutil.which("node")
        bundle = (
            self.project_root
            / "node_modules"
            / "@fly-ai"
            / "flyai-cli"
            / "dist"
            / "flyai-bundle.cjs"
        )
        if not node:
            raise FlyAIFatalError("未找到Node.js。请安装Node.js 18+并确认 node --version。")
        if not bundle.exists():
            raise FlyAIFatalError(
                "未找到项目本地飞猪AI CLI。请在项目根目录运行 npm install。"
            )
        return [node, str(bundle)]

    def search_hotels(
        self,
        *,
        destination_name: str,
        poi_name: str,
        checkin_date: date | str,
        checkout_date: date | str,
        hotel_types: str = "酒店",
        sort: str = "distance_asc",
        hotel_stars: str = "",
    ) -> dict[str, Any]:
        command = self._command_prefix() + build_search_hotel_arguments(
            destination_name=destination_name,
            poi_name=poi_name,
            hotel_types=hotel_types,
            sort=sort,
            hotel_stars=hotel_stars,
            checkin_date=checkin_date,
            checkout_date=checkout_date,
        )
        environment = os.environ.copy()
        environment["FLYAI_API_KEY"] = self.api_key
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                completed = subprocess.run(
                    command,
                    cwd=self.project_root,
                    env=environment,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_seconds,
                    check=False,
                    shell=False,
                )
                combined = f"{completed.stdout}\n{completed.stderr}".strip()
                payload: dict[str, Any] | None = None
                try:
                    payload = _extract_json(completed.stdout)
                except FlyAIError:
                    if completed.returncode == 0:
                        raise

                if completed.returncode != 0:
                    error = FlyAIError(
                        "飞猪AI CLI退出码"
                        f"{completed.returncode}: {self._redact(combined[-500:])}"
                    )
                    lowered = combined.lower()
                    if any(marker in lowered for marker in RISK_CONTROL_MARKERS):
                        raise FlyAIRiskControlError(
                            "飞猪AI服务端触发风控（HTTP 403）。"
                            "采集编排器将保存断点并按配置冷却后重试。"
                        )
                    if any(marker in lowered for marker in FATAL_ERROR_MARKERS):
                        raise FlyAIFatalError(str(error))
                    # flyai-cli 1.0.16 can abort in libuv during process.exit() on
                    # Windows after it has already printed a complete response.
                    # Preserve strict exit-code handling unless stdout proves that
                    # the requested hotel search itself completed successfully.
                    if payload is None or not _is_explicitly_successful_search_response(
                        payload
                    ):
                        raise error

                if payload is None:
                    raise FlyAIError("飞猪AI CLI没有输出JSON")
                if "system_error" in completed.stderr.lower() or (
                    set(payload).issuperset({"tool", "arguments"})
                    and "data" not in payload
                ):
                    raise FlyAIFatalError(
                        "飞猪AI CLI未连接到服务。请检查FLYAI_API_KEY和官方CLI配置。"
                    )
                serialized = json.dumps(payload, ensure_ascii=False)
                lowered_serialized = serialized.lower()
                if any(
                    marker in lowered_serialized for marker in RISK_CONTROL_MARKERS
                ):
                    raise FlyAIRiskControlError(
                        "飞猪AI服务端触发风控（HTTP 403）。"
                        "采集编排器将保存断点并按配置冷却后重试。"
                    )
                if any(
                    marker in lowered_serialized for marker in FATAL_ERROR_MARKERS
                ):
                    raise FlyAIFatalError(
                        "飞猪AI返回不可重试错误: "
                        f"{self._redact(serialized[-500:])}"
                    )
                return payload
            except FlyAIFatalError:
                raise
            except (subprocess.TimeoutExpired, OSError, FlyAIError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                self.retry_count += 1
                time.sleep(self.retry_backoff_seconds * (2**attempt))
        raise FlyAIError(f"飞猪AI调用在重试后仍失败: {last_error}") from last_error
