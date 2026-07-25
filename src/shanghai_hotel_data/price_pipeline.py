from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .flyai import (
    FlyAIClient,
    FlyAIRiskControlError,
    parse_hotel_search_response,
)
from .settings import CONFIG_DIR, DATA_DIR
from .storage import RunTracker, save_raw_json
from .utils import iso_timestamp, now_shanghai, parse_date


LOGGER = logging.getLogger("shanghai_hotel_data")
SNAPSHOT_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
TARGET_METADATA_COLUMNS = (
    "date_type",
    "label",
    "analysis_group",
    "weekday_name",
    "is_holiday",
)
WEEKDAY_NAMES = (
    "星期一",
    "星期二",
    "星期三",
    "星期四",
    "星期五",
    "星期六",
    "星期日",
)
OBSERVATION_COLUMNS = [
    "collected_at",
    "checkin_date",
    "checkout_date",
    "attraction_id",
    "attraction_name",
    "flyai_shid",
    "hotel_id",
    "hotel_name",
    "address",
    "brand_name",
    "star_level",
    "score",
    "score_description",
    "review_text",
    "longitude",
    "latitude",
    "coordinate_system",
    "detail_url",
    "main_image_url",
    "decoration_time",
    "search_rank",
    "display_price_raw",
    "display_price",
    "price_visible",
    "currency",
    "price_basis",
    "source",
    "date_type",
    "date_label",
    "analysis_group",
    "weekday_name",
    "is_holiday",
    "snapshot_label",
    "collection_run_id",
]


def load_target_dates(path: Path | None = None) -> pd.DataFrame:
    path = path or CONFIG_DIR / "target_dates.csv"
    frame = pd.read_csv(path, dtype=str)
    required = {"checkin_date", *TARGET_METADATA_COLUMNS}
    if not required.issubset(frame.columns):
        raise ValueError(f"入住日期配置缺少字段: {sorted(required - set(frame.columns))}")
    frame["checkin_date"] = pd.to_datetime(
        frame["checkin_date"], errors="raise"
    ).dt.date
    if frame["checkin_date"].duplicated().any():
        raise ValueError("target_dates.csv 存在重复入住日期")
    holiday_values = frame["is_holiday"].fillna("").str.strip().str.lower()
    if (~holiday_values.isin({"true", "false"})).any():
        raise ValueError("target_dates.csv 的 is_holiday 只能填写 true 或 false")
    frame["is_holiday"] = holiday_values.eq("true")
    expected_weekdays = frame["checkin_date"].map(
        lambda value: WEEKDAY_NAMES[value.weekday()]
    )
    if frame["weekday_name"].ne(expected_weekdays).any():
        invalid_dates = ", ".join(
            value.isoformat()
            for value in frame.loc[
                frame["weekday_name"].ne(expected_weekdays), "checkin_date"
            ]
        )
        raise ValueError(f"target_dates.csv 星期标签与日期不一致: {invalid_dates}")
    return frame.sort_values("checkin_date").reset_index(drop=True)


def validate_snapshot_label(snapshot_label: str) -> str:
    label = str(snapshot_label or "").strip()
    if not SNAPSHOT_LABEL_RE.fullmatch(label):
        raise ValueError(
            "snapshot_label 必须为1—40位字母、数字、下划线或连字符，且以字母或数字开头"
        )
    return label


def validate_future_dates(target_dates: pd.DataFrame) -> None:
    today = now_shanghai().date()
    expired = target_dates[target_dates["checkin_date"] <= today]
    if not expired.empty:
        dates = ", ".join(value.isoformat() for value in expired["checkin_date"])
        raise RuntimeError(
            f"入住日期已经到期或不是未来日期: {dates}。"
            "请先更新 config/target_dates.csv；程序不会自动改日期。"
        )


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError(f"快照清单格式错误: {path}")
    return value


def _formal_snapshot_labels(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        frame = pd.read_csv(
            path,
            dtype=str,
            usecols=lambda column: column == "snapshot_label",
        )
    except (OSError, ValueError, pd.errors.ParserError):
        return set()
    if "snapshot_label" not in frame:
        return set()
    return set(frame["snapshot_label"].dropna().astype(str))


def ensure_snapshot_label_available(path: Path, snapshot_label: str) -> None:
    if snapshot_label in _formal_snapshot_labels(path):
        raise RuntimeError(
            f"快照标签 {snapshot_label!r} 已经成功写入，拒绝重复采集。"
            "请使用另一个标签。"
        )


def _validate_snapshot_interval(
    output: Path,
    *,
    minimum_hours: float,
    maximum_hours: float,
) -> None:
    if not output.exists():
        return
    frame = pd.read_csv(output, usecols=["snapshot_label", "collected_at"])
    if frame.empty or frame["snapshot_label"].nunique() == 0:
        return
    if frame["snapshot_label"].nunique() >= 2:
        raise RuntimeError("正式数据已经包含两次快照，不应继续采集第三次")
    previous = pd.to_datetime(frame["collected_at"], errors="coerce", utc=True).min()
    if pd.isna(previous):
        raise RuntimeError("无法读取第一次快照采集时间，不能校验快照间隔")
    current = pd.Timestamp(now_shanghai()).tz_convert("UTC")
    elapsed = (current - previous).total_seconds() / 3600
    if elapsed < minimum_hours or elapsed > maximum_hours:
        raise RuntimeError(
            f"距第一次快照 {elapsed:.2f} 小时，不在允许的"
            f" {minimum_hours:g}—{maximum_hours:g} 小时范围内。"
        )


def _append_snapshot_atomically(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    incoming = frame.reindex(columns=OBSERVATION_COLUMNS)
    if path.exists():
        existing = pd.read_csv(path, dtype=str)
        if list(existing.columns) != OBSERVATION_COLUMNS:
            raise RuntimeError(
                "现有 search_observations_raw.csv 字段结构不兼容，请先备份并检查。"
            )
        combined = pd.concat([existing, incoming], ignore_index=True)
    else:
        combined = incoming
    temporary = path.with_name(f".{path.name}.tmp")
    combined.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def _context_id(attraction_id: str, checkin_date: str) -> str:
    return f"{attraction_id}__{checkin_date}"


def _load_attractions() -> pd.DataFrame:
    path = DATA_DIR / "processed" / "attractions.csv"
    if not path.exists():
        raise FileNotFoundError(
            "缺少 processed/attractions.csv，请先运行 hotel-data collect-attractions"
        )
    frame = pd.read_csv(path, dtype=str)
    required = {"attraction_id", "attraction_name"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError("景点表为空或字段不完整，不能采集飞猪AI搜索结果")
    if frame["attraction_id"].duplicated().any():
        raise RuntimeError("景点表存在重复 attraction_id")
    return frame.sort_values("attraction_id").reset_index(drop=True)


def collect_prices(
    client: FlyAIClient,
    config: dict[str, Any],
    *,
    snapshot_label: str,
    target_dates_path: Path | None = None,
) -> dict[str, Any]:
    snapshot_label = validate_snapshot_label(snapshot_label)
    target_dates = load_target_dates(target_dates_path)
    validate_future_dates(target_dates)
    attractions = _load_attractions()
    expected_context_count = len(attractions) * len(target_dates)

    output = DATA_DIR / "interim" / "search_observations_raw.csv"
    manifest_path = DATA_DIR / "interim" / "flyai_runs" / f"{snapshot_label}.json"
    formal_labels = _formal_snapshot_labels(output)
    if manifest_path.exists():
        existing_manifest = _read_json(manifest_path)
        if existing_manifest.get("status") == "finalized":
            rows_written = int(existing_manifest.get("rows_written", 0))
            if rows_written and snapshot_label not in formal_labels:
                raise RuntimeError(
                    "快照清单已完成，但正式CSV缺少该标签；请先恢复或检查文件。"
                )
            return {
                "snapshot_label": snapshot_label,
                "status": "already_finalized",
                "query_contexts_completed": len(
                    existing_manifest.get("contexts", {})
                ),
                "rows_written": rows_written,
            }
    if snapshot_label in formal_labels:
        if manifest_path.exists():
            manifest = _read_json(manifest_path)
            if len(manifest.get("contexts", {})) == expected_context_count:
                matching_rows = pd.read_csv(
                    output, usecols=["snapshot_label"]
                )["snapshot_label"].astype(str).eq(snapshot_label).sum()
                manifest["status"] = "finalized"
                manifest["finalized_at"] = iso_timestamp()
                manifest["updated_at"] = iso_timestamp()
                manifest["rows_written"] = int(matching_rows)
                _atomic_json(manifest_path, manifest)
                return {
                    "snapshot_label": snapshot_label,
                    "status": "recovered_after_atomic_write",
                    "query_contexts_completed": len(manifest.get("contexts", {})),
                    "rows_written": int(matching_rows),
                }
        ensure_snapshot_label_available(output, snapshot_label)

    if not manifest_path.exists():
        _validate_snapshot_interval(
            output,
            minimum_hours=float(config.get("minimum_snapshot_interval_hours", 22)),
            maximum_hours=float(config.get("maximum_snapshot_interval_hours", 26)),
        )

    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        if manifest.get("snapshot_label") != snapshot_label:
            raise RuntimeError("快照清单标签不一致")
        if int(manifest.get("expected_context_count", -1)) != expected_context_count:
            raise RuntimeError(
                "快照清单与当前景点/日期配置不一致；为避免混采，不能继续。"
            )
    else:
        manifest = {
            "version": 1,
            "snapshot_label": snapshot_label,
            "status": "running",
            "run_id": "",
            "started_at": iso_timestamp(),
            "updated_at": iso_timestamp(),
            "expected_context_count": expected_context_count,
            "contexts": {},
        }

    request_delay = max(float(config.get("request_interval_seconds", 6.0)), 0)
    request_batch_size = max(int(config.get("request_batch_size", 10)), 0)
    request_batch_pause = max(
        float(config.get("request_batch_pause_seconds", 60.0)), 0
    )
    risk_control_cooldown = max(
        float(config.get("risk_control_cooldown_seconds", 1800.0)), 0
    )
    risk_control_detected_at = manifest.get("risk_control_detected_at")
    if risk_control_detected_at and risk_control_cooldown:
        try:
            elapsed = (
                now_shanghai() - pd.Timestamp(str(risk_control_detected_at)).to_pydatetime()
            ).total_seconds()
        except (TypeError, ValueError):
            elapsed = risk_control_cooldown
        remaining = risk_control_cooldown - elapsed
        if remaining > 0:
            remaining_minutes = max(1, int(remaining / 60) + 1)
            raise RuntimeError(
                "上次请求触发飞猪AI服务端风控；为避免延长限制，"
                f"请约 {remaining_minutes} 分钟后使用相同 --snapshot-label 续跑。"
            )

    with RunTracker("collect-prices") as tracker:
        tracker.track_retries(client)
        if not manifest["run_id"]:
            manifest["run_id"] = tracker.run_id
            _atomic_json(manifest_path, manifest)
        completed_before = len(manifest["contexts"])
        calls_this_run = 0

        targets = target_dates.to_dict("records")
        attraction_rows = attractions.to_dict("records")
        for attraction in attraction_rows:
            for target in targets:
                checkin = parse_date(target["checkin_date"])
                checkout = checkin + timedelta(days=1)
                context_id = _context_id(
                    str(attraction["attraction_id"]), checkin.isoformat()
                )
                if context_id in manifest["contexts"]:
                    continue
                try:
                    payload = client.search_hotels(
                        destination_name=str(
                            config.get("flyai_destination_name", "上海")
                        ),
                        poi_name=str(attraction["attraction_name"]),
                        hotel_types=str(config.get("flyai_hotel_types", "酒店")),
                        sort=str(config.get("flyai_sort", "distance_asc")),
                        checkin_date=checkin.isoformat(),
                        checkout_date=checkout.isoformat(),
                    )
                except FlyAIRiskControlError as exc:
                    manifest["last_error_type"] = "risk_control"
                    manifest["risk_control_detected_at"] = iso_timestamp()
                    manifest["updated_at"] = iso_timestamp()
                    _atomic_json(manifest_path, manifest)
                    raise FlyAIRiskControlError(
                        f"{exc} 当前快照已安全保存 "
                        f"{len(manifest['contexts'])}/{expected_context_count} 个场景；"
                        f"至少冷却 {risk_control_cooldown / 60:.0f} 分钟后再续跑。"
                    ) from exc
                calls_this_run += 1
                collected_at = iso_timestamp()
                parsed_rows, missing_shid_count = parse_hotel_search_response(payload)
                enriched: list[dict[str, Any]] = []
                for row in parsed_rows[: int(config.get("flyai_max_results_per_query", 10))]:
                    enriched.append(
                        {
                            **row,
                            "collected_at": collected_at,
                            "checkin_date": checkin.isoformat(),
                            "checkout_date": checkout.isoformat(),
                            "attraction_id": attraction["attraction_id"],
                            "attraction_name": attraction["attraction_name"],
                            "date_type": target["date_type"],
                            "date_label": target["label"],
                            "analysis_group": target["analysis_group"],
                            "weekday_name": target["weekday_name"],
                            "is_holiday": bool(target["is_holiday"]),
                            "snapshot_label": snapshot_label,
                            "collection_run_id": manifest["run_id"],
                        }
                    )
                raw_path = save_raw_json(
                    "flyai",
                    "search_hotel",
                    payload,
                    run_id=manifest["run_id"],
                    metadata={
                        "attraction_id": attraction["attraction_id"],
                        "attraction_name": attraction["attraction_name"],
                        "checkin_date": checkin.isoformat(),
                        "checkout_date": checkout.isoformat(),
                        "snapshot_label": snapshot_label,
                    },
                )
                try:
                    raw_file = str(raw_path.relative_to(DATA_DIR))
                except ValueError:
                    raw_file = str(raw_path)
                manifest["contexts"][context_id] = {
                    "attraction_id": attraction["attraction_id"],
                    "checkin_date": checkin.isoformat(),
                    "checkout_date": checkout.isoformat(),
                    "collected_at": collected_at,
                    "raw_file": raw_file,
                    "row_count": len(enriched),
                    "missing_shid_count": missing_shid_count,
                    "rows": enriched,
                }
                manifest.pop("last_error_type", None)
                manifest.pop("risk_control_detected_at", None)
                manifest["updated_at"] = iso_timestamp()
                _atomic_json(manifest_path, manifest)
                tracker.record.success_count += len(enriched)
                tracker.record.empty_count += int(not enriched)
                LOGGER.info(
                    "完成 %s：%s / %s（%d条，进度 %d/%d）",
                    snapshot_label,
                    attraction["attraction_name"],
                    checkin.isoformat(),
                    len(enriched),
                    len(manifest["contexts"]),
                    expected_context_count,
                )
                has_more = len(manifest["contexts"]) < expected_context_count
                if (
                    has_more
                    and request_batch_size
                    and calls_this_run % request_batch_size == 0
                    and request_batch_pause
                ):
                    LOGGER.info(
                        "本轮已完成 %d 次请求，主动冷却 %.0f 秒以降低风控风险",
                        calls_this_run,
                        request_batch_pause,
                    )
                    time.sleep(request_batch_pause)
                elif request_delay and has_more:
                    time.sleep(request_delay)

        if len(manifest["contexts"]) != expected_context_count:
            raise RuntimeError(
                f"快照仅完成 {len(manifest['contexts'])}/{expected_context_count} 个查询场景"
            )
        all_rows = [
            row
            for context in manifest["contexts"].values()
            for row in context.get("rows", [])
        ]
        frame = pd.DataFrame(all_rows).reindex(columns=OBSERVATION_COLUMNS)
        duplicate_key = [
            "snapshot_label",
            "attraction_id",
            "checkin_date",
            "flyai_shid",
        ]
        if not frame.empty and frame.duplicated(duplicate_key).any():
            raise RuntimeError("完成清单中出现重复搜索观测，拒绝写入正式CSV")
        _append_snapshot_atomically(output, frame)
        manifest["status"] = "finalized"
        manifest["finalized_at"] = iso_timestamp()
        manifest["rows_written"] = len(frame)
        manifest["updated_at"] = iso_timestamp()
        _atomic_json(manifest_path, manifest)
        return {
            "snapshot_label": snapshot_label,
            "status": "finalized",
            "expected_query_contexts": expected_context_count,
            "query_contexts_completed": len(manifest["contexts"]),
            "resumed_contexts": completed_before,
            "requests_this_run": calls_this_run,
            "rows_written": len(frame),
            "priced_rows": int(frame["price_visible"].fillna(False).sum())
            if not frame.empty
            else 0,
            "maximum_possible_rows": expected_context_count
            * int(config.get("flyai_max_results_per_query", 10)),
        }
