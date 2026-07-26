from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .flyai import FlyAIClient, FlyAIRiskControlError, parse_hotel_search_response
from .settings import CONFIG_DIR, DATA_DIR
from .storage import RunTracker, save_raw_json
from .utils import iso_timestamp, now_shanghai, parse_date


LOGGER = logging.getLogger("shanghai_hotel_data")
STUDY_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$")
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
ALLOWED_SORTS = {
    "distance_asc",
    "rate_desc",
    "price_asc",
    "price_desc",
    "no_rank",
}
EXPOSURE_COLUMNS = [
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
    "interests_poi",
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
    "study_label",
    "query_block",
    "query_block_order",
    "query_sort",
    "hotel_stars_filter",
    "collection_run_id",
]


def load_target_dates(path: Path | None = None) -> pd.DataFrame:
    path = path or CONFIG_DIR / "target_dates.csv"
    frame = pd.read_csv(path, dtype=str)
    required = {"checkin_date", *TARGET_METADATA_COLUMNS}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"入住日期配置缺少字段: {sorted(required - set(frame.columns))}"
        )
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


def validate_study_label(study_label: str) -> str:
    label = str(study_label or "").strip()
    if not STUDY_LABEL_RE.fullmatch(label):
        raise ValueError(
            "study_label 必须为1—40位字母、数字、下划线或连字符，"
            "且以字母或数字开头"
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


def load_query_blocks(config: dict[str, Any]) -> list[dict[str, Any]]:
    configured = config.get("query_blocks")
    if not isinstance(configured, list) or not configured:
        raise ValueError("project.json 缺少 query_blocks")
    blocks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for order, item in enumerate(configured, start=1):
        if not isinstance(item, dict):
            raise ValueError("query_blocks 每一项必须为对象")
        block_id = str(item.get("query_block") or "").strip()
        query_sort = str(item.get("query_sort") or "").strip()
        hotel_stars = str(item.get("hotel_stars") or "").strip()
        if not STUDY_LABEL_RE.fullmatch(block_id):
            raise ValueError(f"无效 query_block: {block_id!r}")
        if block_id in seen:
            raise ValueError(f"重复 query_block: {block_id}")
        if query_sort not in ALLOWED_SORTS:
            raise ValueError(f"不支持的飞猪排序: {query_sort}")
        if hotel_stars:
            stars = [part.strip() for part in hotel_stars.split(",")]
            if any(part not in {"1", "2", "3", "4", "5"} for part in stars):
                raise ValueError(f"无效 hotel_stars: {hotel_stars}")
        seen.add(block_id)
        blocks.append(
            {
                "query_block": block_id,
                "query_block_order": order,
                "query_sort": query_sort,
                "hotel_stars": hotel_stars,
            }
        )
    return blocks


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
        raise RuntimeError(f"研究清单格式错误: {path}")
    return value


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


def _plan_hash(
    *,
    study_label: str,
    attractions: pd.DataFrame,
    target_dates: pd.DataFrame,
    blocks: list[dict[str, Any]],
    config: dict[str, Any],
) -> str:
    payload = {
        "study_label": study_label,
        "attractions": attractions[
            ["attraction_id", "attraction_name"]
        ].to_dict("records"),
        "target_dates": [
            {
                **row,
                "checkin_date": parse_date(row["checkin_date"]).isoformat(),
                "is_holiday": bool(row["is_holiday"]),
            }
            for row in target_dates.to_dict("records")
        ],
        "blocks": blocks,
        "destination": str(config.get("flyai_destination_name", "上海")),
        "hotel_types": str(config.get("flyai_hotel_types", "酒店")),
        "max_results": int(config.get("flyai_max_results_per_query", 10)),
        "target_priced_observations": int(
            config.get("target_priced_observations", 1500)
        ),
    }
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _context_id(query_block: str, attraction_id: str, checkin_date: str) -> str:
    return f"{query_block}__{attraction_id}__{checkin_date}"


def _manifest_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in manifest.get("blocks", {}).values():
        if block.get("status") != "finalized":
            continue
        for context in block.get("contexts", {}).values():
            rows.extend(context.get("rows", []))
    return rows


def _write_formal_exposures(
    output: Path, manifest: dict[str, Any]
) -> pd.DataFrame:
    study_label = str(manifest["study_label"])
    incoming = pd.DataFrame(_manifest_rows(manifest)).reindex(columns=EXPOSURE_COLUMNS)
    if output.exists():
        existing = pd.read_csv(output, dtype=str)
        if list(existing.columns) != EXPOSURE_COLUMNS:
            raise RuntimeError(
                "现有 search_exposures_raw.csv 字段结构不兼容；"
                "请先归档旧数据。"
            )
        existing = existing.loc[
            ~existing["study_label"].astype(str).eq(study_label)
        ]
        combined = pd.DataFrame(
            [*existing.to_dict("records"), *incoming.to_dict("records")],
            columns=EXPOSURE_COLUMNS,
        )
    else:
        combined = incoming
    key = [
        "study_label",
        "query_block",
        "attraction_id",
        "checkin_date",
        "flyai_shid",
    ]
    if not combined.empty and combined.duplicated(key).any():
        raise RuntimeError("正式搜索曝光出现重复键，拒绝写入")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    combined.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, output)
    return incoming


def archive_legacy_data() -> dict[str, Any]:
    """Archive the old snapshot-shaped outputs once, without touching .env."""
    legacy_indicators = [
        DATA_DIR / "interim" / "search_observations_raw.csv",
        DATA_DIR / "interim" / "flyai_runs",
        DATA_DIR / "processed" / "search_changes.csv",
    ]
    if not any(path.exists() for path in legacy_indicators):
        return {"archived": False, "files_moved": 0}
    archive = DATA_DIR / "archive" / "legacy_snapshot_1_20260726"
    if archive.exists() and any(archive.iterdir()):
        raise RuntimeError(
            f"旧数据归档目录已存在且非空: {archive}；请检查后再运行。"
        )
    archive.mkdir(parents=True, exist_ok=True)
    logs_root = (DATA_DIR / "logs").resolve()
    for handler in list(logging.getLogger().handlers):
        if not isinstance(handler, logging.FileHandler):
            continue
        try:
            handler_path = Path(handler.baseFilename).resolve()
            targets_legacy_logs = handler_path.is_relative_to(logs_root)
        except (OSError, ValueError):
            targets_legacy_logs = False
        if targets_legacy_logs:
            logging.getLogger().removeHandler(handler)
            handler.close()
    moved = 0
    for directory_name in ("raw", "interim", "processed", "quarantine", "logs"):
        source_dir = DATA_DIR / directory_name
        if not source_dir.exists():
            continue
        destination_dir = archive / directory_name
        destination_dir.mkdir(parents=True, exist_ok=True)
        for child in source_dir.iterdir():
            if child.name == ".gitkeep":
                continue
            shutil.move(str(child), str(destination_dir / child.name))
            moved += 1
    database = DATA_DIR / "shanghai_hotel_prices.sqlite"
    if database.exists():
        shutil.move(str(database), str(archive / database.name))
        moved += 1
    return {
        "archived": True,
        "archive_path": str(archive),
        "files_moved": moved,
    }


def _new_manifest(
    *,
    study_label: str,
    plan_hash: str,
    blocks: list[dict[str, Any]],
    expected_contexts: int,
    target_priced: int,
) -> dict[str, Any]:
    return {
        "version": 2,
        "study_label": study_label,
        "plan_hash": plan_hash,
        "status": "running",
        "started_at": iso_timestamp(),
        "updated_at": iso_timestamp(),
        "target_priced_observations": target_priced,
        "expected_contexts_per_block": expected_contexts,
        "risk_control_events": 0,
        "blocks": {
            block["query_block"]: {
                **block,
                "status": "pending",
                "started_at": None,
                "finalized_at": None,
                "contexts": {},
            }
            for block in blocks
        },
    }


def collect_study(
    client: FlyAIClient,
    config: dict[str, Any],
    *,
    study_label: str,
    target_dates_path: Path | None = None,
) -> dict[str, Any]:
    study_label = validate_study_label(study_label)
    target_dates = load_target_dates(target_dates_path)
    validate_future_dates(target_dates)
    attractions = _load_attractions()
    configured_attractions = config.get("attractions") or []
    configured_ids = {
        str(item.get("attraction_id"))
        for item in configured_attractions
        if isinstance(item, dict) and item.get("attraction_id")
    }
    collected_ids = set(attractions["attraction_id"].astype(str))
    if (
        len(attractions) != len(configured_attractions)
        or collected_ids != configured_ids
    ):
        raise RuntimeError(
            "processed/attractions.csv 与 project.json 景点集合不一致；"
            "请重新运行 collect-attractions。"
        )
    blocks = load_query_blocks(config)
    expected_contexts = len(attractions) * len(target_dates)
    target_priced = int(config.get("target_priced_observations", 1500))
    plan_hash = _plan_hash(
        study_label=study_label,
        attractions=attractions,
        target_dates=target_dates,
        blocks=blocks,
        config=config,
    )

    manifest_path = (
        DATA_DIR / "interim" / "study_runs" / f"{study_label}.json"
    )
    output = DATA_DIR / "interim" / "search_exposures_raw.csv"
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        if manifest.get("study_label") != study_label:
            raise RuntimeError("研究清单标签不一致")
        if manifest.get("plan_hash") != plan_hash:
            raise RuntimeError(
                "研究清单与当前景点、日期或采集块配置不一致；"
                "为避免混采，不能继续。"
            )
        if manifest.get("status") in {"target_met", "exhausted_below_target"}:
            return {
                "study_label": study_label,
                "status": "already_finalized",
                "study_status": manifest["status"],
                "canonical_priced_observations": int(
                    manifest.get("canonical_priced_observations", 0)
                ),
                "completed_blocks": sum(
                    block.get("status") == "finalized"
                    for block in manifest.get("blocks", {}).values()
                ),
            }
    else:
        manifest = _new_manifest(
            study_label=study_label,
            plan_hash=plan_hash,
            blocks=blocks,
            expected_contexts=expected_contexts,
            target_priced=target_priced,
        )
        _atomic_json(manifest_path, manifest)

    request_delay = max(float(config.get("request_interval_seconds", 5.0)), 0)
    request_batch_size = max(int(config.get("request_batch_size", 10)), 0)
    request_batch_pause = max(
        float(config.get("request_batch_pause_seconds", 20.0)), 0
    )
    risk_control_cooldown = max(
        float(config.get("risk_control_cooldown_seconds", 600.0)), 0
    )
    maximum_results = int(config.get("flyai_max_results_per_query", 10))
    requests_this_run = 0
    resumed_contexts = sum(
        len(block.get("contexts", {}))
        for block in manifest.get("blocks", {}).values()
    )

    with RunTracker("collect-study") as tracker:
        tracker.track_retries(client)
        for block_config in blocks:
            block_id = block_config["query_block"]
            block = manifest["blocks"][block_id]
            if block.get("status") == "finalized":
                continue
            block["status"] = "running"
            block["started_at"] = block.get("started_at") or iso_timestamp()
            manifest["active_block"] = block_id
            manifest["updated_at"] = iso_timestamp()
            _atomic_json(manifest_path, manifest)

            for attraction in attractions.to_dict("records"):
                for target in target_dates.to_dict("records"):
                    checkin = parse_date(target["checkin_date"])
                    checkout = checkin + timedelta(days=1)
                    context_id = _context_id(
                        block_id,
                        str(attraction["attraction_id"]),
                        checkin.isoformat(),
                    )
                    if context_id in block["contexts"]:
                        continue
                    while True:
                        try:
                            requests_this_run += 1
                            payload = client.search_hotels(
                                destination_name=str(
                                    config.get("flyai_destination_name", "上海")
                                ),
                                poi_name=str(attraction["attraction_name"]),
                                hotel_types=str(
                                    config.get("flyai_hotel_types", "酒店")
                                ),
                                sort=str(block_config["query_sort"]),
                                hotel_stars=str(block_config["hotel_stars"]),
                                checkin_date=checkin.isoformat(),
                                checkout_date=checkout.isoformat(),
                            )
                            break
                        except FlyAIRiskControlError as exc:
                            manifest["risk_control_events"] = (
                                int(manifest.get("risk_control_events", 0)) + 1
                            )
                            manifest["last_error_type"] = "risk_control"
                            manifest["risk_control_detected_at"] = iso_timestamp()
                            manifest["updated_at"] = iso_timestamp()
                            _atomic_json(manifest_path, manifest)
                            LOGGER.warning(
                                "%s 当前进度已保存；等待 %.0f 秒后重试同一场景",
                                exc,
                                risk_control_cooldown,
                            )
                            time.sleep(risk_control_cooldown)

                    collected_at = iso_timestamp()
                    parsed_rows, missing_shid_count = parse_hotel_search_response(
                        payload
                    )
                    enriched = [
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
                            "study_label": study_label,
                            "query_block": block_id,
                            "query_block_order": block_config[
                                "query_block_order"
                            ],
                            "query_sort": block_config["query_sort"],
                            "hotel_stars_filter": block_config["hotel_stars"],
                            "collection_run_id": tracker.run_id,
                        }
                        for row in parsed_rows[:maximum_results]
                    ]
                    raw_path = save_raw_json(
                        "flyai",
                        "search_hotel",
                        payload,
                        run_id=tracker.run_id,
                        metadata={
                            "study_label": study_label,
                            "query_block": block_id,
                            "query_sort": block_config["query_sort"],
                            "hotel_stars_filter": block_config["hotel_stars"],
                            "attraction_id": attraction["attraction_id"],
                            "attraction_name": attraction["attraction_name"],
                            "checkin_date": checkin.isoformat(),
                            "checkout_date": checkout.isoformat(),
                        },
                    )
                    try:
                        raw_file = str(raw_path.relative_to(DATA_DIR))
                    except ValueError:
                        raw_file = str(raw_path)
                    block["contexts"][context_id] = {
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
                        "完成 %s：%s / %s（%d条，块进度 %d/%d）",
                        block_id,
                        attraction["attraction_name"],
                        checkin.isoformat(),
                        len(enriched),
                        len(block["contexts"]),
                        expected_contexts,
                    )
                    has_more = len(block["contexts"]) < expected_contexts
                    if (
                        has_more
                        and request_batch_size
                        and requests_this_run % request_batch_size == 0
                        and request_batch_pause
                    ):
                        LOGGER.info(
                            "累计完成 %d 次请求，主动冷却 %.0f 秒",
                            requests_this_run,
                            request_batch_pause,
                        )
                        time.sleep(request_batch_pause)
                    elif request_delay and has_more:
                        time.sleep(request_delay)

            if len(block["contexts"]) != expected_contexts:
                raise RuntimeError(
                    f"采集块 {block_id} 仅完成 "
                    f"{len(block['contexts'])}/{expected_contexts} 个场景"
                )
            block["status"] = "finalized"
            block["finalized_at"] = iso_timestamp()
            block["raw_exposures"] = sum(
                int(context.get("row_count", 0))
                for context in block["contexts"].values()
            )
            manifest["updated_at"] = iso_timestamp()
            _atomic_json(manifest_path, manifest)
            _write_formal_exposures(output, manifest)

            from .cleaning import clean_search_data

            clean_result = clean_search_data(study_label=study_label)
            block["canonical_observations_after"] = int(
                clean_result["canonical_observations"]
            )
            block["canonical_priced_after"] = int(
                clean_result["canonical_priced_observations"]
            )
            block["hotel_entities_after"] = int(clean_result["hotel_entities"])
            block["cross_sort_duplicates_after"] = int(
                clean_result["cross_sort_duplicates_removed"]
            )
            manifest["canonical_observations"] = int(
                clean_result["canonical_observations"]
            )
            manifest["canonical_priced_observations"] = int(
                clean_result["canonical_priced_observations"]
            )
            manifest["hotel_entities"] = int(clean_result["hotel_entities"])
            if int(clean_result["canonical_priced_observations"]) >= target_priced:
                manifest["status"] = "target_met"
                manifest["finalized_at"] = iso_timestamp()
                manifest.pop("active_block", None)
                manifest["updated_at"] = iso_timestamp()
                _atomic_json(manifest_path, manifest)
                break
            manifest["updated_at"] = iso_timestamp()
            _atomic_json(manifest_path, manifest)
            has_later_block = any(
                later["query_block_order"]
                > block_config["query_block_order"]
                for later in blocks
            )
            if request_delay and has_later_block:
                time.sleep(request_delay)

        if manifest.get("status") != "target_met":
            manifest["status"] = "exhausted_below_target"
            manifest["finalized_at"] = iso_timestamp()
            manifest.pop("active_block", None)
            manifest["updated_at"] = iso_timestamp()
            _atomic_json(manifest_path, manifest)

    completed_blocks = sum(
        block.get("status") == "finalized"
        for block in manifest.get("blocks", {}).values()
    )
    return {
        "study_label": study_label,
        "status": manifest["status"],
        "target_priced_observations": target_priced,
        "canonical_observations": int(
            manifest.get("canonical_observations", 0)
        ),
        "canonical_priced_observations": int(
            manifest.get("canonical_priced_observations", 0)
        ),
        "hotel_entities": int(manifest.get("hotel_entities", 0)),
        "completed_blocks": completed_blocks,
        "maximum_blocks": len(blocks),
        "contexts_per_block": expected_contexts,
        "resumed_contexts": resumed_contexts,
        "requests_this_run": requests_this_run,
        "risk_control_events": int(manifest.get("risk_control_events", 0)),
    }
