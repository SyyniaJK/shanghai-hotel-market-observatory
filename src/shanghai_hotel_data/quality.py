from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .price_pipeline import load_target_dates
from .settings import DATA_DIR
from .utils import iso_timestamp


OBSERVATION_KEY = [
    "snapshot_label",
    "attraction_id",
    "checkin_date",
    "flyai_shid",
]
CRITICAL_FIELDS = [
    "flyai_shid",
    "hotel_name",
    "address",
    "longitude",
    "latitude",
    "search_rank",
]
FORBIDDEN_SEMANTIC_COLUMNS = {
    "room_id",
    "room_type",
    "rate_plan_key",
    "quota",
    "inventory",
    "sold_out",
    "available",
    "final_price",
}


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _manifest_metrics() -> tuple[dict[str, int], list[pd.Timestamp]]:
    context_counts: dict[str, int] = {}
    started_times: list[pd.Timestamp] = []
    directory = DATA_DIR / "interim" / "flyai_runs"
    if not directory.exists():
        return context_counts, started_times
    for path in sorted(directory.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(value, dict) or value.get("status") != "finalized":
            continue
        label = str(value.get("snapshot_label") or "")
        if not label:
            continue
        context_counts[label] = len(value.get("contexts") or {})
        started = pd.to_datetime(value.get("started_at"), errors="coerce", utc=True)
        if not pd.isna(started):
            started_times.append(started)
    return context_counts, sorted(started_times)


def _snapshot_interval_hours(
    observations: pd.DataFrame, manifest_times: list[pd.Timestamp]
) -> float | None:
    if len(manifest_times) == 2:
        return round(
            (manifest_times[1] - manifest_times[0]).total_seconds() / 3600, 2
        )
    if observations.empty or "snapshot_label" not in observations:
        return None
    times = (
        observations.assign(
            _collected=pd.to_datetime(
                observations["collected_at"], errors="coerce", utc=True
            )
        )
        .groupby("snapshot_label")["_collected"]
        .min()
        .dropna()
        .sort_values()
        .tolist()
    )
    if len(times) != 2:
        return None
    return round((times[1] - times[0]).total_seconds() / 3600, 2)


def _critical_completeness(observations: pd.DataFrame) -> float:
    if observations.empty:
        return 0.0
    present = [column for column in CRITICAL_FIELDS if column in observations]
    if len(present) != len(CRITICAL_FIELDS):
        return 0.0
    valid = observations[present].notna()
    for column in ("flyai_shid", "hotel_name", "address"):
        valid[column] &= observations[column].astype(str).str.strip().ne("")
    return round(float(valid.to_numpy().mean() * 100), 2)


def _future_at_collection(observations: pd.DataFrame) -> bool:
    if observations.empty:
        return False
    checkin = pd.to_datetime(observations["checkin_date"], errors="coerce")
    collected = pd.to_datetime(
        observations["collected_at"], errors="coerce", utc=True
    ).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return bool((checkin.dt.normalize() > collected.dt.normalize()).all())


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    criteria = report["acceptance_criteria"]
    lines = [
        "# 数据质量报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 状态：`{report['status']}`",
        f"- 搜索观测：{report['counts']['search_observations']}",
        f"- 有展示价格观测：{report['counts']['priced_observations']}",
        f"- 关键字段完整率：{report['metrics']['critical_field_completeness_percent']}%",
        f"- 两快照间隔：{report['metrics']['snapshot_interval_hours']} 小时",
        "",
        "## 验收条件",
        "",
    ]
    lines.extend(
        f"- {'通过' if passed else '未通过'}：{name}"
        for name, passed in criteria.items()
    )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "结果未出现只表示未进入该景区、入住日期、快照的 Top 10。",
            "价格字段均为飞猪AI酒店搜索展示价，不代表结算价或最终支付价。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_quality_report() -> dict[str, Any]:
    processed = DATA_DIR / "processed"
    attractions = _read_csv(processed / "attractions.csv")
    hotels = _read_csv(processed / "hotels.csv")
    observations = _read_csv(processed / "search_observations.csv")
    changes = _read_csv(processed / "search_changes.csv")
    target_dates = load_target_dates()
    context_counts, manifest_times = _manifest_metrics()

    snapshot_count = (
        int(observations["snapshot_label"].nunique())
        if not observations.empty and "snapshot_label" in observations
        else 0
    )
    priced_count = (
        int(pd.to_numeric(observations.get("display_price"), errors="coerce").gt(0).sum())
        if not observations.empty
        else 0
    )
    duplicate_count = (
        int(observations.duplicated(OBSERVATION_KEY).sum())
        if not observations.empty
        and set(OBSERVATION_KEY).issubset(observations.columns)
        else 0
    )
    interval = _snapshot_interval_hours(observations, manifest_times)
    forbidden_present = sorted(
        FORBIDDEN_SEMANTIC_COLUMNS.intersection(
            set(observations.columns)
            | set(hotels.columns)
            | set(changes.columns)
            | set(
                _read_csv(processed / "attraction_date_summary.csv").columns
            )
        )
    )
    expected_contexts = len(attractions) * len(target_dates)
    context_counts_ok = (
        snapshot_count == 2
        and len(context_counts) == 2
        and all(count == expected_contexts for count in context_counts.values())
    )
    completeness = _critical_completeness(observations)

    criteria = {
        "five_attractions": (
            "attraction_id" in attractions
            and attractions["attraction_id"].nunique() == 5
            and len(attractions) == 5
        ),
        "twenty_four_checkin_dates": len(target_dates) == 24,
        "two_snapshots": snapshot_count == 2,
        "all_120_query_contexts_per_snapshot": context_counts_ok,
        "snapshot_interval_between_22_and_26_hours": (
            interval is not None and 22 <= interval <= 26
        ),
        "at_least_1000_search_observations": len(observations) >= 1000,
        "at_least_1000_priced_observations": priced_count >= 1000,
        "critical_field_completeness_at_least_95_percent": completeness >= 95,
        "formal_observation_duplicates_zero": duplicate_count == 0,
        "all_checkin_dates_future_at_collection": _future_at_collection(observations),
        "no_room_inventory_or_checkout_semantic_columns": not forbidden_present,
    }
    status = "passed" if all(criteria.values()) else "needs_attention"
    report: dict[str, Any] = {
        "generated_at": iso_timestamp(),
        "status": status,
        "counts": {
            "attractions": len(attractions),
            "hotel_entities": len(hotels),
            "target_dates": len(target_dates),
            "snapshots": snapshot_count,
            "search_observations": len(observations),
            "priced_observations": priced_count,
            "search_changes": len(changes),
            "formal_duplicates": duplicate_count,
            "completed_query_contexts_by_snapshot": context_counts,
        },
        "metrics": {
            "snapshot_interval_hours": interval,
            "critical_field_completeness_percent": completeness,
            "price_visibility_percent": round(
                priced_count / len(observations) * 100, 2
            )
            if len(observations)
            else 0.0,
            "forbidden_semantic_columns": forbidden_present,
        },
        "acceptance_criteria": criteria,
        "interpretation": {
            "price_basis": "flyai_search_display_price",
            "top10_absence": "仅表示未进入本次Top 10，不能解释为售罄",
            "payment_price": "展示价不代表结算价或最终支付价",
        },
    }
    logs = DATA_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "data_quality_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    _write_markdown(report, logs / "data_quality_report.md")
    return report
