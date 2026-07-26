from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .price_pipeline import load_target_dates
from .settings import DATA_DIR, load_project_config
from .utils import iso_timestamp


OBSERVATION_KEY = [
    "study_label",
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
    "checkout_price",
}


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _read_study_manifests() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    directory = DATA_DIR / "interim" / "study_runs"
    if not directory.exists():
        return records
    for path in sorted(directory.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and value.get("study_label"):
            records.append(value)
    return records


def _critical_completeness(observations: pd.DataFrame) -> float:
    if observations.empty or not set(CRITICAL_FIELDS).issubset(observations):
        return 0.0
    valid = observations[CRITICAL_FIELDS].notna()
    for column in ("flyai_shid", "hotel_name", "address"):
        valid[column] &= observations[column].astype(str).str.strip().ne("")
    return round(float(valid.to_numpy().mean() * 100), 2)


def _future_at_collection(observations: pd.DataFrame) -> bool:
    if (
        observations.empty
        or "checkin_date" not in observations
        or "collected_at" not in observations
    ):
        return False
    checkin = pd.to_datetime(observations["checkin_date"], errors="coerce")
    collected = pd.to_datetime(
        observations["collected_at"], errors="coerce", utc=True
    ).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    comparable = checkin.notna() & collected.notna()
    return bool(
        comparable.all()
        and (
            checkin.loc[comparable].dt.normalize()
            > collected.loc[comparable].dt.normalize()
        ).all()
    )


def _manifest_block_metrics(
    manifests: list[dict[str, Any]],
) -> tuple[int, int, bool, dict[str, dict[str, int | str]]]:
    started = 0
    finalized = 0
    complete = True
    details: dict[str, dict[str, int | str]] = {}
    for manifest in manifests:
        study_label = str(manifest.get("study_label"))
        expected = int(manifest.get("expected_contexts_per_block", 0))
        for block_id, block in (manifest.get("blocks") or {}).items():
            status = str(block.get("status", "pending"))
            contexts = len(block.get("contexts") or {})
            if status == "pending" and contexts == 0:
                continue
            started += 1
            if status == "finalized":
                finalized += 1
            block_complete = status == "finalized" and contexts == expected == 252
            complete &= block_complete
            details[f"{study_label}/{block_id}"] = {
                "status": status,
                "completed_contexts": contexts,
                "expected_contexts": expected,
            }
    return started, finalized, complete and started > 0, details


def _present(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().ne("")


def _amap_enrichment_quality(
    hotels: pd.DataFrame,
    observations: pd.DataFrame,
) -> dict[str, Any]:
    required = {
        "amap_match_confidence",
        "amap_hotel_longitude",
        "amap_hotel_latitude",
    }
    if hotels.empty or not required.issubset(hotels.columns):
        return {
            "status": "not_started",
            "counts": {},
            "metrics": {},
            "acceptance_criteria": {},
        }
    confidence = hotels["amap_match_confidence"].fillna("").astype(str)
    started = confidence.str.strip().ne("").any()
    if not started:
        return {
            "status": "not_started",
            "counts": {
                "source_hotels": len(hotels),
                "matched_hotels": 0,
            },
            "metrics": {},
            "acceptance_criteria": {},
        }
    longitude = pd.to_numeric(
        hotels["amap_hotel_longitude"], errors="coerce"
    )
    latitude = pd.to_numeric(
        hotels["amap_hotel_latitude"], errors="coerce"
    )
    matched = longitude.notna() & latitude.notna()
    coordinates_valid = (
        longitude.loc[matched].between(-180, 180)
        & latitude.loc[matched].between(-90, 90)
    )
    confidence_counts = {
        name: int(confidence.eq(name).sum())
        for name in ("high", "medium", "low", "unmatched")
    }
    poi_ids = (
        hotels["amap_hotel_poi_id"]
        if "amap_hotel_poi_id" in hotels
        else pd.Series(dtype="object")
    )
    nonempty_poi_ids = poi_ids.loc[_present(poi_ids)] if len(poi_ids) else poi_ids
    reused_poi_ids = int(nonempty_poi_ids.duplicated(keep=False).sum())
    rating_present = (
        pd.to_numeric(hotels.get("amap_rating"), errors="coerce").notna()
        if "amap_rating" in hotels
        else pd.Series(False, index=hotels.index)
    )
    business_present = (
        _present(hotels["business_area"])
        if "business_area" in hotels
        else pd.Series(False, index=hotels.index)
    )
    reviewed = (
        hotels["amap_match_reviewed"]
        .astype("string")
        .fillna("")
        .str.lower()
        .isin({"true", "1", "yes"})
        if "amap_match_reviewed" in hotels
        else pd.Series(False, index=hotels.index)
    )
    truncated = (
        hotels["nearby_counts_truncated"]
        .astype("string")
        .fillna("")
        .str.lower()
        .isin({"true", "1", "yes"})
        if "nearby_counts_truncated" in hotels
        else pd.Series(False, index=hotels.index)
    )
    category_truncation: dict[str, pd.Series] = {}
    for column in (
        "nearby_hotel_count_1km_truncated",
        "restaurant_count_500m_truncated",
        "convenience_store_count_500m_truncated",
    ):
        category_truncation[column] = (
            hotels[column]
            .astype("string")
            .fillna("")
            .str.lower()
            .isin({"true", "1", "yes"})
            if column in hotels
            else pd.Series(False, index=hotels.index)
        )
    count_columns = [
        "metro_station_count_1km",
        "nearby_hotel_count_1km",
        "restaurant_count_500m",
        "convenience_store_count_500m",
    ]
    negative_counts = 0
    for column in count_columns:
        if column in hotels:
            negative_counts += int(
                pd.to_numeric(hotels[column], errors="coerce").lt(0).sum()
            )
    negative_distances = 0
    if "nearest_metro_distance_m" in hotels:
        negative_distances += int(
            pd.to_numeric(
                hotels["nearest_metro_distance_m"], errors="coerce"
            )
            .lt(0)
            .sum()
        )
    if "attraction_distance_km" in observations:
        negative_distances += int(
            pd.to_numeric(
                observations["attraction_distance_km"], errors="coerce"
            )
            .lt(0)
            .sum()
        )
    match_coverage = round(float(matched.mean() * 100), 2)
    high_confidence_rate = round(
        confidence_counts["high"] / len(hotels) * 100, 2
    )
    rating_coverage = round(float(rating_present.mean() * 100), 2)
    business_coverage = round(float(business_present.mean() * 100), 2)
    criteria = {
        "amap_hotel_match_coverage_at_least_90_percent": (
            match_coverage >= 90
        ),
        "high_confidence_match_rate_at_least_80_percent": (
            high_confidence_rate >= 80
        ),
        "amap_poi_id_not_reused": reused_poi_ids == 0,
        "matched_coordinates_valid": bool(coordinates_valid.all()),
        "spatial_distances_non_negative": negative_distances == 0,
        "nearby_counts_non_negative": negative_counts == 0,
    }
    return {
        "status": "passed" if all(criteria.values()) else "needs_attention",
        "counts": {
            "source_hotels": len(hotels),
            "matched_hotels": int(matched.sum()),
            "high_confidence": confidence_counts["high"],
            "medium_confidence": confidence_counts["medium"],
            "low_confidence": confidence_counts["low"],
            "unmatched": confidence_counts["unmatched"],
            "manually_reviewed": int(reviewed.sum()),
            "reused_poi_id_rows": reused_poi_ids,
            "truncated_nearby_searches": int(truncated.sum()),
            "truncated_nearby_hotel_searches": int(
                category_truncation[
                    "nearby_hotel_count_1km_truncated"
                ].sum()
            ),
            "truncated_restaurant_searches": int(
                category_truncation[
                    "restaurant_count_500m_truncated"
                ].sum()
            ),
            "truncated_convenience_store_searches": int(
                category_truncation[
                    "convenience_store_count_500m_truncated"
                ].sum()
            ),
        },
        "metrics": {
            "match_coverage_percent": match_coverage,
            "high_confidence_rate_percent": high_confidence_rate,
            "amap_rating_non_null_percent": rating_coverage,
            "amap_rating_main_model_eligible": rating_coverage >= 70,
            "business_area_non_null_percent": business_coverage,
            "coordinate_valid_percent_of_matched": (
                round(float(coordinates_valid.mean() * 100), 2)
                if len(coordinates_valid)
                else 0.0
            ),
            "nearby_search_truncation_percent": round(
                float(truncated.mean() * 100), 2
            ),
            "negative_spatial_distances": negative_distances,
            "negative_nearby_counts": negative_counts,
        },
        "acceptance_criteria": criteria,
    }


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    criteria = report["acceptance_criteria"]
    counts = report["counts"]
    metrics = report["metrics"]
    lines = [
        "# 数据质量报告",
        "",
        f"- 生成时间：{report['generated_at']}",
        f"- 状态：`{report['status']}`",
        f"- 原始搜索曝光：{counts['search_exposures']}",
        f"- 跨排序去重观测：{counts['search_observations']}",
        f"- 有展示价格观测：{counts['priced_observations']}",
        f"- 独立酒店：{counts['hotel_entities']}",
        f"- 跨排序重复率：{metrics['cross_sort_duplicate_rate_percent']}%",
        f"- 关键字段完整率：{metrics['critical_field_completeness_percent']}%",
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
            "## 已启动采集块",
            "",
        ]
    )
    for name, block in report["query_block_progress"].items():
        lines.append(
            f"- `{name}`：{block['status']}，"
            f"{block['completed_contexts']}/{block['expected_contexts']} 个场景"
        )
    amap = report.get("amap_enrichment") or {}
    if amap.get("status") != "not_started":
        amap_counts = amap.get("counts") or {}
        amap_metrics = amap.get("metrics") or {}
        lines.extend(
            [
                "",
                "## 高德数据增强",
                "",
                f"- 状态：`{amap.get('status')}`",
                (
                    "- 酒店匹配覆盖："
                    f"{amap_metrics.get('match_coverage_percent', 0)}% "
                    f"({amap_counts.get('matched_hotels', 0)}/"
                    f"{amap_counts.get('source_hotels', 0)})"
                ),
                (
                    "- 匹配置信度："
                    f"high={amap_counts.get('high_confidence', 0)}，"
                    f"medium={amap_counts.get('medium_confidence', 0)}，"
                    f"low={amap_counts.get('low_confidence', 0)}，"
                    f"unmatched={amap_counts.get('unmatched', 0)}"
                ),
                (
                    "- 高德评分非空率："
                    f"{amap_metrics.get('amap_rating_non_null_percent', 0)}%"
                ),
                (
                    "- 商圈非空率："
                    f"{amap_metrics.get('business_area_non_null_percent', 0)}%"
                ),
                (
                    "- 周边搜索截断记录："
                    f"{amap_counts.get('truncated_nearby_searches', 0)}"
                ),
                (
                    "- 分类截断：住宿="
                    f"{amap_counts.get('truncated_nearby_hotel_searches', 0)}，"
                    "餐饮="
                    f"{amap_counts.get('truncated_restaurant_searches', 0)}，"
                    "便利店="
                    f"{amap_counts.get('truncated_convenience_store_searches', 0)}"
                ),
            ]
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "结果未出现只表示未进入该景区、入住日期和查询策略的本次 Top 10，不能解释为售罄。",
            "价格字段均为飞猪AI酒店搜索展示价，不代表结算价或最终支付价。",
            "跨排序重复曝光只贡献一条正式观测，不用于扩大样本量。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def build_quality_report(*, study_label: str | None = None) -> dict[str, Any]:
    config = load_project_config()
    study_label = study_label or str(
        config.get("default_study_label", "cross_section_2026_summer")
    )
    processed = DATA_DIR / "processed"
    attractions = _read_csv(processed / "attractions.csv")
    hotels = _read_csv(processed / "hotels.csv")
    exposures = _read_csv(processed / "search_exposures.csv")
    observations = _read_csv(processed / "search_observations.csv")
    summaries = _read_csv(processed / "attraction_date_summary.csv")
    query_blocks = _read_csv(processed / "query_blocks.csv")
    if not exposures.empty and "study_label" in exposures:
        exposures = exposures.loc[
            exposures["study_label"].astype(str).eq(study_label)
        ].copy()
    if not observations.empty and "study_label" in observations:
        observations = observations.loc[
            observations["study_label"].astype(str).eq(study_label)
        ].copy()
    if not summaries.empty and "study_label" in summaries:
        summaries = summaries.loc[
            summaries["study_label"].astype(str).eq(study_label)
        ].copy()
    if not query_blocks.empty and "study_label" in query_blocks:
        query_blocks = query_blocks.loc[
            query_blocks["study_label"].astype(str).eq(study_label)
        ].copy()
    target_dates = load_target_dates()
    manifests = [
        manifest
        for manifest in _read_study_manifests()
        if str(manifest.get("study_label")) == study_label
    ]

    priced_count = (
        int(
            pd.to_numeric(observations.get("display_price"), errors="coerce")
            .gt(0)
            .sum()
        )
        if not observations.empty
        else 0
    )
    duplicate_count = (
        int(observations.duplicated(OBSERVATION_KEY).sum())
        if not observations.empty
        and set(OBSERVATION_KEY).issubset(observations.columns)
        else 0
    )
    exposure_duplicate_count = (
        int(
            exposures.duplicated(
                [
                    "study_label",
                    "query_block",
                    "attraction_id",
                    "checkin_date",
                    "flyai_shid",
                ]
            ).sum()
        )
        if not exposures.empty
        else 0
    )
    forbidden_present = sorted(
        FORBIDDEN_SEMANTIC_COLUMNS.intersection(
            set(attractions.columns)
            | set(hotels.columns)
            | set(exposures.columns)
            | set(observations.columns)
            | set(summaries.columns)
            | set(query_blocks.columns)
        )
    )
    started_blocks, finalized_blocks, blocks_complete, block_details = (
        _manifest_block_metrics(manifests)
    )
    completeness = _critical_completeness(observations)
    cross_sort_duplicates = max(len(exposures) - len(observations), 0)
    duplicate_rate = (
        round(cross_sort_duplicates / len(exposures) * 100, 2)
        if len(exposures)
        else 0.0
    )
    amap_quality = _amap_enrichment_quality(hotels, observations)
    target_priced = int(config.get("target_priced_observations", 1500))
    expected_attraction_ids = {
        str(item["attraction_id"]) for item in config.get("attractions", [])
    }
    actual_attraction_ids = (
        set(attractions["attraction_id"].astype(str))
        if "attraction_id" in attractions
        else set()
    )
    observation_dates = (
        set(pd.to_datetime(observations["checkin_date"], errors="coerce").dt.date)
        if "checkin_date" in observations
        else set()
    )
    target_date_set = set(target_dates["checkin_date"])

    criteria = {
        "six_configured_attractions": (
            len(attractions) == 6
            and attractions["attraction_id"].nunique() == 6
            and actual_attraction_ids == expected_attraction_ids
        ),
        "forty_two_unique_checkin_dates": (
            len(target_dates) == 42
            and target_dates["checkin_date"].nunique() == 42
            and observation_dates == target_date_set
        ),
        "all_started_query_blocks_complete_with_252_contexts": blocks_complete,
        "at_least_1500_deduplicated_priced_observations": (
            priced_count >= target_priced
        ),
        "formal_observation_duplicates_zero": duplicate_count == 0,
        "formal_exposure_duplicates_zero": exposure_duplicate_count == 0,
        "critical_field_completeness_at_least_95_percent": completeness >= 95,
        "all_checkin_dates_future_at_collection": _future_at_collection(
            observations
        ),
        "no_room_inventory_sold_out_or_checkout_semantics": not forbidden_present,
    }
    status = "passed" if all(criteria.values()) else "needs_attention"
    report: dict[str, Any] = {
        "generated_at": iso_timestamp(),
        "study_label": study_label,
        "status": status,
        "counts": {
            "attractions": len(attractions),
            "target_dates": len(target_dates),
            "started_query_blocks": started_blocks,
            "finalized_query_blocks": finalized_blocks,
            "search_exposures": len(exposures),
            "search_observations": len(observations),
            "priced_observations": priced_count,
            "hotel_entities": (
                observations["flyai_shid"].nunique()
                if "flyai_shid" in observations
                else 0
            ),
            "formal_observation_duplicates": duplicate_count,
            "formal_exposure_duplicates": exposure_duplicate_count,
        },
        "metrics": {
            "target_priced_observations": target_priced,
            "cross_sort_duplicates": cross_sort_duplicates,
            "cross_sort_duplicate_rate_percent": duplicate_rate,
            "critical_field_completeness_percent": completeness,
            "price_visibility_percent": (
                round(priced_count / len(observations) * 100, 2)
                if len(observations)
                else 0.0
            ),
            "forbidden_semantic_columns": forbidden_present,
        },
        "query_block_progress": block_details,
        "amap_enrichment": amap_quality,
        "acceptance_criteria": criteria,
        "interpretation": {
            "study_design": "single_wave_multi_strategy_cross_section",
            "price_basis": "flyai_search_display_price",
            "top10_absence": "仅表示未进入本次Top 10，不能解释为售罄",
            "payment_price": "展示价不代表结算价或最终支付价",
            "amap_spatial_distance": "高德增强距离均为GCJ-02坐标上的直线距离，不是步行路径距离",
            "causal_boundary": "交通、区位与价格只支持相关性解释，不支持因果结论",
        },
    }
    logs = DATA_DIR / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "data_quality_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    _write_markdown(report, logs / "data_quality_report.md")
    return report
