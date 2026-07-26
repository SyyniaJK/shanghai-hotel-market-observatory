from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .research import (
    ANALYSIS_DIR,
    HOTEL_ATTRACTION_MODEL_FILE,
    HOTEL_DATE_PANEL_FILE,
    MODEL_COEFFICIENTS_FILE,
    _atomic_write_json,
    _json_safe,
    _to_bool,
    load_analysis_config,
)
from .result_validation import (
    SENSITIVITY_CHECKS_FILE,
    SENSITIVITY_COEFFICIENTS_FILE,
    VALIDATED_FINDINGS_JSON_FILE,
)
from .settings import DATA_DIR


WEB_DIR = DATA_DIR / "web"
WEB_SCHEMA_VERSION = "1.0.0"
WEB_FILES = (
    "overview.json",
    "price_by_attraction_date.json",
    "price_by_date_group.json",
    "hotel_profiles.json",
    "hotel_map.json",
    "visibility.json",
    "model_price_coefficients.json",
    "model_visibility_coefficients.json",
    "quality_summary.json",
    "metadata.json",
)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    clean = frame.astype(object).where(pd.notna(frame), None)
    return _json_safe(clean.to_dict("records"))


def _envelope(
    *,
    dataset_id: str,
    description: str,
    grain: str,
    data: list[dict[str, Any]],
    units: dict[str, str],
    config: dict[str, Any],
    caveats: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": WEB_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "description": description,
        "grain": grain,
        "analysis_version": config["analysis_version"],
        "data_as_of": config["analysis_as_of"],
        "row_count": len(data),
        "units": units,
        "caveats": caveats or [],
        "data": data,
    }


def _load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(
        ANALYSIS_DIR / HOTEL_DATE_PANEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    model = pd.read_csv(
        ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    hotels = pd.read_csv(
        ANALYSIS_DIR / "hotel_analysis_profile.csv",
        dtype={"flyai_shid": "string"},
    )
    for frame in (panel, model, hotels):
        for column in (
            "sample_primary_spatial",
            "sample_extended_spatial",
            "is_high_confidence_match",
            "is_shanghai_amap_match",
            "poi_result_incomplete",
            "nearby_hotel_count_1km_truncated",
            "restaurant_count_500m_truncated",
            "convenience_store_count_500m_truncated",
            "no_metro_found_within_search_radius",
        ):
            if column in frame:
                frame[column] = _to_bool(frame[column])
    return panel, model, hotels


def _overview(
    panel: pd.DataFrame,
    model: pd.DataFrame,
    hotels: pd.DataFrame,
    validated: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    national = next(
        item
        for item in validated["questions"]
        if item["claim_id"] == "RQ2"
    )["evidence"]["clustered_model_terms"]["national_day"]
    metrics = [
        ("formal_observations", "正式有价观测", len(panel), "条"),
        ("hotels", "独立酒店", panel["flyai_shid"].nunique(), "家"),
        ("attractions", "研究景区", panel["attraction_id"].nunique(), "个"),
        ("checkin_dates", "未来入住日期", panel["checkin_date"].nunique(), "天"),
        (
            "query_blocks",
            "完整查询块",
            panel["reference_query_block"].nunique(),
            "个",
        ),
        (
            "median_display_price",
            "展示价格中位数",
            float(panel["display_price"].median()),
            "CNY",
        ),
        (
            "p95_display_price",
            "展示价格P95",
            float(panel["display_price"].quantile(0.95)),
            "CNY",
        ),
        (
            "primary_spatial_hotels",
            "高置信上海空间酒店",
            int(hotels["sample_primary_spatial"].sum()),
            "家",
        ),
        (
            "hotel_attraction_pairs",
            "酒店—景区组合",
            len(model),
            "个",
        ),
        (
            "national_day_model_effect",
            "国庆相对近期模型估计",
            float(national["effect_pct"]),
            "percent",
        ),
    ]
    data = [
        {
            "metric_id": metric_id,
            "label": label,
            "value": value,
            "unit": unit,
        }
        for metric_id, label, value, unit in metrics
    ]
    return _envelope(
        dataset_id="overview",
        description="网页概览KPI；所有指标来自阶段D验证后的固定分析口径。",
        grain="一行一个KPI",
        data=data,
        units={"display_price": "人民币元", "effect": "百分比"},
        config=config,
        caveats=[
            "展示价不是结算价。",
            "国庆效应来自酒店—景区固定效应模型。",
        ],
    )


def _price_by_attraction_date(
    panel: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    frame = (
        panel.groupby(
            [
                "attraction_id",
                "attraction_name",
                "checkin_date",
                "analysis_group",
                "date_label",
                "is_weekend",
            ],
            as_index=False,
        )
        .agg(
            observations=("display_price", "size"),
            hotels=("flyai_shid", "nunique"),
            minimum_price=("display_price", "min"),
            p25_price=("display_price", lambda value: value.quantile(0.25)),
            median_price=("display_price", "median"),
            mean_price=("display_price", "mean"),
            p75_price=("display_price", lambda value: value.quantile(0.75)),
            maximum_price=("display_price", "max"),
        )
        .sort_values(["attraction_name", "checkin_date"])
    )
    frame["checkin_date"] = pd.to_datetime(
        frame["checkin_date"]
    ).dt.strftime("%Y-%m-%d")
    frame["is_weekend"] = _to_bool(frame["is_weekend"])
    return _envelope(
        dataset_id="price_by_attraction_date",
        description="6个景区在42个未来入住日期上的展示价格分布。",
        grain="景区—入住日期",
        data=_records(frame),
        units={
            "price": "人民币元",
            "checkin_date": "ISO 8601日期",
        },
        config=config,
        caveats=["每个点是同一景区和入住日期内酒店样本的横截面汇总。"],
    )


def _price_by_date_group(
    config: dict[str, Any],
) -> dict[str, Any]:
    summary = pd.read_csv(ANALYSIS_DIR / "date_group_summary.csv")
    coefficients = pd.read_csv(ANALYSIS_DIR / MODEL_COEFFICIENTS_FILE)
    model_a = coefficients.loc[
        coefficients["model_id"].eq("model_a_full")
        & _to_bool(coefficients["is_focus_term"])
    ].copy()
    term_to_group = {
        "holiday_bridge": "holiday_bridge",
        "mid_autumn_holiday": "mid_autumn_holiday",
        "national_day_holiday": "national_day_holiday",
        "ordinary_control": "ordinary_control",
        "pre_holiday": "pre_holiday",
    }
    model_rows: dict[str, dict[str, float]] = {
        "near_term": {
            "model_effect_pct": 0.0,
            "model_ci_low_pct": 0.0,
            "model_ci_high_pct": 0.0,
            "model_p_value": 1.0,
        }
    }
    for token, group in term_to_group.items():
        values = model_a.loc[
            model_a["term"].str.contains(token, regex=False)
        ]
        if values.empty:
            continue
        row = values.iloc[0]
        model_rows[group] = {
            "model_effect_pct": (math.exp(row["estimate"]) - 1) * 100,
            "model_ci_low_pct": (math.exp(row["ci_low"]) - 1) * 100,
            "model_ci_high_pct": (math.exp(row["ci_high"]) - 1) * 100,
            "model_p_value": float(row["p_value"]),
        }
    model_effects = pd.DataFrame(
        [
            {"analysis_group": group, **values}
            for group, values in model_rows.items()
        ]
    )
    frame = summary.merge(
        model_effects,
        on="analysis_group",
        how="left",
        validate="one_to_one",
    )
    frame["sort_order"] = frame["analysis_group"].map(
        {
            group: index
            for index, group in enumerate(config["date_group_order"])
        }
    )
    frame = frame.sort_values("sort_order")
    return _envelope(
        dataset_id="price_by_date_group",
        description="日期组价格水平、酒店内中位溢价和固定效应模型估计。",
        grain="日期分析组",
        data=_records(frame),
        units={
            "price": "人民币元",
            "premium": "百分比",
            "model_effect": "百分比",
        },
        config=config,
        caveats=["模型参照组为近期；标准误按酒店聚类。"],
    )


def _hotel_metrics(model: pd.DataFrame) -> pd.DataFrame:
    return (
        model.groupby("flyai_shid", as_index=False)
        .agg(
            typical_display_price=("median_display_price", "median"),
            minimum_display_price=("minimum_display_price", "min"),
            maximum_display_price=("maximum_display_price", "max"),
            mean_appearance_rate=("appearance_rate", "mean"),
            median_visible_rank=("median_rank", "median"),
            attractions_seen=("attraction_id", "nunique"),
            formal_observations=("observation_count", "sum"),
            reference_query_block=("reference_query_block", "first"),
        )
    )


def _hotel_profiles(
    model: pd.DataFrame,
    hotels: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    metrics = _hotel_metrics(model)
    frame = hotels.merge(
        metrics,
        on="flyai_shid",
        how="left",
        validate="one_to_one",
    )
    columns = [
        "flyai_shid",
        "hotel_name",
        "address",
        "brand_name",
        "star_level",
        "star_level_order",
        "amap_rating",
        "hotel_typecode",
        "hotel_type_group",
        "business_area",
        "district_name_amap",
        "city_name_amap",
        "amap_match_confidence",
        "amap_match_score",
        "sample_primary_spatial",
        "nearest_metro_station_name",
        "nearest_metro_distance_m",
        "metro_station_count_1km",
        "nearby_hotel_count_1km",
        "nearby_hotel_count_1km_truncated",
        "restaurant_count_500m",
        "restaurant_count_500m_truncated",
        "convenience_store_count_500m",
        "convenience_store_count_500m_truncated",
        "poi_result_incomplete",
        "typical_display_price",
        "minimum_display_price",
        "maximum_display_price",
        "mean_appearance_rate",
        "median_visible_rank",
        "attractions_seen",
        "formal_observations",
        "reference_query_block",
        "main_image_url",
        "detail_url",
    ]
    columns = [column for column in columns if column in frame]
    return _envelope(
        dataset_id="hotel_profiles",
        description="酒店详情、质量、交通、POI下界和搜索摘要。",
        grain="一酒店一行",
        data=_records(frame[columns].sort_values("hotel_name")),
        units={
            "price": "人民币元",
            "nearest_metro_distance_m": "米",
            "appearance_rate": "0到1",
        },
        config=config,
        caveats=[
            "POI计数在截断或不完整记录中是返回下界。",
            "高德评分和酒店属性不作因果解释。",
        ],
    )


def _hotel_map(
    model: pd.DataFrame,
    hotels: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    metrics = _hotel_metrics(model)
    nearest = (
        model.dropna(subset=["attraction_distance_km"])
        .sort_values(["flyai_shid", "attraction_distance_km"])
        .drop_duplicates("flyai_shid")
        [
            [
                "flyai_shid",
                "attraction_id",
                "attraction_name",
                "attraction_distance_km",
            ]
        ]
        .rename(
            columns={
                "attraction_id": "nearest_study_attraction_id",
                "attraction_name": "nearest_study_attraction_name",
                "attraction_distance_km": (
                    "nearest_study_attraction_distance_km"
                ),
            }
        )
    )
    frame = (
        hotels.loc[hotels["sample_primary_spatial"]]
        .merge(metrics, on="flyai_shid", how="inner", validate="one_to_one")
        .merge(nearest, on="flyai_shid", how="left", validate="one_to_one")
    )
    columns = [
        "flyai_shid",
        "hotel_name",
        "amap_hotel_longitude",
        "amap_hotel_latitude",
        "amap_match_confidence",
        "typical_display_price",
        "mean_appearance_rate",
        "star_level",
        "amap_rating",
        "business_area",
        "nearest_metro_station_name",
        "nearest_metro_distance_m",
        "metro_station_count_1km",
        "nearest_study_attraction_id",
        "nearest_study_attraction_name",
        "nearest_study_attraction_distance_km",
        "reference_query_block",
    ]
    return _envelope(
        dataset_id="hotel_map",
        description="用于前端地图的高置信上海酒店点位和摘要指标。",
        grain="一酒店点位一行",
        data=_records(frame[columns].sort_values("hotel_name")),
        units={
            "coordinates": "GCJ-02经纬度",
            "price": "人民币元",
            "distance_m": "米",
            "distance_km": "公里",
        },
        config=config,
        caveats=["只包含高置信且位于上海的高德匹配。"],
    )


def _visibility(
    model: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    columns = [
        "flyai_shid",
        "hotel_name",
        "attraction_id",
        "attraction_name",
        "reference_query_block",
        "reference_query_sort",
        "planned_checkin_dates",
        "appeared_checkin_dates",
        "appearance_rate",
        "observation_count",
        "median_rank",
        "rank_volatility",
        "top3_appearance_count",
        "top3_rate_when_visible",
        "median_display_price",
        "minimum_display_price",
        "maximum_display_price",
        "attraction_distance_km",
    ]
    frame = model[columns].sort_values(
        ["attraction_name", "appearance_rate", "hotel_name"],
        ascending=[True, False, True],
    )
    return _envelope(
        dataset_id="visibility",
        description="已出现酒店在42个计划日期中的Top 10出现率与排名波动。",
        grain="酒店—景区—查询块",
        data=_records(frame),
        units={
            "appearance_rate": "0到1",
            "rank": "Top 10名次",
            "price": "人民币元",
            "distance_km": "公里",
        },
        config=config,
        caveats=[
            "样本只包含至少出现过一次的酒店。",
            "未出现不能解释为售罄。",
        ],
    )


def _model_price_coefficients(
    config: dict[str, Any],
) -> dict[str, Any]:
    coefficients = pd.read_csv(
        ANALYSIS_DIR / SENSITIVITY_COEFFICIENTS_FILE
    )
    selected = coefficients.loc[
        coefficients["spec_id"].isin(
            ["d12_date_clustered", "d06_with_query_block_control"]
        )
    ].copy()
    selected["model_section"] = np.where(
        selected["spec_id"].eq("d12_date_clustered"),
        "date_effects",
        "hotel_quality_and_location",
    )
    selected["headline_status"] = selected["canonical_term"].map(
        {
            "national_day": "retain",
            "mid_autumn": "retain",
            "weekend": "retain",
            "star_level": "retain",
            "amap_rating": "downgraded_query_block_heterogeneity",
            "attraction_distance": "no_stable_association",
            "metro_distance": "no_stable_association",
            "metro_station_count": "borderline",
        }
    )
    columns = [
        "model_section",
        "spec_id",
        "outcome",
        "canonical_term",
        "estimate",
        "std_error",
        "ci_low",
        "ci_high",
        "p_value",
        "effect_pct",
        "effect_ci_low_pct",
        "effect_ci_high_pct",
        "effect_scale_note",
        "n_obs",
        "n_hotels",
        "covariance",
        "headline_status",
    ]
    return _envelope(
        dataset_id="model_price_coefficients",
        description="阶段D验证后的日期效应与典型价格主模型关注系数。",
        grain="模型—关注系数",
        data=_records(selected[columns]),
        units={
            "estimate": "模型系数",
            "effect": "百分比",
            "confidence_interval": "95%",
        },
        config=config,
        caveats=["系数是相关性或日期组差异，不代表因果效应。"],
    )


def _model_visibility_coefficients(
    config: dict[str, Any],
) -> dict[str, Any]:
    coefficients = pd.read_csv(ANALYSIS_DIR / MODEL_COEFFICIENTS_FILE)
    frame = coefficients.loc[
        coefficients["model_id"].eq("model_c_primary")
        & _to_bool(coefficients["is_focus_term"])
    ].copy()
    frame["odds_ratio"] = np.exp(frame["estimate"])
    frame["odds_ratio_ci_low"] = np.exp(frame["ci_low"])
    frame["odds_ratio_ci_high"] = np.exp(frame["ci_high"])
    frame["headline_status"] = np.where(
        frame["p_value"].lt(0.05),
        "clear_in_current_sample",
        "no_clear_association",
    )
    columns = [
        "model_id",
        "outcome",
        "term",
        "estimate",
        "std_error",
        "ci_low",
        "ci_high",
        "p_value",
        "odds_ratio",
        "odds_ratio_ci_low",
        "odds_ratio_ci_high",
        "n_obs",
        "n_entities",
        "covariance",
        "headline_status",
    ]
    return _envelope(
        dataset_id="model_visibility_coefficients",
        description="二项可见性模型的关注系数与赔率比。",
        grain="模型关注系数",
        data=_records(frame[columns]),
        units={
            "estimate": "log-odds",
            "odds_ratio": "倍数",
            "confidence_interval": "95%",
        },
        config=config,
        caveats=["样本不含从未出现酒店，不能解释市场绝对入选概率。"],
    )


def _quality_summary(
    config: dict[str, Any],
) -> dict[str, Any]:
    quality = pd.read_csv(ANALYSIS_DIR / "quality_metrics.csv")
    coverage = pd.read_csv(ANALYSIS_DIR / "field_coverage.csv")
    checks = pd.read_csv(ANALYSIS_DIR / SENSITIVITY_CHECKS_FILE)
    rows: list[dict[str, Any]] = []
    rows.extend(
        {
            "section": "data_quality",
            "item_id": row.metric,
            "label": row.interpretation,
            "value": row.value,
            "status": row.status,
            "severity": row.severity,
        }
        for row in quality.itertuples(index=False)
    )
    rows.extend(
        {
            "section": "field_coverage",
            "item_id": row.field,
            "label": f"{row.field}非空覆盖率",
            "value": row.coverage_rate,
            "status": "information",
            "severity": "low",
        }
        for row in coverage.itertuples(index=False)
    )
    rows.extend(
        {
            "section": "robustness",
            "item_id": row.check_id,
            "label": row.check_name,
            "value": bool(row.direction_stable),
            "status": row.status,
            "severity": "medium" if row.status == "caveat" else "low",
        }
        for row in checks.itertuples(index=False)
    )
    return _envelope(
        dataset_id="quality_summary",
        description="数据质量、字段覆盖和12项稳健性检查摘要。",
        grain="一项质量或稳健性检查一行",
        data=_json_safe(rows),
        units={"coverage_rate": "0到1"},
        config=config,
        caveats=["caveat表示可以展示但必须同时披露限制。"],
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_no_nonfinite(value: Any, *, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_no_nonfinite(item, path=f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_no_nonfinite(item, path=f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} 包含非有限数值")


def validate_web_exports(output_dir: Path | None = None) -> dict[str, Any]:
    output_dir = output_dir or WEB_DIR
    results: list[dict[str, Any]] = []
    for filename in WEB_FILES:
        path = output_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"缺少前端数据文件：{path}")
        value = json.loads(path.read_text(encoding="utf-8"))
        _assert_no_nonfinite(value)
        if value["schema_version"] != WEB_SCHEMA_VERSION:
            raise ValueError(f"{filename} schema_version不一致")
        if filename != "metadata.json":
            if value["row_count"] != len(value["data"]):
                raise ValueError(f"{filename} row_count与data长度不一致")
        results.append(
            {
                "filename": filename,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return {
        "status": "passed",
        "schema_version": WEB_SCHEMA_VERSION,
        "files_validated": len(results),
        "files": results,
    }


def export_web_data(output_dir: Path | None = None) -> dict[str, Any]:
    output_dir = output_dir or WEB_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_analysis_config()
    panel, model, hotels = _load_frames()
    validated = json.loads(
        (ANALYSIS_DIR / VALIDATED_FINDINGS_JSON_FILE).read_text(
            encoding="utf-8"
        )
    )
    payloads = {
        "overview.json": _overview(
            panel,
            model,
            hotels,
            validated,
            config,
        ),
        "price_by_attraction_date.json": _price_by_attraction_date(
            panel,
            config,
        ),
        "price_by_date_group.json": _price_by_date_group(config),
        "hotel_profiles.json": _hotel_profiles(model, hotels, config),
        "hotel_map.json": _hotel_map(model, hotels, config),
        "visibility.json": _visibility(model, config),
        "model_price_coefficients.json": _model_price_coefficients(config),
        "model_visibility_coefficients.json": (
            _model_visibility_coefficients(config)
        ),
        "quality_summary.json": _quality_summary(config),
    }
    for filename, payload in payloads.items():
        _atomic_write_json(payload, output_dir / filename)

    file_manifest = []
    for filename, payload in payloads.items():
        path = output_dir / filename
        file_manifest.append(
            {
                "filename": filename,
                "dataset_id": payload["dataset_id"],
                "grain": payload["grain"],
                "row_count": payload["row_count"],
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    metadata = {
        "schema_version": WEB_SCHEMA_VERSION,
        "dataset_id": "metadata",
        "description": "前端数据包的方法、文件清单、单位和解释边界。",
        "grain": "整个前端数据包",
        "analysis_version": config["analysis_version"],
        "data_as_of": config["analysis_as_of"],
        "row_count": len(file_manifest),
        "units": {
            "currency": "CNY人民币元",
            "distance_m": "米",
            "distance_km": "公里",
            "coordinates": "GCJ-02",
            "rates": "0到1，除非字段名以_pct结尾",
            "dates": "ISO 8601 YYYY-MM-DD",
        },
        "methodology": {
            "design": "单轮多策略未来入住日期截面",
            "formal_observation_key": (
                "attraction_id + checkin_date + flyai_shid"
            ),
            "price_model": (
                "酒店—景区固定效应或酒店—景区聚合OLS，标准误按酒店聚类"
            ),
            "visibility_model": (
                "42个计划日期展开的二项GLM，标准误按酒店聚类"
            ),
            "sensitivity_checks": 12,
            "validation_assessment": validated["overall_assessment"],
        },
        "enum_values": {
            "frontend_decision": [
                "core",
                "core_methodology",
                "supporting_only",
                "exclude_from_frontend_main_story",
            ],
            "query_blocks": sorted(
                panel["reference_query_block"].dropna().unique().tolist()
            ),
            "analysis_groups": config["date_group_order"],
            "match_confidence": ["high", "medium", "low", "unmatched"],
        },
        "required_caveats": validated["required_caveats"],
        "files": file_manifest,
    }
    _atomic_write_json(metadata, output_dir / "metadata.json")
    validation = validate_web_exports(output_dir)
    return {
        "status": "completed",
        "output_directory": str(output_dir),
        "files_written": len(WEB_FILES),
        "schema_version": WEB_SCHEMA_VERSION,
        "validation": validation,
    }
