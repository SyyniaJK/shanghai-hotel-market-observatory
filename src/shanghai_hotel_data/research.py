from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import kruskal, spearmanr
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .settings import CONFIG_DIR, DATA_DIR


ANALYSIS_CONFIG_PATH = CONFIG_DIR / "analysis.json"
ANALYSIS_DIR = DATA_DIR / "analysis"
FIGURES_DIR = ANALYSIS_DIR / "figures"
MODEL_SUMMARY_DIR = ANALYSIS_DIR / "model_summaries"

HOTEL_DATE_PANEL_FILE = "hotel_date_panel.csv"
HOTEL_ATTRACTION_MODEL_FILE = "hotel_attraction_model.csv"
QUALITY_METRICS_FILE = "quality_metrics.csv"
FIELD_COVERAGE_FILE = "field_coverage.csv"
BLOCK_COMPARISON_FILE = "block_comparison.csv"
ATTRACTION_SUMMARY_FILE = "attraction_price_summary.csv"
DATE_GROUP_SUMMARY_FILE = "date_group_summary.csv"
HOTEL_ATTRIBUTE_SUMMARY_FILE = "hotel_attribute_summary.csv"
FEATURE_CORRELATIONS_FILE = "feature_correlations.csv"
STATISTICAL_TESTS_FILE = "statistical_tests.csv"
MODEL_COEFFICIENTS_FILE = "model_coefficients.csv"
MODEL_FIT_FILE = "model_fit_summary.csv"
MODEL_VIF_FILE = "model_b_vif.csv"
SENSITIVITY_FILE = "sensitivity_results.csv"
CHART_CATALOG_FILE = "chart_catalog.csv"
FINDINGS_JSON_FILE = "research_findings.json"
FINDINGS_MD_FILE = "research_findings.md"
ANALYSIS_MANIFEST_FILE = "analysis_manifest.json"


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _atomic_write_json(value: Any, path: Path) -> None:
    _atomic_write_text(
        json.dumps(
            _json_safe(value),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        path,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def load_analysis_config() -> dict[str, Any]:
    try:
        return json.loads(ANALYSIS_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"无法读取分析配置 {ANALYSIS_CONFIG_PATH}: {exc}"
        ) from exc


def _read_processed(
    filename: str,
    *,
    dtype: dict[str, str] | None = None,
) -> pd.DataFrame:
    path = DATA_DIR / "processed" / filename
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}，请先运行 hotel-data clean")
    return pd.read_csv(path, dtype=dtype)


def _to_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    normalized = series.astype("string").str.strip().str.lower()
    return normalized.isin(("true", "1", "yes"))


def _numeric(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    for column in columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")


def _hotel_type_group(value: object) -> str:
    codes = [
        part.strip()
        for part in str(value or "").split("|")
        if part.strip().startswith("100")
    ]
    code = next(
        (candidate for candidate in codes if candidate != "100000"),
        codes[0] if codes else "",
    )
    mapping = {
        "100102": "五星级宾馆",
        "100103": "四星级宾馆",
        "100104": "三星级宾馆",
        "100105": "经济型连锁酒店",
        "100200": "旅馆/招待所",
        "100201": "青年旅舍",
        "100100": "宾馆酒店",
        "100000": "住宿服务（未细分）",
    }
    return mapping.get(code, "其他/未匹配")


def _price_outlier_bounds(
    series: pd.Series,
    *,
    multiplier: float,
) -> tuple[float, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    return q1 - multiplier * iqr, q3 + multiplier * iqr


def _bootstrap_cluster_median(
    frame: pd.DataFrame,
    *,
    value_column: str,
    cluster_column: str,
    iterations: int,
    seed: int,
) -> tuple[float | None, float | None]:
    data = frame[[value_column, cluster_column]].dropna()
    clusters = data[cluster_column].drop_duplicates().to_numpy()
    if len(clusters) < 2:
        return None, None
    grouped = {
        cluster: data.loc[
            data[cluster_column].eq(cluster), value_column
        ].to_numpy(dtype=float)
        for cluster in clusters
    }
    rng = np.random.default_rng(seed)
    estimates = np.empty(iterations, dtype=float)
    for index in range(iterations):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        values = np.concatenate([grouped[cluster] for cluster in sampled])
        estimates[index] = float(np.median(values))
    return (
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def prepare_analysis_data(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or load_analysis_config()
    observations = _read_processed(
        "search_observations.csv",
        dtype={"flyai_shid": "string"},
    )
    hotels = _read_processed(
        "hotels.csv",
        dtype={"flyai_shid": "string"},
    )
    attractions = _read_processed("attractions.csv")

    observations["flyai_shid"] = observations["flyai_shid"].astype("string")
    hotels["flyai_shid"] = hotels["flyai_shid"].astype("string")
    if hotels["flyai_shid"].duplicated().any():
        raise RuntimeError("hotels.csv 的 flyai_shid 不唯一")

    _numeric(
        observations,
        (
            "display_price",
            "reference_search_rank",
            "booking_lead_days",
            "attraction_distance_km",
        ),
    )
    _numeric(
        hotels,
        (
            "amap_hotel_longitude",
            "amap_hotel_latitude",
            "amap_match_score",
            "amap_rating",
            "nearest_metro_distance_m",
            "metro_station_count_1km",
            "nearby_hotel_count_1km",
            "restaurant_count_500m",
            "convenience_store_count_500m",
        ),
    )

    boolean_columns = (
        "nearby_hotel_count_1km_truncated",
        "restaurant_count_500m_truncated",
        "convenience_store_count_500m_truncated",
        "nearby_counts_truncated",
        "amap_match_reviewed",
    )
    for column in boolean_columns:
        if column in hotels:
            hotels[column] = _to_bool(hotels[column])

    hotels["hotel_type_group"] = hotels["hotel_typecode"].map(
        _hotel_type_group
    )
    star_order = config["star_level_order"]
    hotels["star_level_order"] = pd.to_numeric(
        hotels["star_level"].map(star_order), errors="coerce"
    )
    hotels["has_amap_coordinates"] = (
        hotels["amap_hotel_longitude"].notna()
        & hotels["amap_hotel_latitude"].notna()
    )
    hotels["is_high_confidence_match"] = (
        hotels["amap_match_confidence"].astype("string")
        == str(config["primary_match_confidence"])
    )
    hotels["is_shanghai_amap_match"] = (
        hotels["city_name_amap"].astype("string")
        == str(config["primary_geography"])
    )
    hotels["sample_primary_spatial"] = (
        hotels["has_amap_coordinates"]
        & hotels["is_high_confidence_match"]
        & hotels["is_shanghai_amap_match"]
    )
    hotels["sample_extended_spatial"] = hotels["has_amap_coordinates"]
    hotels["no_metro_found_within_search_radius"] = (
        hotels["has_amap_coordinates"]
        & hotels["nearest_metro_distance_m"].isna()
    )
    poi_flags = [
        column
        for column in (
            "nearby_hotel_count_1km_truncated",
            "restaurant_count_500m_truncated",
            "convenience_store_count_500m_truncated",
        )
        if column in hotels
    ]
    hotels["poi_result_incomplete"] = hotels[poi_flags].any(axis=1)

    hotel_columns = [
        "flyai_shid",
        "amap_hotel_poi_id",
        "amap_hotel_longitude",
        "amap_hotel_latitude",
        "amap_match_method",
        "amap_match_confidence",
        "amap_match_score",
        "amap_match_reviewed",
        "amap_rating",
        "business_area",
        "hotel_typecode",
        "hotel_type_group",
        "province_name_amap",
        "city_name_amap",
        "district_name_amap",
        "nearest_metro_station_name",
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
        "star_level_order",
        "has_amap_coordinates",
        "is_high_confidence_match",
        "is_shanghai_amap_match",
        "sample_primary_spatial",
        "sample_extended_spatial",
        "no_metro_found_within_search_radius",
        "poi_result_incomplete",
    ]
    panel = observations.merge(
        hotels[hotel_columns],
        on="flyai_shid",
        how="left",
        validate="many_to_one",
    )
    panel = panel.loc[
        panel["display_price"].notna() & panel["display_price"].gt(0)
    ].copy()
    panel["hotel_attraction_pair"] = (
        panel["flyai_shid"].astype("string")
        + "::"
        + panel["attraction_id"].astype("string")
    )
    panel["log_display_price"] = np.log(panel["display_price"])
    panel["is_weekend"] = _to_bool(panel["is_weekend"])
    panel["is_weekend_numeric"] = panel["is_weekend"].astype(int)

    near_term = (
        panel.loc[panel["analysis_group"].eq("near_term")]
        .groupby("flyai_shid")["display_price"]
        .median()
    )
    overall = panel.groupby("flyai_shid")["display_price"].median()
    baseline = near_term.reindex(overall.index).fillna(overall)
    panel["hotel_near_term_median_price"] = panel["flyai_shid"].map(
        baseline
    )
    panel["price_premium_pct_vs_near_term"] = (
        panel["display_price"] / panel["hotel_near_term_median_price"] - 1
    ) * 100

    multiplier = float(config["price_outlier_iqr_multiplier"])
    lower, upper = _price_outlier_bounds(
        panel["display_price"], multiplier=multiplier
    )
    panel["price_outlier_iqr"] = (
        panel["display_price"].lt(lower)
        | panel["display_price"].gt(upper)
    )
    panel["attraction_distance_band"] = pd.cut(
        panel["attraction_distance_km"],
        bins=config["attraction_distance_bins_km"],
        labels=config["attraction_distance_labels"],
        include_lowest=True,
        right=False,
    )
    panel["metro_distance_band"] = pd.cut(
        panel["nearest_metro_distance_m"],
        bins=config["metro_distance_bins_m"],
        labels=config["metro_distance_labels"],
        include_lowest=True,
        right=False,
    )
    panel["log1p_attraction_distance"] = np.log1p(
        panel["attraction_distance_km"]
    )
    panel["log1p_nearest_metro_distance"] = np.log1p(
        panel["nearest_metro_distance_m"]
    )

    panel_sort = [
        "reference_query_block",
        "attraction_id",
        "checkin_date",
        "reference_search_rank",
        "flyai_shid",
    ]
    panel = panel.sort_values(panel_sort, kind="stable").reset_index(drop=True)

    group_columns = [
        "flyai_shid",
        "hotel_name",
        "attraction_id",
        "attraction_name",
        "reference_query_block",
        "reference_query_sort",
    ]
    model = (
        panel.groupby(group_columns, dropna=False, sort=True)
        .agg(
            observation_count=("search_observation_id", "size"),
            appeared_checkin_dates=("checkin_date", "nunique"),
            minimum_display_price=("display_price", "min"),
            median_display_price=("display_price", "median"),
            mean_display_price=("display_price", "mean"),
            maximum_display_price=("display_price", "max"),
            price_standard_deviation=("display_price", "std"),
            median_price_premium_pct=(
                "price_premium_pct_vs_near_term",
                "median",
            ),
            median_rank=("reference_search_rank", "median"),
            rank_volatility=("reference_search_rank", "std"),
            top3_appearance_count=(
                "reference_search_rank",
                lambda value: int(pd.to_numeric(value).le(3).sum()),
            ),
            attraction_distance_km=("attraction_distance_km", "median"),
        )
        .reset_index()
    )
    planned_dates = int(panel["checkin_date"].nunique())
    model["planned_checkin_dates"] = planned_dates
    model["appearance_rate"] = (
        model["appeared_checkin_dates"] / planned_dates
    )
    model["top3_rate_when_visible"] = (
        model["top3_appearance_count"] / model["observation_count"]
    )
    model["price_range"] = (
        model["maximum_display_price"]
        - model["minimum_display_price"]
    )
    model["rank_volatility"] = model["rank_volatility"].fillna(0.0)
    model["price_standard_deviation"] = model[
        "price_standard_deviation"
    ].fillna(0.0)

    model_hotel_columns = [
        column
        for column in hotel_columns
        if column != "flyai_shid"
    ] + [
        "star_level",
    ]
    model = model.merge(
        hotels[["flyai_shid", *model_hotel_columns]],
        on="flyai_shid",
        how="left",
        validate="many_to_one",
    )
    model["log_median_display_price"] = np.log(
        model["median_display_price"]
    )
    model["log1p_attraction_distance"] = np.log1p(
        model["attraction_distance_km"]
    )
    model["log1p_nearest_metro_distance"] = np.log1p(
        model["nearest_metro_distance_m"]
    )
    model_lower, model_upper = _price_outlier_bounds(
        model["median_display_price"], multiplier=multiplier
    )
    model["price_outlier_iqr"] = (
        model["median_display_price"].lt(model_lower)
        | model["median_display_price"].gt(model_upper)
    )
    model = model.sort_values(group_columns, kind="stable").reset_index(
        drop=True
    )

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_csv(panel, ANALYSIS_DIR / HOTEL_DATE_PANEL_FILE)
    _atomic_write_csv(model, ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE)
    _atomic_write_csv(
        hotels,
        ANALYSIS_DIR / "hotel_analysis_profile.csv",
    )
    _atomic_write_csv(
        attractions,
        ANALYSIS_DIR / "attraction_analysis_profile.csv",
    )

    return {
        "hotel_date_panel_rows": len(panel),
        "hotel_attraction_model_rows": len(model),
        "hotel_rows": len(hotels),
        "attraction_rows": len(attractions),
        "planned_checkin_dates": planned_dates,
        "price_outlier_lower": lower,
        "price_outlier_upper": upper,
        "hotel_date_panel": str(ANALYSIS_DIR / HOTEL_DATE_PANEL_FILE),
        "hotel_attraction_model": str(
            ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE
        ),
    }


def _load_analysis_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    panel_path = ANALYSIS_DIR / HOTEL_DATE_PANEL_FILE
    model_path = ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE
    hotel_path = ANALYSIS_DIR / "hotel_analysis_profile.csv"
    for path in (panel_path, model_path, hotel_path):
        if not path.exists():
            raise FileNotFoundError(
                f"缺少 {path}，请先运行分析阶段A"
            )
    panel = pd.read_csv(panel_path, dtype={"flyai_shid": "string"})
    model = pd.read_csv(model_path, dtype={"flyai_shid": "string"})
    hotels = pd.read_csv(hotel_path, dtype={"flyai_shid": "string"})
    for frame in (panel, model, hotels):
        for column in (
            "is_high_confidence_match",
            "is_shanghai_amap_match",
            "sample_primary_spatial",
            "sample_extended_spatial",
            "price_outlier_iqr",
            "poi_result_incomplete",
        ):
            if column in frame:
                frame[column] = _to_bool(frame[column])
    return panel, model, hotels


def build_quality_and_eda_outputs(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or load_analysis_config()
    panel, model, hotels = _load_analysis_frames()
    iterations = int(config["bootstrap_iterations"])
    seed = int(config["random_seed"])

    formal_key = ["attraction_id", "checkin_date", "flyai_shid"]
    block_sets = {
        block: set(group["flyai_shid"].dropna().astype(str))
        for block, group in panel.groupby("reference_query_block")
    }
    overlap = (
        len(set.intersection(*block_sets.values()))
        if len(block_sets) > 1
        else 0
    )
    quality_records = [
        {
            "metric": "formal_observations",
            "value": len(panel),
            "status": "passed" if len(panel) >= 1500 else "failed",
            "severity": "critical",
            "interpretation": "正式有价观测不少于1500条",
        },
        {
            "metric": "unique_hotels",
            "value": panel["flyai_shid"].nunique(),
            "status": "information",
            "severity": "low",
            "interpretation": "正式样本中的独立酒店数量",
        },
        {
            "metric": "configured_attractions",
            "value": panel["attraction_id"].nunique(),
            "status": (
                "passed"
                if panel["attraction_id"].nunique() == 6
                else "failed"
            ),
            "severity": "critical",
            "interpretation": "研究覆盖6个景区",
        },
        {
            "metric": "unique_checkin_dates",
            "value": panel["checkin_date"].nunique(),
            "status": (
                "passed"
                if panel["checkin_date"].nunique() == 42
                else "failed"
            ),
            "severity": "critical",
            "interpretation": "研究覆盖42个未来入住日期",
        },
        {
            "metric": "formal_key_duplicates",
            "value": int(panel.duplicated(formal_key).sum()),
            "status": (
                "passed"
                if not panel.duplicated(formal_key).any()
                else "failed"
            ),
            "severity": "critical",
            "interpretation": "景区—日期—酒店正式唯一键",
        },
        {
            "metric": "positive_price_share",
            "value": float(panel["display_price"].gt(0).mean()),
            "status": (
                "passed"
                if panel["display_price"].gt(0).all()
                else "failed"
            ),
            "severity": "critical",
            "interpretation": "正式价格均为正数",
        },
        {
            "metric": "query_block_hotel_overlap",
            "value": overlap,
            "status": "caveat",
            "severity": "high",
            "interpretation": "两个查询块酒店集合无交集，不能估计排序因果效应",
        },
        {
            "metric": "amap_coordinate_coverage",
            "value": float(hotels["has_amap_coordinates"].mean()),
            "status": (
                "passed"
                if hotels["has_amap_coordinates"].mean() >= 0.9
                else "needs_attention"
            ),
            "severity": "medium",
            "interpretation": "获得统一高德坐标的酒店比例",
        },
        {
            "metric": "poi_incomplete_share_among_geocoded",
            "value": float(
                hotels.loc[
                    hotels["has_amap_coordinates"],
                    "poi_result_incomplete",
                ].mean()
            ),
            "status": "caveat",
            "severity": "high",
            "interpretation": "周边POI计数多为返回下界，不进入主模型",
        },
    ]
    quality = pd.DataFrame(quality_records)

    coverage_fields = [
        ("display_price", panel, "正式观测"),
        ("attraction_distance_km", panel, "正式观测"),
        ("amap_hotel_longitude", hotels, "酒店"),
        ("amap_rating", hotels, "酒店"),
        ("business_area", hotels, "酒店"),
        ("hotel_typecode", hotels, "酒店"),
        ("nearest_metro_distance_m", hotels, "酒店"),
        ("metro_station_count_1km", hotels, "酒店"),
        ("nearby_hotel_count_1km", hotels, "酒店"),
        ("restaurant_count_500m", hotels, "酒店"),
        ("convenience_store_count_500m", hotels, "酒店"),
    ]
    coverage = pd.DataFrame(
        [
            {
                "field": field,
                "grain": grain,
                "non_null_count": int(frame[field].notna().sum()),
                "row_count": len(frame),
                "coverage_rate": float(frame[field].notna().mean()),
            }
            for field, frame, grain in coverage_fields
        ]
    )

    context_count = (
        panel["attraction_id"].nunique()
        * panel["checkin_date"].nunique()
    )
    block = (
        panel.groupby("reference_query_block", sort=True)
        .agg(
            observations=("search_observation_id", "size"),
            hotels=("flyai_shid", "nunique"),
            attractions=("attraction_id", "nunique"),
            dates=("checkin_date", "nunique"),
            minimum_price=("display_price", "min"),
            median_price=("display_price", "median"),
            mean_price=("display_price", "mean"),
            maximum_price=("display_price", "max"),
        )
        .reset_index()
    )
    block["planned_contexts"] = context_count
    block["mean_hotels_per_context"] = (
        block["observations"] / context_count
    )
    block["hotel_overlap_with_other_blocks"] = overlap

    attraction_records: list[dict[str, Any]] = []
    for index, (name, group) in enumerate(
        panel.groupby("attraction_name", sort=True)
    ):
        ci_low, ci_high = _bootstrap_cluster_median(
            group,
            value_column="display_price",
            cluster_column="flyai_shid",
            iterations=iterations,
            seed=seed + index,
        )
        attraction_records.append(
            {
                "attraction_name": name,
                "observations": len(group),
                "hotels": group["flyai_shid"].nunique(),
                "dates": group["checkin_date"].nunique(),
                "minimum_price": float(group["display_price"].min()),
                "p25_price": float(group["display_price"].quantile(0.25)),
                "median_price": float(group["display_price"].median()),
                "mean_price": float(group["display_price"].mean()),
                "p75_price": float(group["display_price"].quantile(0.75)),
                "maximum_price": float(group["display_price"].max()),
                "median_price_ci_low": ci_low,
                "median_price_ci_high": ci_high,
            }
        )
    attraction_summary = pd.DataFrame(attraction_records)

    date_group_records: list[dict[str, Any]] = []
    order = list(config["date_group_order"])
    for index, group_name in enumerate(order):
        group = panel.loc[panel["analysis_group"].eq(group_name)]
        if group.empty:
            continue
        ci_low, ci_high = _bootstrap_cluster_median(
            group,
            value_column="price_premium_pct_vs_near_term",
            cluster_column="flyai_shid",
            iterations=iterations,
            seed=seed + 100 + index,
        )
        date_group_records.append(
            {
                "analysis_group": group_name,
                "analysis_group_label": config["date_group_labels"][
                    group_name
                ],
                "observations": len(group),
                "hotels": group["flyai_shid"].nunique(),
                "dates": group["checkin_date"].nunique(),
                "median_price": float(group["display_price"].median()),
                "median_premium_pct": float(
                    group["price_premium_pct_vs_near_term"].median()
                ),
                "mean_premium_pct": float(
                    group["price_premium_pct_vs_near_term"].mean()
                ),
                "premium_ci_low": ci_low,
                "premium_ci_high": ci_high,
            }
        )
    date_group_summary = pd.DataFrame(date_group_records)

    hotel_level = (
        panel.groupby(
            [
                "flyai_shid",
                "hotel_name",
                "star_level",
                "hotel_type_group",
                "business_area",
            ],
            dropna=False,
        )
        .agg(
            median_display_price=("display_price", "median"),
            observation_count=("search_observation_id", "size"),
        )
        .reset_index()
    )
    attribute_records: list[dict[str, Any]] = []
    for dimension in ("star_level", "hotel_type_group", "business_area"):
        for value, group in hotel_level.groupby(
            dimension, dropna=False, sort=True
        ):
            if dimension == "business_area" and len(group) < 2:
                continue
            attribute_records.append(
                {
                    "dimension": dimension,
                    "category": (
                        "缺失" if pd.isna(value) else str(value)
                    ),
                    "hotels": group["flyai_shid"].nunique(),
                    "median_hotel_price": float(
                        group["median_display_price"].median()
                    ),
                    "mean_hotel_price": float(
                        group["median_display_price"].mean()
                    ),
                    "p25_hotel_price": float(
                        group["median_display_price"].quantile(0.25)
                    ),
                    "p75_hotel_price": float(
                        group["median_display_price"].quantile(0.75)
                    ),
                }
            )
    attribute_summary = pd.DataFrame(attribute_records)

    correlation_records: list[dict[str, Any]] = []
    feature_specs = [
        ("amap_rating", "core"),
        ("attraction_distance_km", "core"),
        ("nearest_metro_distance_m", "core"),
        ("metro_station_count_1km", "core"),
        ("nearby_hotel_count_1km", "supplemental_lower_bound"),
        ("restaurant_count_500m", "supplemental_lower_bound"),
        ("convenience_store_count_500m", "supplemental_lower_bound"),
    ]
    primary = model.loc[model["sample_primary_spatial"]].copy()
    for feature, role in feature_specs:
        for outcome in ("median_display_price", "appearance_rate"):
            subset = primary[[feature, outcome]].dropna()
            if len(subset) < 4 or subset[feature].nunique() < 2:
                rho, p_value = np.nan, np.nan
            else:
                rho, p_value = spearmanr(
                    subset[feature], subset[outcome]
                )
            correlation_records.append(
                {
                    "sample": "primary_high_confidence_shanghai",
                    "feature": feature,
                    "feature_role": role,
                    "outcome": outcome,
                    "n": len(subset),
                    "spearman_rho": rho,
                    "p_value": p_value,
                    "interpretation_boundary": (
                        "返回数量下界，仅作补充"
                        if role.startswith("supplemental")
                        else "相关性，不作因果解释"
                    ),
                }
            )
            truncated_column = {
                "nearby_hotel_count_1km": (
                    "nearby_hotel_count_1km_truncated"
                ),
                "restaurant_count_500m": (
                    "restaurant_count_500m_truncated"
                ),
                "convenience_store_count_500m": (
                    "convenience_store_count_500m_truncated"
                ),
            }.get(feature)
            if truncated_column:
                exact = primary.loc[
                    ~_to_bool(primary[truncated_column]),
                    [feature, outcome],
                ].dropna()
                if len(exact) >= 4 and exact[feature].nunique() >= 2:
                    exact_rho, exact_p = spearmanr(
                        exact[feature], exact[outcome]
                    )
                else:
                    exact_rho, exact_p = np.nan, np.nan
                correlation_records.append(
                    {
                        "sample": "untruncated_only",
                        "feature": feature,
                        "feature_role": "sensitivity",
                        "outcome": outcome,
                        "n": len(exact),
                        "spearman_rho": exact_rho,
                        "p_value": exact_p,
                        "interpretation_boundary": (
                            "完整子样本可能很小，仅作敏感性检查"
                        ),
                    }
                )
    correlations = pd.DataFrame(correlation_records)

    tests: list[dict[str, Any]] = []
    attraction_groups = [
        group["median_display_price"].dropna().to_numpy()
        for _, group in model.groupby("attraction_name")
        if group["median_display_price"].notna().sum() >= 2
    ]
    if len(attraction_groups) >= 2:
        statistic, p_value = kruskal(*attraction_groups)
        tests.append(
            {
                "test_id": "rq1_attraction_price_kruskal",
                "research_question": 1,
                "method": "Kruskal-Wallis",
                "grain": "酒店—景区中位展示价",
                "statistic": statistic,
                "p_value": p_value,
                "n": int(sum(len(group) for group in attraction_groups)),
                "caveat": "酒店可能在多个景区出现，检验作为描述性证据",
            }
        )
    date_groups = [
        group["price_premium_pct_vs_near_term"].dropna().to_numpy()
        for _, group in panel.groupby("analysis_group")
        if group["price_premium_pct_vs_near_term"].notna().sum() >= 2
    ]
    if len(date_groups) >= 2:
        statistic, p_value = kruskal(*date_groups)
        tests.append(
            {
                "test_id": "rq2_date_group_premium_kruskal",
                "research_question": 2,
                "method": "Kruskal-Wallis",
                "grain": "酒店—景区—入住日期相对近期基准溢价",
                "statistic": statistic,
                "p_value": p_value,
                "n": int(sum(len(group) for group in date_groups)),
                "caveat": "重复酒店观测不独立，主结论以酒店固定效应模型为准",
            }
        )
    tests_frame = pd.DataFrame(tests)

    _atomic_write_csv(quality, ANALYSIS_DIR / QUALITY_METRICS_FILE)
    _atomic_write_csv(coverage, ANALYSIS_DIR / FIELD_COVERAGE_FILE)
    _atomic_write_csv(block, ANALYSIS_DIR / BLOCK_COMPARISON_FILE)
    _atomic_write_csv(
        attraction_summary,
        ANALYSIS_DIR / ATTRACTION_SUMMARY_FILE,
    )
    _atomic_write_csv(
        date_group_summary,
        ANALYSIS_DIR / DATE_GROUP_SUMMARY_FILE,
    )
    _atomic_write_csv(
        attribute_summary,
        ANALYSIS_DIR / HOTEL_ATTRIBUTE_SUMMARY_FILE,
    )
    _atomic_write_csv(
        correlations,
        ANALYSIS_DIR / FEATURE_CORRELATIONS_FILE,
    )
    _atomic_write_csv(
        tests_frame,
        ANALYSIS_DIR / STATISTICAL_TESTS_FILE,
    )
    return {
        "quality_metrics": len(quality),
        "field_coverage_rows": len(coverage),
        "block_comparison_rows": len(block),
        "attraction_summary_rows": len(attraction_summary),
        "date_group_summary_rows": len(date_group_summary),
        "hotel_attribute_summary_rows": len(attribute_summary),
        "feature_correlation_rows": len(correlations),
        "statistical_tests": len(tests_frame),
    }


def _tidy_result(
    result: Any,
    *,
    model_id: str,
    model_family: str,
    outcome: str,
    sample: str,
    cluster_column: str,
    n_entities: int,
    focus_prefixes: tuple[str, ...],
) -> pd.DataFrame:
    confidence = result.conf_int()
    if not isinstance(confidence, pd.DataFrame):
        confidence = pd.DataFrame(
            confidence,
            index=result.model.exog_names,
            columns=[0, 1],
        )
    names = list(result.model.exog_names)
    params = pd.Series(np.asarray(result.params), index=names)
    standard_errors = pd.Series(np.asarray(result.bse), index=names)
    p_values = pd.Series(np.asarray(result.pvalues), index=names)
    records = []
    for term in names:
        records.append(
            {
                "model_id": model_id,
                "model_family": model_family,
                "outcome": outcome,
                "sample": sample,
                "term": term,
                "estimate": float(params[term]),
                "std_error": float(standard_errors[term]),
                "ci_low": float(confidence.loc[term].iloc[0]),
                "ci_high": float(confidence.loc[term].iloc[1]),
                "p_value": float(p_values[term]),
                "n_obs": int(result.nobs),
                "n_entities": n_entities,
                "covariance": f"clustered_by_{cluster_column}",
                "is_focus_term": any(
                    term.startswith(prefix) for prefix in focus_prefixes
                ),
            }
        )
    return pd.DataFrame(records)


def _fit_ols(
    frame: pd.DataFrame,
    *,
    model_id: str,
    outcome: str,
    formula: str,
    sample: str,
    cluster_column: str,
    focus_prefixes: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    model = smf.ols(formula, data=frame)
    used = frame.loc[model.data.row_labels]
    result = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": used[cluster_column]},
    )
    tidy = _tidy_result(
        result,
        model_id=model_id,
        model_family="OLS",
        outcome=outcome,
        sample=sample,
        cluster_column=cluster_column,
        n_entities=used[cluster_column].nunique(),
        focus_prefixes=focus_prefixes,
    )
    fit = {
        "model_id": model_id,
        "model_family": "OLS",
        "outcome": outcome,
        "sample": sample,
        "formula": formula,
        "n_obs": int(result.nobs),
        "n_entities": int(used[cluster_column].nunique()),
        "design_columns": int(result.model.exog.shape[1]),
        "design_rank": int(np.linalg.matrix_rank(result.model.exog)),
        "cluster_robust_joint_test_note": (
            "固定效应参数较多；整体联合F检验不作为研究结论，"
            "仅解释预先指定的关注系数与聚类稳健区间"
        ),
        "r_squared": float(result.rsquared),
        "adjusted_r_squared": float(result.rsquared_adj),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "status": "success",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summary = result.summary().as_text()
    summary = (
        "推断说明：固定效应参数较多，整体联合F检验不作为研究结论；"
        "关注预先指定系数及按酒店聚类的稳健区间。\n\n"
        + summary
    )
    return tidy, fit, summary


def _expand_visibility_trials(frame: pd.DataFrame) -> pd.DataFrame:
    planned = (
        pd.to_numeric(frame["planned_checkin_dates"], errors="coerce")
        .fillna(0)
        .round()
        .astype(int)
    )
    appeared = (
        pd.to_numeric(frame["appeared_checkin_dates"], errors="coerce")
        .fillna(0)
        .round()
        .astype(int)
        .clip(lower=0)
    )
    appeared = appeared.where(appeared.le(planned), planned)
    valid = planned.gt(0)
    source = frame.loc[valid].copy()
    planned = planned.loc[valid]
    appeared = appeared.loc[valid]
    expanded = source.loc[source.index.repeat(planned)].copy()
    expanded["was_visible"] = np.concatenate(
        [
            np.concatenate(
                (
                    np.ones(successes, dtype=int),
                    np.zeros(total - successes, dtype=int),
                )
            )
            for successes, total in zip(
                appeared.to_numpy(),
                planned.to_numpy(),
                strict=True,
            )
        ]
    )
    return expanded.reset_index(drop=True)


def _fit_binomial(
    frame: pd.DataFrame,
    *,
    model_id: str,
    formula: str,
    sample: str,
    cluster_column: str,
    focus_prefixes: tuple[str, ...],
) -> tuple[pd.DataFrame, dict[str, Any], str]:
    expanded = _expand_visibility_trials(frame)
    model = smf.glm(
        formula,
        data=expanded,
        family=sm.families.Binomial(),
    )
    used = expanded.loc[model.data.row_labels]
    result = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": used[cluster_column]},
    )
    tidy = _tidy_result(
        result,
        model_id=model_id,
        model_family="Binomial GLM",
        outcome="appearance_rate",
        sample=sample,
        cluster_column=cluster_column,
        n_entities=used[cluster_column].nunique(),
        focus_prefixes=focus_prefixes,
    )
    fit = {
        "model_id": model_id,
        "model_family": "Binomial GLM",
        "outcome": "appearance_rate",
        "sample": sample,
        "formula": formula,
        "n_obs": int(result.nobs),
        "aggregated_hotel_attraction_rows": int(len(frame)),
        "n_entities": int(used[cluster_column].nunique()),
        "design_columns": int(result.model.exog.shape[1]),
        "design_rank": int(np.linalg.matrix_rank(result.model.exog)),
        "cluster_robust_joint_test_note": (
            "每个酒店—景区的计划日期展开为二元可见性试验；"
            "标准误按酒店聚类"
        ),
        "r_squared": None,
        "adjusted_r_squared": None,
        "aic": float(result.aic),
        "bic": None,
        "deviance": float(result.deviance),
        "null_deviance": float(result.null_deviance),
        "status": "success",
    }
    summary = (
        "推断说明：每个酒店—景区的计划日期已展开为二元可见性试验；"
        "标准误按酒店聚类。样本仅含至少出现过一次的酒店。\n\n"
        + result.summary().as_text()
    )
    return tidy, fit, summary


def _model_b_sample(
    model: pd.DataFrame,
    *,
    primary: bool,
    exclude_outliers: bool,
) -> pd.DataFrame:
    frame = model.copy()
    if primary:
        frame = frame.loc[frame["sample_primary_spatial"]]
    else:
        frame = frame.loc[frame["sample_extended_spatial"]]
    if exclude_outliers:
        frame = frame.loc[~frame["price_outlier_iqr"]]
    required = [
        "median_display_price",
        "star_level_order",
        "amap_rating",
        "attraction_distance_km",
        "nearest_metro_distance_m",
        "metro_station_count_1km",
    ]
    return frame.dropna(subset=required).copy()


def build_models(
    config: dict[str, Any] | None = None,
    *,
    include_price_models: bool = True,
    include_visibility_models: bool = True,
) -> dict[str, Any]:
    config = config or load_analysis_config()
    panel, model, _ = _load_analysis_frames()
    coefficient_frames: list[pd.DataFrame] = []
    fit_records: list[dict[str, Any]] = []
    summaries: dict[str, str] = {}

    if include_price_models:
        formula_a = (
            "log_display_price ~ "
            "C(analysis_group, Treatment(reference='near_term')) "
            "+ is_weekend_numeric + C(hotel_attraction_pair)"
        )
        for model_id, sample_name, frame in (
            ("model_a_full", "all_formal_observations", panel),
            (
                "model_a_without_price_outliers",
                "formal_observations_without_iqr_outliers",
                panel.loc[~panel["price_outlier_iqr"]],
            ),
        ):
            tidy, fit, summary = _fit_ols(
                frame,
                model_id=model_id,
                outcome="log_display_price",
                formula=formula_a,
                sample=sample_name,
                cluster_column="flyai_shid",
                focus_prefixes=(
                    "C(analysis_group",
                    "is_weekend_numeric",
                ),
            )
            coefficient_frames.append(tidy)
            fit_records.append(fit)
            summaries[model_id] = summary

        formula_b = (
            "log_median_display_price ~ star_level_order + amap_rating "
            "+ log1p_attraction_distance "
            "+ log1p_nearest_metro_distance "
            "+ metro_station_count_1km "
            "+ C(attraction_id) + C(reference_query_block)"
        )
        for model_id, sample_name, frame in (
            (
                "model_b_primary",
                "high_confidence_shanghai_complete_cases",
                _model_b_sample(
                    model,
                    primary=True,
                    exclude_outliers=False,
                ),
            ),
            (
                "model_b_extended",
                "all_geocoded_complete_cases",
                _model_b_sample(
                    model,
                    primary=False,
                    exclude_outliers=False,
                ),
            ),
            (
                "model_b_primary_without_price_outliers",
                "high_confidence_shanghai_without_iqr_outliers",
                _model_b_sample(
                    model,
                    primary=True,
                    exclude_outliers=True,
                ),
            ),
        ):
            tidy, fit, summary = _fit_ols(
                frame,
                model_id=model_id,
                outcome="log_median_display_price",
                formula=formula_b,
                sample=sample_name,
                cluster_column="flyai_shid",
                focus_prefixes=(
                    "star_level_order",
                    "amap_rating",
                    "log1p_attraction_distance",
                    "log1p_nearest_metro_distance",
                    "metro_station_count_1km",
                ),
            )
            coefficient_frames.append(tidy)
            fit_records.append(fit)
            summaries[model_id] = summary

        vif_frame = _model_b_sample(
            model,
            primary=True,
            exclude_outliers=False,
        )
        vif_columns = [
            "star_level_order",
            "amap_rating",
            "log1p_attraction_distance",
            "log1p_nearest_metro_distance",
            "metro_station_count_1km",
        ]
        vif_values = sm.add_constant(
            vif_frame[vif_columns].astype(float),
            has_constant="add",
        )
        vif = pd.DataFrame(
            [
                {
                    "variable": column,
                    "vif": float(
                        variance_inflation_factor(
                            vif_values.to_numpy(),
                            index,
                        )
                    ),
                    "n": len(vif_values),
                }
                for index, column in enumerate(vif_values.columns)
                if column != "const"
            ]
        )
        _atomic_write_csv(vif, ANALYSIS_DIR / MODEL_VIF_FILE)

    if include_visibility_models:
        formula_c = (
            "was_visible ~ log_median_display_price + amap_rating "
            "+ log1p_attraction_distance "
            "+ log1p_nearest_metro_distance "
            "+ metro_station_count_1km "
            "+ C(attraction_id) + C(reference_query_block)"
        )
        for model_id, sample_name, frame in (
            (
                "model_c_primary",
                "high_confidence_shanghai_complete_cases",
                _model_b_sample(
                    model,
                    primary=True,
                    exclude_outliers=False,
                ),
            ),
            (
                "model_c_extended",
                "all_geocoded_complete_cases",
                _model_b_sample(
                    model,
                    primary=False,
                    exclude_outliers=False,
                ),
            ),
        ):
            tidy, fit, summary = _fit_binomial(
                frame,
                model_id=model_id,
                formula=formula_c,
                sample=sample_name,
                cluster_column="flyai_shid",
                focus_prefixes=(
                    "log_median_display_price",
                    "amap_rating",
                    "log1p_attraction_distance",
                    "log1p_nearest_metro_distance",
                    "metro_station_count_1km",
                ),
            )
            coefficient_frames.append(tidy)
            fit_records.append(fit)
            summaries[model_id] = summary

    coefficients = (
        pd.concat(coefficient_frames, ignore_index=True)
        if coefficient_frames
        else pd.DataFrame()
    )
    fits = pd.DataFrame(fit_records)
    sensitivity = (
        coefficients.loc[coefficients["is_focus_term"]].copy()
        if not coefficients.empty
        else pd.DataFrame()
    )

    _atomic_write_csv(
        coefficients,
        ANALYSIS_DIR / MODEL_COEFFICIENTS_FILE,
    )
    _atomic_write_csv(fits, ANALYSIS_DIR / MODEL_FIT_FILE)
    _atomic_write_csv(sensitivity, ANALYSIS_DIR / SENSITIVITY_FILE)
    for model_id, summary in summaries.items():
        _atomic_write_text(
            summary,
            MODEL_SUMMARY_DIR / f"{model_id}.txt",
        )
    return {
        "model_count": len(fits),
        "coefficient_rows": len(coefficients),
        "sensitivity_rows": len(sensitivity),
        "successful_models": int(fits["status"].eq("success").sum()),
        "price_models_included": include_price_models,
        "visibility_models_included": include_visibility_models,
    }


def _safe_record(
    frame: pd.DataFrame,
    condition: pd.Series,
) -> dict[str, Any] | None:
    values = frame.loc[condition]
    if values.empty:
        return None
    return values.iloc[0].to_dict()


def _coefficient_record(
    frame: pd.DataFrame,
    *,
    model_id: str,
    term_contains: str,
) -> dict[str, Any] | None:
    return _safe_record(
        frame,
        frame["model_id"].eq(model_id)
        & frame["term"].str.contains(
            term_contains,
            regex=False,
            na=False,
        ),
    )


def _log_coefficient_effect_pct(
    record: dict[str, Any] | None,
    *,
    increment: float = 1.0,
) -> float | None:
    if record is None:
        return None
    return (math.exp(float(record["estimate"]) * increment) - 1) * 100


def build_research_findings(
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = config or load_analysis_config()
    attraction = pd.read_csv(ANALYSIS_DIR / ATTRACTION_SUMMARY_FILE)
    dates = pd.read_csv(ANALYSIS_DIR / DATE_GROUP_SUMMARY_FILE)
    blocks = pd.read_csv(ANALYSIS_DIR / BLOCK_COMPARISON_FILE)
    attributes = pd.read_csv(
        ANALYSIS_DIR / HOTEL_ATTRIBUTE_SUMMARY_FILE
    )
    correlations = pd.read_csv(
        ANALYSIS_DIR / FEATURE_CORRELATIONS_FILE
    )
    coefficients = pd.read_csv(
        ANALYSIS_DIR / MODEL_COEFFICIENTS_FILE
    )
    coefficients["is_focus_term"] = _to_bool(
        coefficients["is_focus_term"]
    )
    fits = pd.read_csv(ANALYSIS_DIR / MODEL_FIT_FILE)
    panel = pd.read_csv(ANALYSIS_DIR / HOTEL_DATE_PANEL_FILE)
    hotel_profile = pd.read_csv(
        ANALYSIS_DIR / "hotel_analysis_profile.csv"
    )

    highest_attraction = attraction.loc[
        attraction["median_price"].idxmax()
    ].to_dict()
    lowest_attraction = attraction.loc[
        attraction["median_price"].idxmin()
    ].to_dict()
    highest_date_group = dates.loc[
        dates["median_premium_pct"].idxmax()
    ].to_dict()
    lowest_date_group = dates.loc[
        dates["median_premium_pct"].idxmin()
    ].to_dict()
    star_rows = attributes.loc[attributes["dimension"].eq("star_level")]
    type_rows = attributes.loc[
        attributes["dimension"].eq("hotel_type_group")
    ]
    rating_price = _safe_record(
        correlations,
        correlations["sample"].eq(
            "primary_high_confidence_shanghai"
        )
        & correlations["feature"].eq("amap_rating")
        & correlations["outcome"].eq("median_display_price"),
    )
    distance_price = _safe_record(
        correlations,
        correlations["sample"].eq(
            "primary_high_confidence_shanghai"
        )
        & correlations["feature"].eq("attraction_distance_km")
        & correlations["outcome"].eq("median_display_price"),
    )
    metro_price = _safe_record(
        correlations,
        correlations["sample"].eq(
            "primary_high_confidence_shanghai"
        )
        & correlations["feature"].eq("nearest_metro_distance_m")
        & correlations["outcome"].eq("median_display_price"),
    )
    distance_visibility = _safe_record(
        correlations,
        correlations["sample"].eq(
            "primary_high_confidence_shanghai"
        )
        & correlations["feature"].eq("attraction_distance_km")
        & correlations["outcome"].eq("appearance_rate"),
    )
    block_records = blocks.to_dict("records")

    model_a_terms = coefficients.loc[
        coefficients["model_id"].eq("model_a_full")
        & coefficients["is_focus_term"]
    ].to_dict("records")
    model_b_terms = coefficients.loc[
        coefficients["model_id"].eq("model_b_primary")
        & coefficients["is_focus_term"]
    ].to_dict("records")
    model_c_terms = coefficients.loc[
        coefficients["model_id"].eq("model_c_primary")
        & coefficients["is_focus_term"]
    ].to_dict("records")
    national_term = _coefficient_record(
        coefficients,
        model_id="model_a_full",
        term_contains="[T.national_day_holiday]",
    )
    mid_autumn_term = _coefficient_record(
        coefficients,
        model_id="model_a_full",
        term_contains="[T.mid_autumn_holiday]",
    )
    weekend_term = _coefficient_record(
        coefficients,
        model_id="model_a_full",
        term_contains="is_weekend_numeric",
    )
    star_term = _coefficient_record(
        coefficients,
        model_id="model_b_primary",
        term_contains="star_level_order",
    )
    rating_term = _coefficient_record(
        coefficients,
        model_id="model_b_primary",
        term_contains="amap_rating",
    )
    attraction_distance_term = _coefficient_record(
        coefficients,
        model_id="model_b_primary",
        term_contains="log1p_attraction_distance",
    )
    metro_distance_term = _coefficient_record(
        coefficients,
        model_id="model_b_primary",
        term_contains="log1p_nearest_metro_distance",
    )
    metro_count_term = _coefficient_record(
        coefficients,
        model_id="model_b_primary",
        term_contains="metro_station_count_1km",
    )
    metro_count_sensitivity = _coefficient_record(
        coefficients,
        model_id="model_b_primary_without_price_outliers",
        term_contains="metro_station_count_1km",
    )
    significant_visibility_terms = [
        record
        for record in model_c_terms
        if float(record["p_value"]) < 0.05
    ]
    date_effects = {
        "national_day_pct": _log_coefficient_effect_pct(national_term),
        "mid_autumn_pct": _log_coefficient_effect_pct(mid_autumn_term),
        "weekend_pct": _log_coefficient_effect_pct(weekend_term),
    }
    hotel_effects = {
        "star_level_one_step_pct": _log_coefficient_effect_pct(star_term),
        "amap_rating_0_1_point_pct": _log_coefficient_effect_pct(
            rating_term,
            increment=0.1,
        ),
        "metro_station_one_more_pct": _log_coefficient_effect_pct(
            metro_count_term
        ),
    }

    findings = {
        "analysis_version": config["analysis_version"],
        "analysis_as_of": config["analysis_as_of"],
        "source_scope": {
            "formal_observations": int(len(panel)),
            "hotels": int(panel["flyai_shid"].nunique()),
            "attractions": int(panel["attraction_id"].nunique()),
            "checkin_dates": int(panel["checkin_date"].nunique()),
            "query_blocks": int(
                panel["reference_query_block"].nunique()
            ),
            "primary_spatial_hotels": int(
                _to_bool(hotel_profile["sample_primary_spatial"]).sum()
            ),
            "design": "单轮多策略未来入住日期截面",
        },
        "research_questions": [
            {
                "number": 1,
                "question": config["research_questions"][0],
                "result": (
                    f"{highest_attraction['attraction_name']}样本展示价中位数最高"
                    f"（{highest_attraction['median_price']:.0f}元），"
                    f"{lowest_attraction['attraction_name']}最低"
                    f"（{lowest_attraction['median_price']:.0f}元）。"
                ),
                "evidence": {
                    "highest": highest_attraction,
                    "lowest": lowest_attraction,
                },
                "boundary": "景区样本酒店构成不同，属于分布比较，不是景区因果效应。",
            },
            {
                "number": 2,
                "question": config["research_questions"][1],
                "result": (
                    f"{highest_date_group['analysis_group_label']}相对酒店近期基准的"
                    f"中位溢价最高（{highest_date_group['median_premium_pct']:.1f}%）；"
                    "同一酒店—景区内部比较中，国庆约高"
                    f"{date_effects['national_day_pct']:.1f}%，中秋约高"
                    f"{date_effects['mid_autumn_pct']:.1f}%；周末约低"
                    f"{abs(date_effects['weekend_pct']):.1f}%。"
                ),
                "evidence": {
                    "highest": highest_date_group,
                    "lowest": lowest_date_group,
                    "fixed_effect_estimated_percent_changes": date_effects,
                    "model_a_focus_terms": model_a_terms,
                },
                "boundary": (
                    "同一酒店—景区固定效应控制不随日期变化的样本构成；"
                    "仍是单轮未来入住日截面，不是连续爬取形成的动态调价历史。"
                ),
            },
            {
                "number": 3,
                "question": config["research_questions"][2],
                "result": (
                    "控制景区和查询块后，星级序位每提高一级与典型价格约高"
                    f"{hotel_effects['star_level_one_step_pct']:.1f}%相关，"
                    "高德评分每提高0.1分与价格约高"
                    f"{hotel_effects['amap_rating_0_1_point_pct']:.1f}%相关；"
                    "酒店类型和商圈只作分组描述，商圈覆盖率与类别样本不足以稳定建模。"
                ),
                "evidence": {
                    "rating_price_spearman": rating_price,
                    "model_derived_percent_changes": hotel_effects,
                    "star_level_summary": star_rows.to_dict("records"),
                    "hotel_type_summary": type_rows.to_dict("records"),
                    "model_b_focus_terms": model_b_terms,
                },
                "boundary": "酒店属性样本量约为酒店数，不能把3611条日期观测视为独立酒店。",
            },
            {
                "number": 4,
                "question": config["research_questions"][3],
                "result": (
                    "多变量价格模型中，景点距离和最近地铁距离没有稳定关联；"
                    "1公里内每多一个地铁站与价格约高"
                    f"{hotel_effects['metro_station_one_more_pct']:.1f}%相关，"
                    "但剔除价格异常值后p值为"
                    f"{float(metro_count_sensitivity['p_value']):.3f}，属于边界证据。"
                    f"可见性模型的5个关注变量中有{len(significant_visibility_terms)}个"
                    "达到5%显著性阈值，不能据此声称交通或价格决定Top 10出现率。"
                ),
                "evidence": {
                    "distance_price_spearman": distance_price,
                    "metro_price_spearman": metro_price,
                    "distance_visibility_spearman": distance_visibility,
                    "model_b_focus_terms": model_b_terms,
                    "model_c_focus_terms": model_c_terms,
                    "model_b_spatial_terms": {
                        "attraction_distance": attraction_distance_term,
                        "metro_distance": metro_distance_term,
                        "metro_station_count": metro_count_term,
                        "metro_station_count_without_price_outliers": (
                            metro_count_sensitivity
                        ),
                    },
                    "significant_visibility_focus_term_count": len(
                        significant_visibility_terms
                    ),
                },
                "boundary": (
                    "距离为GCJ-02直线距离，所有系数仅作相关性解释；"
                    "可见性样本不含从未出现的酒店，存在选择偏差。"
                ),
            },
            {
                "number": 5,
                "question": config["research_questions"][4],
                "result": (
                    "两个查询块均完成252个场景，但酒店集合无交集；"
                    "评分排序块返回更多酒店且样本价格更高，只能解释为采样结构差异。"
                ),
                "evidence": {
                    "blocks": block_records,
                    "hotel_overlap": int(
                        blocks[
                            "hotel_overlap_with_other_blocks"
                        ].max()
                    ),
                },
                "boundary": "排序块与酒店身份完全混杂，不能估计排序方式的因果效果。",
            },
        ],
        "model_status": fits.to_dict("records"),
        "required_caveats": [
            "展示价不是结算价或最终支付价。",
            "未进入Top 10不能解释为售罄。",
            "两个查询块酒店集合无交集，块间比较不具有因果含义。",
            "高德空间变量只用于相关性分析。",
            "周边住宿、餐饮和便利店数量对不完整记录是返回下界。",
            "搜索可见性样本只包含至少出现过一次的酒店，存在选择偏差。",
        ],
    }
    _atomic_write_json(findings, ANALYSIS_DIR / FINDINGS_JSON_FILE)
    _atomic_write_text(
        _findings_markdown(findings),
        ANALYSIS_DIR / FINDINGS_MD_FILE,
    )
    return findings


def _findings_markdown(findings: dict[str, Any]) -> str:
    lines = [
        "# 阶段A、B、C研究结果",
        "",
        f"- 分析版本：`{findings['analysis_version']}`",
        f"- 数据截至：{findings['analysis_as_of']}",
        "- 设计：单轮多策略未来入住日期截面",
        "",
        "## 五项最终研究问题",
        "",
    ]
    for item in findings["research_questions"]:
        lines.extend(
            [
                f"### {item['number']}. {item['question']}",
                "",
                item["result"],
                "",
                f"解释边界：{item['boundary']}",
                "",
            ]
        )
    lines.extend(["## 必须保留的局限", ""])
    lines.extend(
        f"- {caveat}" for caveat in findings["required_caveats"]
    )
    lines.extend(
        [
            "",
            "## 图表范围",
            "",
            "本阶段只生成9个核心验证图。是否进入后续网页由"
            "`chart_catalog.csv`的`frontend_decision`字段控制；"
            "关系图须结合模型与选择偏差判断，不机械纳入前端。",
            "",
        ]
    )
    return "\n".join(lines)


def run_research_analysis(
    *,
    stage: str = "all",
) -> dict[str, Any]:
    if stage not in {"all", "prepare", "eda", "price-models", "visibility"}:
        raise ValueError(f"不支持的分析阶段：{stage}")
    config = load_analysis_config()
    result: dict[str, Any] = {
        "analysis_version": config["analysis_version"],
        "stage": stage,
    }

    if stage in {"all", "prepare"}:
        result["stage_a"] = prepare_analysis_data(config)
    elif not (ANALYSIS_DIR / HOTEL_DATE_PANEL_FILE).exists():
        result["stage_a"] = prepare_analysis_data(config)

    if stage in {"all", "eda"}:
        result["stage_b"] = build_quality_and_eda_outputs(config)
        from .research_charts import build_core_figures

        result["figures"] = build_core_figures(config)
    elif not (ANALYSIS_DIR / ATTRACTION_SUMMARY_FILE).exists():
        result["stage_b"] = build_quality_and_eda_outputs(config)

    if stage == "price-models":
        result["stage_c"] = build_models(
            config,
            include_price_models=True,
            include_visibility_models=False,
        )
    elif stage == "visibility":
        result["stage_c"] = build_models(
            config,
            include_price_models=True,
            include_visibility_models=True,
        )
    elif stage == "all":
        result["stage_c"] = build_models(config)

    if stage in {"all", "visibility"}:
        result["findings"] = build_research_findings(config)

    manifest = {
        "analysis_version": config["analysis_version"],
        "analysis_as_of": config["analysis_as_of"],
        "stage": stage,
        "result": result,
        "files": {
            str(path.relative_to(DATA_DIR)): path.stat().st_size
            for path in sorted(ANALYSIS_DIR.rglob("*"))
            if path.is_file() and path.suffix.lower() != ".log"
        },
    }
    _atomic_write_json(manifest, ANALYSIS_DIR / ANALYSIS_MANIFEST_FILE)
    result["manifest"] = str(ANALYSIS_DIR / ANALYSIS_MANIFEST_FILE)
    return result
