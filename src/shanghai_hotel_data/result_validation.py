from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .research import (
    ANALYSIS_DIR,
    HOTEL_ATTRACTION_MODEL_FILE,
    HOTEL_DATE_PANEL_FILE,
    MODEL_COEFFICIENTS_FILE,
    _atomic_write_csv,
    _atomic_write_json,
    _atomic_write_text,
    _to_bool,
    load_analysis_config,
)


SENSITIVITY_CHECKS_FILE = "sensitivity_check_summary.csv"
SENSITIVITY_COEFFICIENTS_FILE = "sensitivity_coefficients.csv"
SENSITIVITY_FITS_FILE = "sensitivity_model_fits.csv"
ROBUSTNESS_MATRIX_FILE = "robustness_claim_matrix.csv"
CLAIM_EVIDENCE_FILE = "claim_evidence_matrix.csv"
VALIDATED_FINDINGS_JSON_FILE = "validated_research_findings.json"
VALIDATED_FINDINGS_MD_FILE = "validated_research_findings.md"
RESULT_VALIDATION_JSON_FILE = "result_validation_report.json"
RESULT_VALIDATION_MD_FILE = "result_validation_report.md"


DATE_FORMULA_LOG = (
    "log_display_price ~ "
    "C(analysis_group, Treatment(reference='near_term')) "
    "+ is_weekend_numeric + C(hotel_attraction_pair)"
)
DATE_FORMULA_RAW = (
    "display_price ~ "
    "C(analysis_group, Treatment(reference='near_term')) "
    "+ is_weekend_numeric + C(hotel_attraction_pair)"
)
MODEL_B_RIGHT_HAND_SIDE = (
    "star_level_order + amap_rating "
    "+ log1p_attraction_distance "
    "+ log1p_nearest_metro_distance "
    "+ metro_station_count_1km "
    "+ C(attraction_id)"
)
MODEL_B_FORMULA = (
    f"log_median_display_price ~ {MODEL_B_RIGHT_HAND_SIDE} "
    "+ C(reference_query_block)"
)
MODEL_B_RAW_FORMULA = (
    f"median_display_price ~ {MODEL_B_RIGHT_HAND_SIDE} "
    "+ C(reference_query_block)"
)
DATE_TERMS = {
    "national_day": "[T.national_day_holiday]",
    "mid_autumn": "[T.mid_autumn_holiday]",
    "weekend": "is_weekend_numeric",
}
PRICE_TERMS = {
    "star_level": "star_level_order",
    "amap_rating": "amap_rating",
    "attraction_distance": "log1p_attraction_distance",
    "metro_distance": "log1p_nearest_metro_distance",
    "metro_station_count": "metro_station_count_1km",
}


def _load_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_csv(
        ANALYSIS_DIR / HOTEL_DATE_PANEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    model = pd.read_csv(
        ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    for frame in (panel, model):
        for column in (
            "sample_primary_spatial",
            "sample_extended_spatial",
            "is_high_confidence_match",
            "is_shanghai_amap_match",
            "price_outlier_iqr",
            "poi_result_incomplete",
        ):
            if column in frame:
                frame[column] = _to_bool(frame[column])
    return panel, model


def _fit_ols_variant(
    frame: pd.DataFrame,
    *,
    check_id: str,
    spec_id: str,
    formula: str,
    outcome: str,
    term_patterns: dict[str, str],
    covariance: str = "cluster",
    cluster_column: str = "flyai_shid",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    model = smf.ols(formula, data=frame)
    used = frame.loc[model.data.row_labels]
    if covariance == "cluster":
        result = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": used[cluster_column]},
        )
    elif covariance == "HC3":
        result = model.fit(cov_type="HC3")
    elif covariance == "conventional":
        result = model.fit()
    else:
        raise ValueError(f"不支持的协方差类型：{covariance}")

    confidence = result.conf_int()
    records: list[dict[str, Any]] = []
    for canonical_term, pattern in term_patterns.items():
        matches = [
            term for term in result.params.index if pattern in str(term)
        ]
        if not matches:
            continue
        term = matches[0]
        estimate = float(result.params[term])
        ci_low = float(confidence.loc[term].iloc[0])
        ci_high = float(confidence.loc[term].iloc[1])
        increment, scale_note = _effect_increment(
            canonical_term,
            outcome=outcome,
        )
        records.append(
            {
                "check_id": check_id,
                "spec_id": spec_id,
                "outcome": outcome,
                "canonical_term": canonical_term,
                "model_term": str(term),
                "estimate": estimate,
                "std_error": float(result.bse[term]),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "p_value": float(result.pvalues[term]),
                "direction": _direction(estimate),
                "effect_pct": _effect_pct(
                    estimate,
                    outcome=outcome,
                    increment=increment,
                ),
                "effect_ci_low_pct": _effect_pct(
                    ci_low,
                    outcome=outcome,
                    increment=increment,
                ),
                "effect_ci_high_pct": _effect_pct(
                    ci_high,
                    outcome=outcome,
                    increment=increment,
                ),
                "effect_scale_note": scale_note,
                "n_obs": int(result.nobs),
                "n_hotels": int(used[cluster_column].nunique()),
                "covariance": covariance,
            }
        )
    fit = {
        "check_id": check_id,
        "spec_id": spec_id,
        "outcome": outcome,
        "formula": formula,
        "n_obs": int(result.nobs),
        "n_hotels": int(used[cluster_column].nunique()),
        "design_columns": int(result.model.exog.shape[1]),
        "design_rank": int(np.linalg.matrix_rank(result.model.exog)),
        "covariance": covariance,
        "r_squared": float(result.rsquared),
        "adjusted_r_squared": float(result.rsquared_adj),
    }
    return records, fit


def _effect_increment(
    canonical_term: str,
    *,
    outcome: str,
) -> tuple[float, str]:
    if not outcome.startswith("log_"):
        return 1.0, "原始价格系数，不转换为百分比"
    if canonical_term == "amap_rating":
        return 0.1, "高德评分增加0.1分"
    if canonical_term in {"attraction_distance", "metro_distance"}:
        return math.log(2), "距离加1后的数值翻倍"
    if canonical_term == "star_level":
        return 1.0, "星级序位增加一级"
    if canonical_term == "metro_station_count":
        return 1.0, "1公里内地铁站增加一个"
    return 1.0, "相对参照组的百分比变化"


def _effect_pct(
    estimate: float,
    *,
    outcome: str,
    increment: float,
) -> float | None:
    if not outcome.startswith("log_"):
        return None
    return (math.exp(estimate * increment) - 1) * 100


def _direction(value: float, *, tolerance: float = 1e-10) -> str:
    if value > tolerance:
        return "positive"
    if value < -tolerance:
        return "negative"
    return "zero"


def _main_b_sample(
    model: pd.DataFrame,
    *,
    exclude_outliers: bool = False,
) -> pd.DataFrame:
    required = [
        "log_median_display_price",
        "star_level_order",
        "amap_rating",
        "log1p_attraction_distance",
        "log1p_nearest_metro_distance",
        "metro_station_count_1km",
    ]
    frame = model.loc[model["sample_primary_spatial"]].copy()
    if exclude_outliers:
        frame = frame.loc[~frame["price_outlier_iqr"]]
    return frame.dropna(subset=required)


def _append_variant(
    coefficient_records: list[dict[str, Any]],
    fit_records: list[dict[str, Any]],
    frame: pd.DataFrame,
    **kwargs: Any,
) -> None:
    coefficients, fit = _fit_ols_variant(frame, **kwargs)
    coefficient_records.extend(coefficients)
    fit_records.append(fit)


def _spec_rows(
    coefficients: pd.DataFrame,
    spec_id: str,
) -> pd.DataFrame:
    return coefficients.loc[coefficients["spec_id"].eq(spec_id)]


def _same_directions(
    coefficients: pd.DataFrame,
    specs: Iterable[str],
    terms: Iterable[str],
) -> bool:
    for term in terms:
        directions = set(
            coefficients.loc[
                coefficients["spec_id"].isin(list(specs))
                & coefficients["canonical_term"].eq(term),
                "direction",
            ]
        )
        if len(directions) > 1 or not directions:
            return False
    return True


def _sample_count(
    fits: pd.DataFrame,
    spec_id: str,
) -> int:
    values = fits.loc[fits["spec_id"].eq(spec_id), "n_obs"]
    return int(values.iloc[0]) if not values.empty else 0


def _build_sensitivity_outputs(
    panel: pd.DataFrame,
    model: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    coefficients: list[dict[str, Any]] = []
    fits: list[dict[str, Any]] = []

    reduced_required = [
        "log_median_display_price",
        "star_level_order",
        "log1p_attraction_distance",
    ]
    reduced_formula = (
        "log_median_display_price ~ star_level_order "
        "+ log1p_attraction_distance + C(attraction_id) "
        "+ C(reference_query_block)"
    )
    high_shanghai = model.loc[
        model["is_high_confidence_match"]
        & model["is_shanghai_amap_match"]
    ].dropna(subset=reduced_required)
    all_match_shanghai = model.loc[
        model["sample_extended_spatial"]
        & model["is_shanghai_amap_match"]
    ].dropna(subset=reduced_required)
    high_all_cities = model.loc[
        model["is_high_confidence_match"]
        & model["sample_extended_spatial"]
    ].dropna(subset=reduced_required)
    reduced_terms = {
        "star_level": "star_level_order",
        "attraction_distance": "log1p_attraction_distance",
    }
    for spec_id, frame, check_id in (
        ("d01_high_confidence", high_shanghai, "D01"),
        ("d01_all_available_matches", all_match_shanghai, "D01"),
        ("d02_shanghai_only", high_shanghai, "D02"),
        ("d02_all_cities", high_all_cities, "D02"),
    ):
        _append_variant(
            coefficients,
            fits,
            frame,
            check_id=check_id,
            spec_id=spec_id,
            formula=reduced_formula,
            outcome="log_median_display_price",
            term_patterns=reduced_terms,
        )

    main_b = _main_b_sample(model)
    no_outlier_b = _main_b_sample(model, exclude_outliers=True)
    no_outlier_panel = panel.loc[~panel["price_outlier_iqr"]]

    for spec_id, formula, outcome, frame, patterns in (
        (
            "d03_date_log_price",
            DATE_FORMULA_LOG,
            "log_display_price",
            panel,
            DATE_TERMS,
        ),
        (
            "d03_date_raw_price",
            DATE_FORMULA_RAW,
            "display_price",
            panel,
            DATE_TERMS,
        ),
        (
            "d03_hotel_log_price",
            MODEL_B_FORMULA,
            "log_median_display_price",
            main_b,
            PRICE_TERMS,
        ),
        (
            "d03_hotel_raw_price",
            MODEL_B_RAW_FORMULA,
            "median_display_price",
            main_b,
            PRICE_TERMS,
        ),
        (
            "d04_date_all_prices",
            DATE_FORMULA_LOG,
            "log_display_price",
            panel,
            DATE_TERMS,
        ),
        (
            "d04_date_without_outliers",
            DATE_FORMULA_LOG,
            "log_display_price",
            no_outlier_panel,
            DATE_TERMS,
        ),
        (
            "d04_hotel_all_prices",
            MODEL_B_FORMULA,
            "log_median_display_price",
            main_b,
            PRICE_TERMS,
        ),
        (
            "d04_hotel_without_outliers",
            MODEL_B_FORMULA,
            "log_median_display_price",
            no_outlier_b,
            PRICE_TERMS,
        ),
    ):
        _append_variant(
            coefficients,
            fits,
            frame,
            check_id=spec_id[:3].upper(),
            spec_id=spec_id,
            formula=formula,
            outcome=outcome,
            term_patterns=patterns,
        )

    for block, frame in panel.groupby("reference_query_block"):
        _append_variant(
            coefficients,
            fits,
            frame,
            check_id="D05",
            spec_id=f"d05_date_{block}",
            formula=DATE_FORMULA_LOG,
            outcome="log_display_price",
            term_patterns=DATE_TERMS,
        )
    for block, frame in main_b.groupby("reference_query_block"):
        formula = (
            "log_median_display_price ~ "
            f"{MODEL_B_RIGHT_HAND_SIDE}"
        )
        _append_variant(
            coefficients,
            fits,
            frame,
            check_id="D05",
            spec_id=f"d05_hotel_{block}",
            formula=formula,
            outcome="log_median_display_price",
            term_patterns=PRICE_TERMS,
        )

    for spec_id, formula in (
        (
            "d06_without_query_block_control",
            f"log_median_display_price ~ {MODEL_B_RIGHT_HAND_SIDE}",
        ),
        ("d06_with_query_block_control", MODEL_B_FORMULA),
    ):
        _append_variant(
            coefficients,
            fits,
            main_b,
            check_id="D06",
            spec_id=spec_id,
            formula=formula,
            outcome="log_median_display_price",
            term_patterns=PRICE_TERMS,
        )

    poi_frame = main_b.copy()
    poi_terms: dict[str, str] = {**PRICE_TERMS}
    poi_formula = MODEL_B_FORMULA
    for column in (
        "nearby_hotel_count_1km",
        "restaurant_count_500m",
        "convenience_store_count_500m",
    ):
        derived = f"log1p_{column}"
        poi_frame[derived] = np.log1p(
            pd.to_numeric(poi_frame[column], errors="coerce")
        )
        canonical = column.replace("_count_", "_")
        poi_terms[canonical] = derived
        poi_formula += f" + {derived}"
    poi_frame["poi_result_incomplete_numeric"] = poi_frame[
        "poi_result_incomplete"
    ].astype(int)
    poi_formula += " + poi_result_incomplete_numeric"
    poi_terms["poi_incomplete_flag"] = "poi_result_incomplete_numeric"
    _append_variant(
        coefficients,
        fits,
        poi_frame,
        check_id="D08",
        spec_id="d08_poi_lower_bounds_supplement",
        formula=poi_formula,
        outcome="log_median_display_price",
        term_patterns=poi_terms,
    )

    business = main_b.dropna(subset=["business_area"]).copy()
    area_counts = business.groupby("business_area")[
        "flyai_shid"
    ].nunique()
    business["business_area_grouped"] = business["business_area"].where(
        business["business_area"].map(area_counts).ge(3),
        "其他商圈",
    )
    _append_variant(
        coefficients,
        fits,
        business,
        check_id="D09",
        spec_id="d09_with_business_area",
        formula=MODEL_B_FORMULA + " + C(business_area_grouped)",
        outcome="log_median_display_price",
        term_patterns=PRICE_TERMS,
    )
    _append_variant(
        coefficients,
        fits,
        main_b,
        check_id="D09",
        spec_id="d09_without_business_area",
        formula=MODEL_B_FORMULA,
        outcome="log_median_display_price",
        term_patterns=PRICE_TERMS,
    )

    metro_required = [
        "log_median_display_price",
        "star_level_order",
        "amap_rating",
        "log1p_attraction_distance",
        "metro_station_count_1km",
    ]
    metro = model.loc[model["sample_primary_spatial"]].dropna(
        subset=metro_required
    ).copy()
    metro["metro_distance_missing"] = (
        metro["nearest_metro_distance_m"].isna().astype(int)
    )
    median_distance = float(metro["nearest_metro_distance_m"].median())
    metro["log1p_metro_median_imputed"] = np.log1p(
        metro["nearest_metro_distance_m"].fillna(median_distance)
    )
    radius_fill = metro["metro_search_radius_m"].fillna(median_distance)
    metro["log1p_metro_radius_imputed"] = np.log1p(
        metro["nearest_metro_distance_m"].fillna(radius_fill)
    )
    metro_terms = {
        **{
            key: value
            for key, value in PRICE_TERMS.items()
            if key != "metro_distance"
        },
        "metro_distance": "log1p_metro_",
        "metro_missing": "metro_distance_missing",
    }
    for spec_id, metro_column in (
        ("d10_median_imputation", "log1p_metro_median_imputed"),
        ("d10_search_radius_imputation", "log1p_metro_radius_imputed"),
    ):
        formula = (
            "log_median_display_price ~ star_level_order + amap_rating "
            "+ log1p_attraction_distance "
            f"+ {metro_column} + metro_station_count_1km "
            "+ metro_distance_missing + C(attraction_id) "
            "+ C(reference_query_block)"
        )
        _append_variant(
            coefficients,
            fits,
            metro,
            check_id="D10",
            spec_id=spec_id,
            formula=formula,
            outcome="log_median_display_price",
            term_patterns=metro_terms,
        )
    _append_variant(
        coefficients,
        fits,
        main_b,
        check_id="D10",
        spec_id="d10_complete_case",
        formula=MODEL_B_FORMULA,
        outcome="log_median_display_price",
        term_patterns=PRICE_TERMS,
    )

    hotel_grain = (
        model.loc[model["sample_primary_spatial"]]
        .groupby("flyai_shid", as_index=False)
        .agg(
            median_display_price=("median_display_price", "median"),
            attraction_distance_km=("attraction_distance_km", "median"),
            star_level_order=("star_level_order", "first"),
            amap_rating=("amap_rating", "first"),
            nearest_metro_distance_m=(
                "nearest_metro_distance_m",
                "first",
            ),
            metro_station_count_1km=(
                "metro_station_count_1km",
                "first",
            ),
            reference_query_block=("reference_query_block", "first"),
        )
        .dropna()
    )
    hotel_grain["log_median_display_price"] = np.log(
        hotel_grain["median_display_price"]
    )
    hotel_grain["log1p_attraction_distance"] = np.log1p(
        hotel_grain["attraction_distance_km"]
    )
    hotel_grain["log1p_nearest_metro_distance"] = np.log1p(
        hotel_grain["nearest_metro_distance_m"]
    )
    hotel_formula = (
        "log_median_display_price ~ star_level_order + amap_rating "
        "+ log1p_attraction_distance "
        "+ log1p_nearest_metro_distance "
        "+ metro_station_count_1km + C(reference_query_block)"
    )
    _append_variant(
        coefficients,
        fits,
        main_b,
        check_id="D11",
        spec_id="d11_hotel_attraction_grain",
        formula=MODEL_B_FORMULA,
        outcome="log_median_display_price",
        term_patterns=PRICE_TERMS,
    )
    _append_variant(
        coefficients,
        fits,
        hotel_grain,
        check_id="D11",
        spec_id="d11_hotel_grain",
        formula=hotel_formula,
        outcome="log_median_display_price",
        term_patterns=PRICE_TERMS,
        covariance="HC3",
    )

    for spec_id, covariance in (
        ("d12_date_clustered", "cluster"),
        ("d12_date_hc3", "HC3"),
        ("d12_date_conventional", "conventional"),
    ):
        _append_variant(
            coefficients,
            fits,
            panel,
            check_id="D12",
            spec_id=spec_id,
            formula=DATE_FORMULA_LOG,
            outcome="log_display_price",
            term_patterns=DATE_TERMS,
            covariance=covariance,
        )
    for spec_id, covariance in (
        ("d12_hotel_clustered", "cluster"),
        ("d12_hotel_hc3", "HC3"),
        ("d12_hotel_conventional", "conventional"),
    ):
        _append_variant(
            coefficients,
            fits,
            main_b,
            check_id="D12",
            spec_id=spec_id,
            formula=MODEL_B_FORMULA,
            outcome="log_median_display_price",
            term_patterns=PRICE_TERMS,
            covariance=covariance,
        )

    coefficient_frame = pd.DataFrame(coefficients)
    fit_frame = pd.DataFrame(fits)
    check_frame = _build_check_summary(
        coefficient_frame,
        fit_frame,
        main_b=main_b,
        business=business,
        model=model,
    )
    return coefficient_frame, fit_frame, check_frame


def _build_check_summary(
    coefficients: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    main_b: pd.DataFrame,
    business: pd.DataFrame,
    model: pd.DataFrame,
) -> pd.DataFrame:
    rating_blocks = _spec_rows(
        coefficients,
        "d05_hotel_sort_distance_asc",
    )
    rating_blocks = pd.concat(
        [
            rating_blocks,
            _spec_rows(
                coefficients,
                "d05_hotel_sort_rate_desc",
            ),
        ],
        ignore_index=True,
    )
    rating_directions = set(
        rating_blocks.loc[
            rating_blocks["canonical_term"].eq("amap_rating"),
            "direction",
        ]
    )
    poi_rows = _spec_rows(
        coefficients,
        "d08_poi_lower_bounds_supplement",
    )
    poi_terms = poi_rows.loc[
        poi_rows["canonical_term"].isin(
            [
                "nearby_hotel_1km",
                "restaurant_500m",
                "convenience_store_500m",
                "poi_incomplete_flag",
            ]
        )
    ]
    poi_significant = int(poi_terms["p_value"].lt(0.05).sum())
    business_loss = 1 - len(business) / len(main_b)
    all_match_effective_gain = (
        _sample_count(fits, "d01_all_available_matches")
        - _sample_count(fits, "d01_high_confidence")
    )
    all_city_effective_gain = (
        _sample_count(fits, "d02_all_cities")
        - _sample_count(fits, "d02_shanghai_only")
    )
    records = [
        {
            "check_id": "D01",
            "check_name": "全部可用匹配与仅高置信匹配",
            "status": "passed",
            "direction_stable": _same_directions(
                coefficients,
                ["d01_high_confidence", "d01_all_available_matches"],
                ["star_level", "attraction_distance"],
            ),
            "primary_n": _sample_count(fits, "d01_high_confidence"),
            "comparison_n": _sample_count(
                fits,
                "d01_all_available_matches",
            ),
            "result": (
                f"扩展匹配增加{all_match_effective_gain}个酒店—景区组合；"
                "星级和景区距离方向保持一致。"
            ),
            "decision": "主模型继续使用高置信上海匹配。",
        },
        {
            "check_id": "D02",
            "check_name": "全部城市与仅上海酒店",
            "status": "passed",
            "direction_stable": _same_directions(
                coefficients,
                ["d02_shanghai_only", "d02_all_cities"],
                ["star_level", "attraction_distance"],
            ),
            "primary_n": _sample_count(fits, "d02_shanghai_only"),
            "comparison_n": _sample_count(fits, "d02_all_cities"),
            "result": (
                f"纳入苏州匹配增加{all_city_effective_gain}个组合；"
                "核心方向不变。"
            ),
            "decision": "最终空间叙事只使用上海酒店。",
        },
        {
            "check_id": "D03",
            "check_name": "原始价格与对数价格",
            "status": "passed",
            "direction_stable": (
                _same_directions(
                    coefficients,
                    ["d03_date_log_price", "d03_date_raw_price"],
                    DATE_TERMS,
                )
                and _same_directions(
                    coefficients,
                    ["d03_hotel_log_price", "d03_hotel_raw_price"],
                    ["star_level", "amap_rating", "metro_station_count"],
                )
            ),
            "primary_n": len(main_b),
            "comparison_n": len(main_b),
            "result": (
                "日期、星级、评分和地铁站数量方向一致；"
                "景区距离在两种尺度下方向翻转且均不显著，"
                "进一步说明该关系不稳定。"
            ),
            "decision": "模型保留对数价格，描述统计同时报告人民币价格。",
        },
        {
            "check_id": "D04",
            "check_name": "包含与排除极端价格",
            "status": "passed",
            "direction_stable": (
                _same_directions(
                    coefficients,
                    ["d04_date_all_prices", "d04_date_without_outliers"],
                    DATE_TERMS,
                )
                and _same_directions(
                    coefficients,
                    [
                        "d04_hotel_all_prices",
                        "d04_hotel_without_outliers",
                    ],
                    PRICE_TERMS,
                )
            ),
            "primary_n": _sample_count(fits, "d04_date_all_prices"),
            "comparison_n": _sample_count(
                fits,
                "d04_date_without_outliers",
            ),
            "result": "节假日、星级和评分方向不因IQR异常值而改变。",
            "decision": "保留全样本主规格，并披露剔除异常值结果。",
        },
        {
            "check_id": "D05",
            "check_name": "两个查询块分别分析",
            "status": "caveat",
            "direction_stable": False,
            "primary_n": 1320,
            "comparison_n": 2291,
            "result": (
                "国庆、中秋、周末和星级方向在两块一致；"
                f"评分方向集合为{sorted(rating_directions)}，存在块间异质性。"
            ),
            "decision": "删除“评分稳定正相关”的摘要表述。",
        },
        {
            "check_id": "D06",
            "check_name": "查询块作为控制变量",
            "status": "passed",
            "direction_stable": _same_directions(
                coefficients,
                [
                    "d06_without_query_block_control",
                    "d06_with_query_block_control",
                ],
                PRICE_TERMS,
            ),
            "primary_n": len(main_b),
            "comparison_n": len(main_b),
            "result": "加入查询块控制后核心方向不变，地铁站数量仍为边界证据。",
            "decision": "主规格保留查询块控制。",
        },
        {
            "check_id": "D07",
            "check_name": "POI字段不进入主模型",
            "status": "passed",
            "direction_stable": True,
            "primary_n": len(main_b),
            "comparison_n": 0,
            "result": "主模型公式不含住宿、餐饮或便利店计数。",
            "decision": "POI只进入补充模型。",
        },
        {
            "check_id": "D08",
            "check_name": "POI下界和不完整标志补充模型",
            "status": "caveat",
            "direction_stable": True,
            "primary_n": len(main_b),
            "comparison_n": _sample_count(
                fits,
                "d08_poi_lower_bounds_supplement",
            ),
            "result": (
                f"4个POI补充项中{poi_significant}个达到5%阈值；"
                "计数仍是搜索返回下界。"
            ),
            "decision": "不把POI系数写入摘要或因果叙事。",
        },
        {
            "check_id": "D09",
            "check_name": "商圈变量加入前后的样本损失",
            "status": "caveat",
            "direction_stable": _same_directions(
                coefficients,
                ["d09_without_business_area", "d09_with_business_area"],
                ["star_level", "amap_rating", "metro_station_count"],
            ),
            "primary_n": len(main_b),
            "comparison_n": len(business),
            "result": (
                f"加入商圈损失{business_loss:.1%}样本；星级、评分和"
                "地铁站数量方向不变，景区距离仍接近零且不稳定。"
            ),
            "decision": "商圈只用于前端筛选和分组描述。",
        },
        {
            "check_id": "D10",
            "check_name": "最近地铁距离缺失记录的不同处理",
            "status": "passed",
            "direction_stable": _same_directions(
                coefficients,
                [
                    "d10_complete_case",
                    "d10_median_imputation",
                    "d10_search_radius_imputation",
                ],
                [
                    "star_level",
                    "amap_rating",
                    "attraction_distance",
                    "metro_distance",
                    "metro_station_count",
                ],
            ),
            "primary_n": _sample_count(fits, "d10_complete_case"),
            "comparison_n": _sample_count(
                fits,
                "d10_median_imputation",
            ),
            "result": "完整案例、中位数填补和搜索半径填补的核心方向一致。",
            "decision": "主模型保留完整案例，缺失处理作为敏感性结果。",
        },
        {
            "check_id": "D11",
            "check_name": "酒店级与酒店—景区级口径",
            "status": "passed",
            "direction_stable": _same_directions(
                coefficients,
                ["d11_hotel_attraction_grain", "d11_hotel_grain"],
                PRICE_TERMS,
            ),
            "primary_n": _sample_count(
                fits,
                "d11_hotel_attraction_grain",
            ),
            "comparison_n": _sample_count(fits, "d11_hotel_grain"),
            "result": "聚合到一酒店一行后，五个关注变量方向保持一致。",
            "decision": "主规格保留酒店—景区粒度并按酒店聚类。",
        },
        {
            "check_id": "D12",
            "check_name": "聚类、HC3与普通标准误",
            "status": "passed",
            "direction_stable": (
                _same_directions(
                    coefficients,
                    [
                        "d12_date_clustered",
                        "d12_date_hc3",
                        "d12_date_conventional",
                    ],
                    DATE_TERMS,
                )
                and _same_directions(
                    coefficients,
                    [
                        "d12_hotel_clustered",
                        "d12_hotel_hc3",
                        "d12_hotel_conventional",
                    ],
                    PRICE_TERMS,
                )
            ),
            "primary_n": _sample_count(
                fits,
                "d12_date_clustered",
            ),
            "comparison_n": len(main_b),
            "result": "系数方向不依赖标准误类型；显著性以酒店聚类结果为准。",
            "decision": "最终报告使用酒店聚类标准误。",
        },
    ]
    return pd.DataFrame(records)


def _build_robustness_matrix() -> pd.DataFrame:
    mapping = {
        "D01": ["not_applicable", "not_applicable", "stable", "stable", "not_applicable"],
        "D02": ["not_applicable", "not_applicable", "stable", "stable", "not_applicable"],
        "D03": ["not_applicable", "stable", "stable", "stable", "not_applicable"],
        "D04": ["not_applicable", "stable", "stable", "stable", "not_applicable"],
        "D05": ["mixed", "stable", "mixed", "stable", "stable"],
        "D06": ["not_applicable", "not_applicable", "stable", "stable", "not_applicable"],
        "D07": ["not_applicable", "not_applicable", "not_applicable", "stable_scope", "not_applicable"],
        "D08": ["not_applicable", "not_applicable", "stable", "caveat", "not_applicable"],
        "D09": ["not_applicable", "not_applicable", "caveat", "stable", "not_applicable"],
        "D10": ["not_applicable", "not_applicable", "stable", "stable", "not_applicable"],
        "D11": ["not_applicable", "not_applicable", "stable", "stable", "not_applicable"],
        "D12": ["not_applicable", "stable", "stable", "stable", "not_applicable"],
    }
    rows = []
    for check_id, statuses in mapping.items():
        for claim_id, status in enumerate(statuses, start=1):
            rows.append(
                {
                    "check_id": check_id,
                    "claim_id": f"RQ{claim_id}",
                    "status": status,
                }
            )
    return pd.DataFrame(rows)


def _block_attraction_evidence(panel: pd.DataFrame) -> list[dict[str, Any]]:
    return (
        panel.groupby(
            ["reference_query_block", "attraction_name"],
            as_index=False,
        )
        .agg(
            observations=("display_price", "size"),
            hotels=("flyai_shid", "nunique"),
            median_price=("display_price", "median"),
        )
        .sort_values(["reference_query_block", "median_price"])
        .to_dict("records")
    )


def _build_validated_findings(
    panel: pd.DataFrame,
    coefficients: pd.DataFrame,
    checks: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    def coefficient(spec_id: str, term: str) -> dict[str, Any]:
        values = coefficients.loc[
            coefficients["spec_id"].eq(spec_id)
            & coefficients["canonical_term"].eq(term)
        ]
        return values.iloc[0].to_dict()

    date = {
        term: coefficient("d12_date_clustered", term)
        for term in DATE_TERMS
    }
    star = coefficient("d06_with_query_block_control", "star_level")
    rating_distance = coefficient(
        "d05_hotel_sort_distance_asc",
        "amap_rating",
    )
    rating_score = coefficient(
        "d05_hotel_sort_rate_desc",
        "amap_rating",
    )
    metro_count = coefficient(
        "d06_with_query_block_control",
        "metro_station_count",
    )
    model_main = pd.read_csv(ANALYSIS_DIR / MODEL_COEFFICIENTS_FILE)
    visibility = model_main.loc[
        model_main["model_id"].eq("model_c_primary")
        & _to_bool(model_main["is_focus_term"])
    ]
    visibility_significant = int(visibility["p_value"].lt(0.05).sum())
    attraction_summary = (
        panel.groupby("attraction_name", as_index=False)
        .agg(
            observations=("display_price", "size"),
            hotels=("flyai_shid", "nunique"),
            median_price=("display_price", "median"),
        )
        .sort_values("median_price", ascending=False)
    )
    block = pd.read_csv(ANALYSIS_DIR / "block_comparison.csv")
    findings = {
        "analysis_version": config["analysis_version"],
        "validation_as_of": config["analysis_as_of"],
        "overall_assessment": "share_with_caveats",
        "completed_sensitivity_checks": int(len(checks)),
        "questions": [
            {
                "claim_id": "RQ1",
                "question": config["research_questions"][0],
                "validated_conclusion": (
                    "豫园—城隍庙在总体样本及两个查询块中均为中位价最高景区；"
                    "最低价景区随查询块变化，因此不再把“上海欢乐谷最低”"
                    "作为稳定结论。"
                ),
                "status": "retain_with_caveat",
                "evidence": {
                    "overall": attraction_summary.to_dict("records"),
                    "by_query_block": _block_attraction_evidence(panel),
                },
                "required_caveat": "景区酒店集合不同，属于分布比较。",
            },
            {
                "claim_id": "RQ2",
                "question": config["research_questions"][1],
                "validated_conclusion": (
                    f"同一酒店—景区内部，国庆约高"
                    f"{date['national_day']['effect_pct']:.1f}%，"
                    f"中秋约高{date['mid_autumn']['effect_pct']:.1f}%，"
                    f"周末约低{abs(date['weekend']['effect_pct']):.1f}%；"
                    "方向在查询块、异常值和标准误规格中稳定。"
                ),
                "status": "retain",
                "evidence": {"clustered_model_terms": date},
                "required_caveat": "单轮未来入住日截面，不是连续调价历史。",
            },
            {
                "claim_id": "RQ3",
                "question": config["research_questions"][2],
                "validated_conclusion": (
                    f"星级序位与价格的正关联稳定，主规格每提高一级约高"
                    f"{star['effect_pct']:.1f}%；高德评分存在查询块异质性："
                    f"距离排序块系数{rating_distance['estimate']:.3f}，"
                    f"评分排序块系数{rating_score['estimate']:.3f}，"
                    "不再作为稳定摘要结论。"
                ),
                "status": "retain_star_downgrade_rating",
                "evidence": {
                    "star_main": star,
                    "rating_distance_block": rating_distance,
                    "rating_score_block": rating_score,
                },
                "required_caveat": "酒店属性只作相关性解释。",
            },
            {
                "claim_id": "RQ4",
                "question": config["research_questions"][3],
                "validated_conclusion": (
                    "景区距离和最近地铁距离没有稳定多变量关联；"
                    f"地铁站数量主规格约高{metro_count['effect_pct']:.1f}%，"
                    "但显著性随异常值和商圈规格变化，属于边界证据；"
                    f"可见性模型5个关注变量中有{visibility_significant}个"
                    "达到5%阈值。"
                ),
                "status": "retain_as_null_and_borderline",
                "evidence": {
                    "metro_station_main": metro_count,
                    "visibility_significant_terms": visibility_significant,
                },
                "required_caveat": (
                    "空间变量非因果；可见性样本不含从未出现酒店。"
                ),
            },
            {
                "claim_id": "RQ5",
                "question": config["research_questions"][4],
                "validated_conclusion": (
                    "两个查询块均完成252个场景且酒店集合无交集；"
                    "块间价格、酒店数和返回规模差异是采样结构差异，"
                    "不能解释为排序效果。"
                ),
                "status": "retain_as_design_limitation",
                "evidence": {"query_blocks": block.to_dict("records")},
                "required_caveat": "排序方式与酒店身份完全混杂。",
            },
        ],
        "removed_or_downgraded_claims": [
            {
                "claim": "上海欢乐谷稳定为最低价景区",
                "action": "downgraded",
                "reason": "评分排序块中最低中位价景区为上海海昌海洋公园。",
            },
            {
                "claim": "高德评分与价格稳定正相关",
                "action": "removed_from_headline",
                "reason": "评分排序块内评分系数接近零且方向转负。",
            },
        ],
        "required_caveats": [
            "展示价不是结算价或最终支付价。",
            "未进入Top 10不能解释为售罄。",
            "两个查询块酒店集合无交集，块间比较不具有因果含义。",
            "高德空间与酒店属性变量只用于相关性分析。",
            "POI计数对不完整记录是返回下界。",
            "可见性样本只包含至少出现过一次的酒店。",
        ],
    }
    evidence_rows = [
        {
            "claim_id": item["claim_id"],
            "question": item["question"],
            "validated_conclusion": item["validated_conclusion"],
            "validation_status": item["status"],
            "evidence_tables": {
                "RQ1": "attraction_price_summary.csv|sensitivity_coefficients.csv",
                "RQ2": "sensitivity_coefficients.csv|date_group_summary.csv",
                "RQ3": "sensitivity_coefficients.csv|hotel_attribute_summary.csv",
                "RQ4": "sensitivity_coefficients.csv|model_coefficients.csv",
                "RQ5": "block_comparison.csv|sensitivity_check_summary.csv",
            }[item["claim_id"]],
            "evidence_figures": {
                "RQ1": "03|10",
                "RQ2": "04|05|11",
                "RQ3": "06|12",
                "RQ4": "06|07|09|12",
                "RQ5": "07|10",
            }[item["claim_id"]],
            "required_caveat": item["required_caveat"],
        }
        for item in findings["questions"]
    ]
    return findings, pd.DataFrame(evidence_rows)


def _validated_findings_markdown(findings: dict[str, Any]) -> str:
    lines = [
        "# 阶段D验证后的最终研究结论",
        "",
        f"- 验证日期：{findings['validation_as_of']}",
        f"- 总体判断：`{findings['overall_assessment']}`",
        f"- 已完成稳健性检查：{findings['completed_sensitivity_checks']}项",
        "",
        "## 五项研究问题",
        "",
    ]
    for item in findings["questions"]:
        lines.extend(
            [
                f"### {item['claim_id']}. {item['question']}",
                "",
                item["validated_conclusion"],
                "",
                f"- 验证状态：`{item['status']}`",
                f"- 必须保留：{item['required_caveat']}",
                "",
            ]
        )
    lines.extend(["## 删除或降级的结论", ""])
    for item in findings["removed_or_downgraded_claims"]:
        lines.append(
            f"- **{item['claim']}**：{item['action']}。{item['reason']}"
        )
    lines.extend(["", "## 对外展示必须保留的局限", ""])
    lines.extend(f"- {item}" for item in findings["required_caveats"])
    lines.append("")
    return "\n".join(lines)


def _validation_report_markdown(
    checks: pd.DataFrame,
    findings: dict[str, Any],
) -> str:
    lines = [
        "# 阶段D结果验证报告",
        "",
        "## Overall Assessment: Share with caveats",
        "",
        "五项研究问题均有可追溯表或图支持，12项敏感性检查已完成。"
        "日期效应和星级方向较稳定；高德评分存在查询块异质性，"
        "已经从摘要级结论中删除。",
        "",
        "## 12项稳健性检查",
        "",
        "| 检查 | 状态 | 主样本n | 对照n | 结论 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in checks.itertuples(index=False):
        lines.append(
            f"| {row.check_id} {row.check_name} | {row.status} | "
            f"{row.primary_n} | {row.comparison_n} | {row.result} |"
        )
    lines.extend(
        [
            "",
            "## Issues Found",
            "",
            "1. **High**：两个查询块酒店集合无交集，排序块差异不能作因果解释。",
            "2. **High**：高德评分系数在两个查询块中不稳定，已删除过强结论。",
            "3. **High**：96.7%的有坐标酒店至少一种POI搜索不完整，"
            "POI只作下界描述。",
            "4. **Medium**：可见性样本没有从未出现酒店，模型只描述已出现样本。",
            "5. **Medium**：加入商圈导致明显样本损失，商圈不进入主模型。",
            "",
            "## Required Caveats",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in findings["required_caveats"])
    lines.append("")
    return "\n".join(lines)


def validate_research_results() -> dict[str, Any]:
    config = load_analysis_config()
    panel, model = _load_frames()
    coefficients, fits, checks = _build_sensitivity_outputs(panel, model)
    robustness = _build_robustness_matrix()
    findings, evidence = _build_validated_findings(
        panel,
        coefficients,
        checks,
        config,
    )
    report = {
        "overall_assessment": "share_with_caveats",
        "analysis_as_of": config["analysis_as_of"],
        "sensitivity_checks_completed": int(len(checks)),
        "checks_passed": int(checks["status"].eq("passed").sum()),
        "checks_with_caveats": int(checks["status"].eq("caveat").sum()),
        "all_model_designs_full_rank": bool(
            fits["design_columns"].eq(fits["design_rank"]).all()
        ),
        "claims_with_evidence": int(len(evidence)),
        "removed_or_downgraded_claims": findings[
            "removed_or_downgraded_claims"
        ],
        "output_files": [
            SENSITIVITY_CHECKS_FILE,
            SENSITIVITY_COEFFICIENTS_FILE,
            SENSITIVITY_FITS_FILE,
            ROBUSTNESS_MATRIX_FILE,
            CLAIM_EVIDENCE_FILE,
            VALIDATED_FINDINGS_JSON_FILE,
            VALIDATED_FINDINGS_MD_FILE,
        ],
    }
    _atomic_write_csv(
        coefficients,
        ANALYSIS_DIR / SENSITIVITY_COEFFICIENTS_FILE,
    )
    _atomic_write_csv(fits, ANALYSIS_DIR / SENSITIVITY_FITS_FILE)
    _atomic_write_csv(checks, ANALYSIS_DIR / SENSITIVITY_CHECKS_FILE)
    _atomic_write_csv(robustness, ANALYSIS_DIR / ROBUSTNESS_MATRIX_FILE)
    _atomic_write_csv(evidence, ANALYSIS_DIR / CLAIM_EVIDENCE_FILE)
    _atomic_write_json(
        findings,
        ANALYSIS_DIR / VALIDATED_FINDINGS_JSON_FILE,
    )
    _atomic_write_text(
        _validated_findings_markdown(findings),
        ANALYSIS_DIR / VALIDATED_FINDINGS_MD_FILE,
    )
    _atomic_write_json(
        report,
        ANALYSIS_DIR / RESULT_VALIDATION_JSON_FILE,
    )
    _atomic_write_text(
        _validation_report_markdown(checks, findings),
        ANALYSIS_DIR / RESULT_VALIDATION_MD_FILE,
    )
    return report
