from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from .price_pipeline import load_target_dates
from .settings import DATA_DIR


HOTEL_PRICE_SUMMARY_FILE = "hotel_price_summary.csv"
HOTEL_VISIBILITY_SUMMARY_FILE = "hotel_attraction_visibility_summary.csv"


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)


def build_hotel_price_summary(
    observations: pd.DataFrame,
    hotels: pd.DataFrame,
) -> pd.DataFrame:
    if observations.empty:
        return hotels.copy()
    frame = observations.copy()
    frame["display_price"] = pd.to_numeric(
        frame["display_price"], errors="coerce"
    )
    records: list[dict[str, Any]] = []
    for shid, group in frame.groupby("flyai_shid", sort=True):
        prices = group["display_price"].dropna().loc[lambda value: value.gt(0)]
        mean = float(prices.mean()) if len(prices) else None
        standard_deviation = (
            float(prices.std(ddof=1)) if len(prices) > 1 else 0.0
        )
        records.append(
            {
                "flyai_shid": str(shid),
                "sampling_query_block": "|".join(
                    group["reference_query_block"]
                    .dropna()
                    .astype(str)
                    .drop_duplicates()
                    .tolist()
                ),
                "observation_count": len(group),
                "priced_observation_count": len(prices),
                "attraction_count": group["attraction_id"].nunique(),
                "appeared_checkin_dates": group["checkin_date"].nunique(),
                "unique_price_points": prices.nunique(),
                "minimum_display_price": (
                    float(prices.min()) if len(prices) else None
                ),
                "median_display_price": (
                    float(prices.median()) if len(prices) else None
                ),
                "mean_display_price": mean,
                "maximum_display_price": (
                    float(prices.max()) if len(prices) else None
                ),
                "price_range": (
                    float(prices.max() - prices.min())
                    if len(prices)
                    else None
                ),
                "price_standard_deviation": standard_deviation,
                "price_cv": (
                    standard_deviation / mean
                    if mean is not None and mean > 0
                    else None
                ),
            }
        )
    summary = pd.DataFrame(records)
    hotel_entities = hotels.copy()
    hotel_entities["flyai_shid"] = hotel_entities["flyai_shid"].astype(str)
    if hotel_entities["flyai_shid"].duplicated().any():
        raise RuntimeError("hotels.csv 的 flyai_shid 不唯一，无法生成酒店汇总")
    return hotel_entities.merge(
        summary,
        on="flyai_shid",
        how="left",
        validate="one_to_one",
    )


def build_hotel_attraction_visibility_summary(
    observations: pd.DataFrame,
    hotels: pd.DataFrame,
    *,
    planned_checkin_dates: int,
) -> pd.DataFrame:
    group_columns = [
        "flyai_shid",
        "attraction_id",
        "attraction_name",
        "reference_query_block",
        "reference_query_sort",
    ]
    if observations.empty:
        return pd.DataFrame(columns=group_columns)
    frame = observations.copy()
    frame["reference_search_rank"] = pd.to_numeric(
        frame["reference_search_rank"], errors="coerce"
    )
    frame["display_price"] = pd.to_numeric(
        frame["display_price"], errors="coerce"
    )
    records: list[dict[str, Any]] = []
    for key, group in frame.groupby(group_columns, dropna=False, sort=True):
        ranks = group["reference_search_rank"].dropna()
        appeared_dates = group["checkin_date"].nunique()
        records.append(
            {
                **dict(zip(group_columns, key, strict=True)),
                "planned_checkin_dates": planned_checkin_dates,
                "appeared_checkin_dates": appeared_dates,
                "appearance_rate": (
                    appeared_dates / planned_checkin_dates
                    if planned_checkin_dates
                    else None
                ),
                "observation_count": len(group),
                "median_rank": (
                    float(ranks.median()) if len(ranks) else None
                ),
                "rank_volatility": (
                    float(ranks.std(ddof=1)) if len(ranks) > 1 else 0.0
                ),
                "top3_appearance_count": int(ranks.le(3).sum()),
                "top3_rate_when_visible": (
                    float(ranks.le(3).mean()) if len(ranks) else None
                ),
                "minimum_display_price": float(
                    group["display_price"].min()
                ),
                "median_display_price": float(
                    group["display_price"].median()
                ),
                "maximum_display_price": float(
                    group["display_price"].max()
                ),
                "attraction_distance_km": (
                    float(
                        pd.to_numeric(
                            group.get("attraction_distance_km"),
                            errors="coerce",
                        ).median()
                    )
                    if "attraction_distance_km" in group
                    and pd.to_numeric(
                        group["attraction_distance_km"], errors="coerce"
                    ).notna().any()
                    else None
                ),
            }
        )
    summary = pd.DataFrame(records)
    entity_columns = [
        column
        for column in (
            "flyai_shid",
            "hotel_name",
            "star_level",
            "amap_rating",
            "business_area",
            "hotel_typecode",
            "nearest_metro_distance_m",
            "metro_station_count_1km",
            "nearby_hotel_count_1km",
            "nearby_hotel_count_1km_truncated",
            "restaurant_count_500m",
            "restaurant_count_500m_truncated",
            "convenience_store_count_500m",
            "convenience_store_count_500m_truncated",
        )
        if column in hotels
    ]
    entities = hotels[entity_columns].copy()
    entities["flyai_shid"] = entities["flyai_shid"].astype(str)
    if entities["flyai_shid"].duplicated().any():
        raise RuntimeError("hotels.csv 的 flyai_shid 不唯一，无法生成可见性汇总")
    summary["flyai_shid"] = summary["flyai_shid"].astype(str)
    return summary.merge(
        entities,
        on="flyai_shid",
        how="left",
        validate="many_to_one",
    )


def build_analysis_views() -> dict[str, Any]:
    processed = DATA_DIR / "processed"
    hotels_path = processed / "hotels.csv"
    observations_path = processed / "search_observations.csv"
    if not hotels_path.exists() or not observations_path.exists():
        raise FileNotFoundError(
            "缺少 hotels.csv 或 search_observations.csv，请先运行 clean"
        )
    hotels = pd.read_csv(hotels_path, dtype={"flyai_shid": "string"})
    observations = pd.read_csv(
        observations_path, dtype={"flyai_shid": "string"}
    )
    planned_dates = int(load_target_dates()["checkin_date"].nunique())
    price_summary = build_hotel_price_summary(observations, hotels)
    visibility_summary = build_hotel_attraction_visibility_summary(
        observations,
        hotels,
        planned_checkin_dates=planned_dates,
    )
    price_path = processed / HOTEL_PRICE_SUMMARY_FILE
    visibility_path = processed / HOTEL_VISIBILITY_SUMMARY_FILE
    _atomic_write_csv(price_summary, price_path)
    _atomic_write_csv(visibility_summary, visibility_path)
    return {
        "hotel_price_summary_rows": len(price_summary),
        "hotel_attraction_visibility_summary_rows": len(visibility_summary),
        "planned_checkin_dates": planned_dates,
        "hotel_price_summary": str(price_path),
        "hotel_attraction_visibility_summary": str(visibility_path),
        "sqlite_table_count_unchanged": 7,
    }
