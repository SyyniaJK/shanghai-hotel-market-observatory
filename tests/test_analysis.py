from __future__ import annotations

import pandas as pd

from shanghai_hotel_data.analysis import (
    build_hotel_attraction_visibility_summary,
    build_hotel_price_summary,
)


def _observations() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "flyai_shid": "1",
                "attraction_id": "A1",
                "attraction_name": "景点一",
                "checkin_date": "2026-08-01",
                "reference_query_block": "sort_distance_asc",
                "reference_query_sort": "distance_asc",
                "reference_search_rank": 1,
                "display_price": 100,
                "attraction_distance_km": 1.2,
            },
            {
                "flyai_shid": "1",
                "attraction_id": "A1",
                "attraction_name": "景点一",
                "checkin_date": "2026-08-02",
                "reference_query_block": "sort_distance_asc",
                "reference_query_sort": "distance_asc",
                "reference_search_rank": 3,
                "display_price": 150,
                "attraction_distance_km": 1.2,
            },
            {
                "flyai_shid": "1",
                "attraction_id": "A1",
                "attraction_name": "景点一",
                "checkin_date": "2026-08-03",
                "reference_query_block": "sort_distance_asc",
                "reference_query_sort": "distance_asc",
                "reference_search_rank": 5,
                "display_price": 100,
                "attraction_distance_km": 1.2,
            },
        ]
    )


def _hotels() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "flyai_shid": "1",
                "hotel_name": "测试酒店",
                "amap_rating": 4.5,
                "business_area": "测试商圈",
            }
        ]
    )


def test_hotel_price_summary_calculates_variation_metrics() -> None:
    summary = build_hotel_price_summary(_observations(), _hotels())

    assert len(summary) == 1
    assert summary.loc[0, "unique_price_points"] == 2
    assert summary.loc[0, "price_range"] == 50
    assert summary.loc[0, "median_display_price"] == 100
    assert summary.loc[0, "price_cv"] > 0


def test_visibility_summary_keeps_query_block_as_sampling_stratum() -> None:
    summary = build_hotel_attraction_visibility_summary(
        _observations(),
        _hotels(),
        planned_checkin_dates=42,
    )

    assert len(summary) == 1
    assert summary.loc[0, "reference_query_block"] == "sort_distance_asc"
    assert summary.loc[0, "appeared_checkin_dates"] == 3
    assert summary.loc[0, "appearance_rate"] == 3 / 42
    assert summary.loc[0, "median_rank"] == 3
    assert summary.loc[0, "rank_volatility"] == 2
    assert summary.loc[0, "top3_appearance_count"] == 2
