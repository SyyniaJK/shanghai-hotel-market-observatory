from __future__ import annotations

import pandas as pd

from shanghai_hotel_data.cleaning import (
    build_canonical_observations,
    clean_search_exposure_frame,
)


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "collected_at": "2099-07-25T20:00:00+08:00",
        "checkin_date": "2099-09-25",
        "checkout_date": "2099-09-26",
        "attraction_id": "A001",
        "attraction_name": "测试景点",
        "flyai_shid": "1001",
        "hotel_id": "H001",
        "hotel_name": "测试酒店",
        "address": "上海市测试路1号",
        "brand_name": "测试品牌",
        "star_level": "高档型",
        "score": 4.8,
        "score_description": "很好",
        "review_text": "",
        "interests_poi": "",
        "longitude": 121.5,
        "latitude": 31.2,
        "coordinate_system": "provider_unspecified",
        "detail_url": "https://example.invalid/hotel",
        "main_image_url": "",
        "decoration_time": "",
        "search_rank": 1,
        "display_price_raw": "¥500",
        "display_price": 500,
        "price_visible": True,
        "currency": "CNY",
        "price_basis": "flyai_search_display_price",
        "source": "flyai.search_hotels",
        "study_label": "cross_section_test",
        "query_block": "sort_distance_asc",
        "query_block_order": 1,
        "query_sort": "distance_asc",
        "hotel_stars_filter": "",
        "collection_run_id": "run-1",
        "date_type": "test",
        "date_label": "测试",
        "analysis_group": "test",
        "weekday_name": "星期五",
        "is_holiday": False,
    }
    base.update(overrides)
    return base


def test_cleaning_deduplicates_same_exposure_key() -> None:
    clean, quarantine, stats = clean_search_exposure_frame(
        pd.DataFrame([_row(), _row()])
    )
    assert len(clean) == 1
    assert quarantine.empty
    assert stats["exposure_duplicates_removed"] == 1


def test_missing_price_is_retained_as_visibility_observation() -> None:
    clean, quarantine, _ = clean_search_exposure_frame(
        pd.DataFrame(
            [
                _row(
                    display_price_raw="",
                    display_price=None,
                    price_visible=False,
                    currency="",
                )
            ]
        )
    )
    canonical = build_canonical_observations(clean)
    assert quarantine.empty
    assert len(canonical) == 1
    assert canonical.iloc[0]["price_visible"] == False  # noqa: E712
    assert pd.isna(canonical.iloc[0]["display_price"])


def test_invalid_rank_is_quarantined() -> None:
    clean, quarantine, _ = clean_search_exposure_frame(
        pd.DataFrame([_row(search_rank=11)])
    )
    assert clean.empty
    assert "invalid_search_rank" in quarantine.iloc[0]["quarantine_reason"]


def test_cross_sort_dedup_uses_first_priced_and_records_price_conflict() -> None:
    source = pd.DataFrame(
        [
            _row(
                address="最早地址",
                display_price=None,
                display_price_raw="",
                price_visible=False,
                search_rank=2,
            ),
            _row(
                query_block="sort_rate_desc",
                query_block_order=2,
                query_sort="rate_desc",
                collected_at="2099-07-25T20:01:00+08:00",
                address="",
                display_price=520,
                display_price_raw="¥520",
                search_rank=4,
            ),
            _row(
                query_block="sort_price_asc",
                query_block_order=3,
                query_sort="price_asc",
                collected_at="2099-07-25T20:02:00+08:00",
                display_price=530,
                display_price_raw="¥530",
                search_rank=1,
            ),
        ]
    )
    exposures, quarantine, _ = clean_search_exposure_frame(source)
    canonical = build_canonical_observations(exposures)

    assert quarantine.empty
    assert len(exposures) == 3
    assert len(canonical) == 1
    row = canonical.iloc[0]
    assert row["reference_query_block"] == "sort_rate_desc"
    assert row["reference_search_rank"] == 4
    assert row["distance_rank"] == 2
    assert row["address"] == "最早地址"
    assert row["exposure_count"] == 3
    assert row["sort_count"] == 3
    assert row["price_min"] == 520
    assert row["price_max"] == 530
    assert row["price_conflict"] == True  # noqa: E712


def test_same_hotel_across_attractions_and_dates_is_retained() -> None:
    source = pd.DataFrame(
        [
            _row(),
            _row(attraction_id="A002", attraction_name="景点二"),
            _row(
                checkin_date="2099-09-26",
                checkout_date="2099-09-27",
                weekday_name="星期六",
            ),
        ]
    )
    exposures, quarantine, _ = clean_search_exposure_frame(source)
    canonical = build_canonical_observations(exposures)

    assert quarantine.empty
    assert len(canonical) == 3
