from __future__ import annotations

import pandas as pd

from shanghai_hotel_data.cleaning import (
    build_search_changes,
    clean_search_observation_frame,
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
        "longitude": 121.5,
        "latitude": 31.2,
        "coordinate_system": "provider_unspecified",
        "detail_url": "https://example.invalid/hotel",
        "search_rank": 1,
        "display_price_raw": "¥500",
        "display_price": 500,
        "price_visible": True,
        "currency": "CNY",
        "price_basis": "flyai_search_display_price",
        "source": "flyai.search_hotels",
        "snapshot_label": "snapshot_1",
        "collection_run_id": "run-1",
        "date_type": "test",
        "date_label": "测试",
        "analysis_group": "test",
        "weekday_name": "星期五",
        "is_holiday": False,
    }
    base.update(overrides)
    return base


def test_cleaning_deduplicates_same_context_observation() -> None:
    clean, quarantine, stats = clean_search_observation_frame(
        pd.DataFrame([_row(), _row()])
    )
    assert len(clean) == 1
    assert quarantine.empty
    assert stats["duplicates_removed"] == 1


def test_missing_price_is_retained_as_visibility_observation() -> None:
    clean, quarantine, _ = clean_search_observation_frame(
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
    assert len(clean) == 1
    assert quarantine.empty
    assert clean.iloc[0]["price_visible"] == False  # noqa: E712
    assert pd.isna(clean.iloc[0]["display_price"])


def test_invalid_rank_is_quarantined() -> None:
    clean, quarantine, _ = clean_search_observation_frame(
        pd.DataFrame([_row(search_rank=11)])
    )
    assert clean.empty
    assert "invalid_search_rank" in quarantine.iloc[0]["quarantine_reason"]


def test_same_hotel_in_different_attraction_contexts_is_retained() -> None:
    clean, quarantine, _ = clean_search_observation_frame(
        pd.DataFrame([_row(), _row(attraction_id="A002", attraction_name="景点二")])
    )
    assert quarantine.empty
    assert len(clean) == 2


def test_visibility_rank_and_price_changes_across_snapshots() -> None:
    source = pd.DataFrame(
        [
            _row(flyai_shid="1001", hotel_id="H1", search_rank=1, display_price=500),
            _row(flyai_shid="1002", hotel_id="H2", search_rank=2, display_price=600),
            _row(
                flyai_shid="1001",
                hotel_id="H1",
                snapshot_label="snapshot_2",
                collected_at="2099-07-26T20:00:00+08:00",
                search_rank=3,
                display_price=550,
            ),
            _row(
                flyai_shid="1003",
                hotel_id="H3",
                hotel_name="新进入酒店",
                snapshot_label="snapshot_2",
                collected_at="2099-07-26T20:00:00+08:00",
                search_rank=2,
                display_price=700,
            ),
        ]
    )
    clean, quarantine, _ = clean_search_observation_frame(source)
    changes = build_search_changes(clean)

    assert quarantine.empty
    assert set(changes["visibility_change"]) == {
        "visible_both",
        "left_top10",
        "entered_top10",
    }
    both = changes.loc[changes["visibility_change"].eq("visible_both")].iloc[0]
    assert both["rank_change"] == 2
    assert both["price_change_amount"] == 50
    assert both["price_change_percent"] == 10
    assert both["price_direction"] == "increased"
    left = changes.loc[changes["visibility_change"].eq("left_top10")].iloc[0]
    assert left["price_direction"] == "not_comparable"
