from __future__ import annotations

import math

from shanghai_hotel_data.utils import (
    haversine_m,
    normalize_name,
    parse_location,
)


def test_parse_location() -> None:
    lng, lat = parse_location("121.500000,31.230000")
    assert lng == 121.5
    assert lat == 31.23


def test_haversine_same_point_is_zero() -> None:
    assert haversine_m(121.5, 31.23, 121.5, 31.23) == 0


def test_haversine_one_degree_latitude_is_reasonable() -> None:
    distance = haversine_m(121.5, 30.0, 121.5, 31.0)
    assert math.isclose(distance, 111_195, rel_tol=0.01)


def test_normalize_hotel_name_nfkc_spaces_and_store_suffix() -> None:
    assert normalize_name("ＡＢＣ 酒店（上海外滩店）") == "abc"


def test_normalize_hotel_name_keeps_distinguishing_words() -> None:
    assert normalize_name("上海和平饭店") == "和平"
