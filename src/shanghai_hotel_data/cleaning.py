from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .price_pipeline import OBSERVATION_COLUMNS
from .settings import DATA_DIR
from .utils import stable_hash


LOGGER = logging.getLogger("shanghai_hotel_data")
OBSERVATION_KEY = [
    "snapshot_label",
    "attraction_id",
    "checkin_date",
    "flyai_shid",
]
CHANGE_KEY = [
    "attraction_id",
    "checkin_date",
    "checkout_date",
    "flyai_shid",
]
CHANGE_COLUMNS = [
    *CHANGE_KEY,
    "hotel_id",
    "hotel_name",
    "snapshot_1_label",
    "snapshot_2_label",
    "visibility_change",
    "snapshot_1_rank",
    "snapshot_2_rank",
    "rank_change",
    "snapshot_1_price_visible",
    "snapshot_2_price_visible",
    "snapshot_1_display_price",
    "snapshot_2_display_price",
    "price_change_amount",
    "price_change_percent",
    "price_direction",
    "hours_between_observations",
    "price_basis",
]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _text(value: Any) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def clean_search_observation_frame(
    source: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    frame = source.copy()
    for column in OBSERVATION_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    frame = frame.reindex(columns=OBSERVATION_COLUMNS)
    original_count = len(frame)

    frame["collected_at"] = pd.to_datetime(
        frame["collected_at"], errors="coerce", utc=True
    ).dt.tz_convert("Asia/Shanghai")
    frame["checkin_date"] = pd.to_datetime(
        frame["checkin_date"], errors="coerce"
    ).dt.date
    frame["checkout_date"] = pd.to_datetime(
        frame["checkout_date"], errors="coerce"
    ).dt.date
    for column in ("display_price", "score", "longitude", "latitude", "search_rank"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["price_visible"] = frame["display_price"].gt(0)
    frame.loc[~frame["price_visible"], "display_price"] = pd.NA
    frame.loc[frame["price_visible"], "currency"] = "CNY"
    frame.loc[~frame["price_visible"], "currency"] = ""
    frame["is_holiday"] = frame["is_holiday"].map(_as_bool)
    frame["price_basis"] = "flyai_search_display_price"

    reasons: list[str] = []
    valid_mask: list[bool] = []
    for row in frame.to_dict("records"):
        row_reasons: list[str] = []
        if pd.isna(row["collected_at"]):
            row_reasons.append("invalid_collected_at")
        if not _text(row["flyai_shid"]):
            row_reasons.append("missing_flyai_shid")
        if not _text(row["hotel_name"]):
            row_reasons.append("missing_hotel_name")
        if not _text(row["attraction_id"]):
            row_reasons.append("missing_attraction_id")
        if pd.isna(row["checkin_date"]) or pd.isna(row["checkout_date"]):
            row_reasons.append("invalid_stay_date")
        elif row["checkout_date"] != row["checkin_date"] + pd.Timedelta(days=1):
            row_reasons.append("checkout_not_next_day")
        elif not pd.isna(row["collected_at"]):
            local_collection_date = row["collected_at"].tz_convert(
                "Asia/Shanghai"
            ).date()
            if row["checkin_date"] <= local_collection_date:
                row_reasons.append("non_positive_lead_days")
        rank = row["search_rank"]
        if pd.isna(rank) or not 1 <= float(rank) <= 10:
            row_reasons.append("invalid_search_rank")
        if row["price_visible"] and row["currency"] != "CNY":
            row_reasons.append("non_cny_currency")
        reasons.append("|".join(row_reasons))
        valid_mask.append(not row_reasons)

    frame["quarantine_reason"] = reasons
    quarantine = frame.loc[[not value for value in valid_mask]].copy()
    clean = frame.loc[valid_mask].copy()
    clean = clean.sort_values(["search_rank", "collected_at"])
    duplicate_mask = clean.duplicated(OBSERVATION_KEY, keep="first")
    duplicate_count = int(duplicate_mask.sum())
    clean = clean.loc[~duplicate_mask].copy()
    clean["search_rank"] = clean["search_rank"].astype("Int64")
    clean["search_observation_id"] = clean.apply(
        lambda row: "OBS_"
        + stable_hash(
            row["snapshot_label"],
            row["attraction_id"],
            row["checkin_date"],
            row["flyai_shid"],
            length=20,
        ),
        axis=1,
    )
    clean["quality_flag"] = clean.apply(
        lambda row: "|".join(
            flag
            for flag, missing in (
                ("missing_address", not _text(row["address"])),
                (
                    "missing_coordinates",
                    pd.isna(row["longitude"]) or pd.isna(row["latitude"]),
                ),
                ("price_not_visible", not bool(row["price_visible"])),
            )
            if missing
        ),
        axis=1,
    )
    clean = clean.drop(columns=["quarantine_reason"])
    return (
        clean.reset_index(drop=True),
        quarantine.reset_index(drop=True),
        {
            "input_rows": original_count,
            "clean_rows": len(clean),
            "quarantine_rows": len(quarantine),
            "duplicates_removed": duplicate_count,
        },
    )


def build_hotels(observations: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "hotel_id",
        "flyai_shid",
        "hotel_name",
        "address",
        "brand_name",
        "star_level",
        "score",
        "score_description",
        "longitude",
        "latitude",
        "coordinate_system",
        "detail_url",
        "main_image_url",
        "decoration_time",
        "source",
        "first_seen_at",
        "last_seen_at",
    ]
    if observations.empty:
        return pd.DataFrame(columns=columns)

    records: list[dict[str, Any]] = []
    entity_columns = columns[2:15]
    for shid, group in observations.sort_values("collected_at").groupby(
        "flyai_shid", sort=True
    ):
        record: dict[str, Any] = {
            "flyai_shid": shid,
            "hotel_id": group["hotel_id"].dropna().iloc[-1],
            "first_seen_at": group["collected_at"].min(),
            "last_seen_at": group["collected_at"].max(),
        }
        for column in entity_columns:
            values = group[column].dropna()
            nonempty = values[values.astype(str).str.strip().ne("")]
            record[column] = nonempty.iloc[-1] if not nonempty.empty else pd.NA
        records.append(record)
    return pd.DataFrame(records).reindex(columns=columns)


def _snapshot_order(observations: pd.DataFrame) -> list[str]:
    if observations.empty:
        return []
    ordering = (
        observations.groupby("snapshot_label", as_index=False)["collected_at"]
        .min()
        .sort_values(["collected_at", "snapshot_label"])
    )
    return ordering["snapshot_label"].astype(str).tolist()


def build_search_changes(observations: pd.DataFrame) -> pd.DataFrame:
    labels = _snapshot_order(observations)
    if len(labels) < 2:
        return pd.DataFrame(columns=CHANGE_COLUMNS)
    if len(labels) > 2:
        raise RuntimeError("搜索变化表仅支持两次快照，当前检测到超过两次")
    first_label, second_label = labels
    selected = [
        *CHANGE_KEY,
        "hotel_id",
        "hotel_name",
        "search_rank",
        "price_visible",
        "display_price",
        "collected_at",
    ]
    first = observations.loc[
        observations["snapshot_label"].astype(str).eq(first_label), selected
    ].copy()
    second = observations.loc[
        observations["snapshot_label"].astype(str).eq(second_label), selected
    ].copy()
    merged = first.merge(
        second,
        on=CHANGE_KEY,
        how="outer",
        suffixes=("_1", "_2"),
        indicator=True,
        validate="one_to_one",
    )
    merged["snapshot_1_label"] = first_label
    merged["snapshot_2_label"] = second_label
    merged["visibility_change"] = merged["_merge"].map(
        {
            "both": "visible_both",
            "left_only": "left_top10",
            "right_only": "entered_top10",
        }
    )
    merged["hotel_id"] = merged["hotel_id_2"].combine_first(merged["hotel_id_1"])
    merged["hotel_name"] = merged["hotel_name_2"].combine_first(
        merged["hotel_name_1"]
    )
    merged["snapshot_1_rank"] = merged["search_rank_1"]
    merged["snapshot_2_rank"] = merged["search_rank_2"]
    both_visible = merged["_merge"].eq("both")
    merged["rank_change"] = (
        merged["snapshot_2_rank"] - merged["snapshot_1_rank"]
    ).where(both_visible)
    merged["snapshot_1_price_visible"] = merged["price_visible_1"].map(_as_bool)
    merged["snapshot_2_price_visible"] = merged["price_visible_2"].map(_as_bool)
    merged["snapshot_1_display_price"] = merged["display_price_1"]
    merged["snapshot_2_display_price"] = merged["display_price_2"]
    comparable = (
        both_visible
        & merged["snapshot_1_price_visible"]
        & merged["snapshot_2_price_visible"]
    )
    merged["price_change_amount"] = (
        merged["snapshot_2_display_price"] - merged["snapshot_1_display_price"]
    ).where(comparable)
    merged["price_change_percent"] = (
        merged["price_change_amount"]
        / merged["snapshot_1_display_price"]
        * 100
    ).where(comparable).round(2)
    merged["price_direction"] = "not_comparable"
    merged.loc[comparable & merged["price_change_amount"].gt(0), "price_direction"] = (
        "increased"
    )
    merged.loc[comparable & merged["price_change_amount"].lt(0), "price_direction"] = (
        "decreased"
    )
    merged.loc[comparable & merged["price_change_amount"].eq(0), "price_direction"] = (
        "unchanged"
    )
    merged["hours_between_observations"] = (
        (
            pd.to_datetime(merged["collected_at_2"], utc=True)
            - pd.to_datetime(merged["collected_at_1"], utc=True)
        ).dt.total_seconds()
        / 3600
    ).round(2)
    merged["price_basis"] = "flyai_search_display_price"
    return merged.reindex(columns=CHANGE_COLUMNS).sort_values(CHANGE_KEY)


def build_attraction_date_summary(observations: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "snapshot_label",
        "attraction_id",
        "attraction_name",
        "checkin_date",
        "checkout_date",
        "date_type",
        "date_label",
        "analysis_group",
        "weekday_name",
        "is_holiday",
        "visible_hotel_count",
        "priced_observation_count",
        "minimum_display_price",
        "median_display_price",
        "price_basis",
    ]
    if observations.empty:
        return pd.DataFrame(columns=columns)
    group_columns = columns[:10]
    summary = (
        observations.groupby(group_columns, dropna=False)
        .agg(
            visible_hotel_count=("flyai_shid", "nunique"),
            priced_observation_count=("price_visible", "sum"),
            minimum_display_price=("display_price", "min"),
            median_display_price=("display_price", "median"),
        )
        .reset_index()
    )
    summary["price_basis"] = "flyai_search_display_price"
    return summary.reindex(columns=columns)


def clean_search_data() -> dict[str, Any]:
    source_path = DATA_DIR / "interim" / "search_observations_raw.csv"
    if not source_path.exists():
        raise FileNotFoundError(
            "缺少 interim/search_observations_raw.csv，请先完成飞猪AI快照采集"
        )
    source = pd.read_csv(source_path)
    observations, quarantine, stats = clean_search_observation_frame(source)
    hotels = build_hotels(observations)
    changes = build_search_changes(observations)
    summary = build_attraction_date_summary(observations)

    processed = DATA_DIR / "processed"
    quarantine_dir = DATA_DIR / "quarantine"
    processed.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    observations.to_csv(
        processed / "search_observations.csv", index=False, encoding="utf-8-sig"
    )
    hotels.to_csv(processed / "hotels.csv", index=False, encoding="utf-8-sig")
    changes.to_csv(
        processed / "search_changes.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(
        processed / "attraction_date_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    quarantine.to_csv(
        quarantine_dir / "search_observations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    LOGGER.info(
        "清洗完成：%d条搜索观测，%d家酒店实体，%d条快照变化",
        len(observations),
        len(hotels),
        len(changes),
    )
    return {
        **stats,
        "hotel_entities": len(hotels),
        "search_changes": len(changes),
        "summary_rows": len(summary),
    }
