from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .enrichment import (
    ENRICHMENT_MASTER_RELATIVE,
    HOTEL_ENRICHMENT_COLUMNS,
    merge_enrichment_into_frames,
)
from .price_pipeline import EXPOSURE_COLUMNS
from .settings import DATA_DIR
from .utils import stable_hash


LOGGER = logging.getLogger("shanghai_hotel_data")
EXPOSURE_KEY = [
    "study_label",
    "query_block",
    "attraction_id",
    "checkin_date",
    "flyai_shid",
]
CANONICAL_KEY = [
    "study_label",
    "attraction_id",
    "checkin_date",
    "flyai_shid",
]
ENTITY_FIELDS = [
    "hotel_id",
    "hotel_name",
    "address",
    "brand_name",
    "star_level",
    "score",
    "score_description",
    "review_text",
    "interests_poi",
    "longitude",
    "latitude",
    "coordinate_system",
    "detail_url",
    "main_image_url",
    "decoration_time",
    "source",
]
CANONICAL_COLUMNS = [
    "search_observation_id",
    "study_label",
    "attraction_id",
    "attraction_name",
    "checkin_date",
    "checkout_date",
    "flyai_shid",
    *ENTITY_FIELDS,
    "collected_at",
    "first_seen_at",
    "last_seen_at",
    "reference_query_block",
    "reference_query_sort",
    "reference_search_rank",
    "distance_rank",
    "exposure_count",
    "sort_count",
    "query_blocks_seen",
    "display_price_raw",
    "display_price",
    "price_visible",
    "currency",
    "price_basis",
    "price_min",
    "price_max",
    "price_conflict",
    "date_type",
    "date_label",
    "analysis_group",
    "weekday_name",
    "is_holiday",
    "quality_flag",
]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _text(value: Any) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def clean_search_exposure_frame(
    source: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    frame = source.copy()
    for column in EXPOSURE_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    frame = frame.reindex(columns=EXPOSURE_COLUMNS)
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
    for column in (
        "display_price",
        "score",
        "longitude",
        "latitude",
        "search_rank",
        "query_block_order",
    ):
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
        if not _text(row["study_label"]):
            row_reasons.append("missing_study_label")
        if not _text(row["query_block"]):
            row_reasons.append("missing_query_block")
        if not _text(row["query_sort"]):
            row_reasons.append("missing_query_sort")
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
            collected_date = row["collected_at"].tz_convert(
                "Asia/Shanghai"
            ).date()
            if row["checkin_date"] <= collected_date:
                row_reasons.append("non_positive_lead_days")
        rank = row["search_rank"]
        if pd.isna(rank) or not 1 <= float(rank) <= 10:
            row_reasons.append("invalid_search_rank")
        reasons.append("|".join(row_reasons))
        valid_mask.append(not row_reasons)

    frame["quarantine_reason"] = reasons
    quarantine = frame.loc[[not value for value in valid_mask]].copy()
    clean = frame.loc[valid_mask].copy()
    clean = clean.sort_values(
        ["query_block_order", "search_rank", "collected_at"]
    )
    duplicate_mask = clean.duplicated(EXPOSURE_KEY, keep="first")
    duplicate_count = int(duplicate_mask.sum())
    clean = clean.loc[~duplicate_mask].copy()
    clean["search_rank"] = clean["search_rank"].astype("Int64")
    clean["query_block_order"] = clean["query_block_order"].astype("Int64")
    clean["search_exposure_id"] = clean.apply(
        lambda row: "EXP_"
        + stable_hash(
            row["study_label"],
            row["query_block"],
            row["attraction_id"],
            row["checkin_date"],
            row["flyai_shid"],
            length=20,
        ),
        axis=1,
    )
    return (
        clean.reset_index(drop=True),
        quarantine.reset_index(drop=True),
        {
            "input_exposures": original_count,
            "clean_exposures": len(clean),
            "quarantine_exposures": len(quarantine),
            "exposure_duplicates_removed": duplicate_count,
        },
    )


def _first_nonempty(group: pd.DataFrame, column: str) -> Any:
    values = group[column].dropna()
    nonempty = values[values.astype(str).str.strip().ne("")]
    return nonempty.iloc[0] if not nonempty.empty else pd.NA


def build_canonical_observations(exposures: pd.DataFrame) -> pd.DataFrame:
    if exposures.empty:
        return pd.DataFrame(columns=CANONICAL_COLUMNS)
    records: list[dict[str, Any]] = []
    ordered = exposures.sort_values(
        ["query_block_order", "collected_at", "search_rank"]
    )
    for key, group in ordered.groupby(CANONICAL_KEY, sort=True, dropna=False):
        priced = group.loc[group["price_visible"].map(_as_bool)]
        reference = (priced if not priced.empty else group).iloc[0]
        prices = (
            pd.to_numeric(group["display_price"], errors="coerce")
            .dropna()
            .loc[lambda values: values.gt(0)]
        )
        unique_prices = sorted(set(float(value) for value in prices.tolist()))
        unrestricted_distance = group.loc[
            group["query_block"].astype(str).eq("sort_distance_asc")
        ]
        distance_rank = (
            unrestricted_distance.iloc[0]["search_rank"]
            if not unrestricted_distance.empty
            else pd.NA
        )
        record: dict[str, Any] = {
            "search_observation_id": "OBS_" + stable_hash(*key, length=20),
            "study_label": key[0],
            "attraction_id": key[1],
            "checkin_date": key[2],
            "flyai_shid": key[3],
            "attraction_name": reference["attraction_name"],
            "checkout_date": reference["checkout_date"],
            "collected_at": reference["collected_at"],
            "first_seen_at": group["collected_at"].min(),
            "last_seen_at": group["collected_at"].max(),
            "reference_query_block": reference["query_block"],
            "reference_query_sort": reference["query_sort"],
            "reference_search_rank": reference["search_rank"],
            "distance_rank": distance_rank,
            "exposure_count": len(group),
            "sort_count": group["query_sort"].astype(str).nunique(),
            "query_blocks_seen": "|".join(
                group.sort_values("query_block_order")["query_block"]
                .astype(str)
                .drop_duplicates()
                .tolist()
            ),
            "display_price_raw": reference["display_price_raw"],
            "display_price": reference["display_price"],
            "price_visible": bool(reference["price_visible"]),
            "currency": "CNY" if bool(reference["price_visible"]) else "",
            "price_basis": "flyai_search_display_price",
            "price_min": min(unique_prices) if unique_prices else pd.NA,
            "price_max": max(unique_prices) if unique_prices else pd.NA,
            "price_conflict": len(unique_prices) > 1,
            "date_type": reference["date_type"],
            "date_label": reference["date_label"],
            "analysis_group": reference["analysis_group"],
            "weekday_name": reference["weekday_name"],
            "is_holiday": bool(reference["is_holiday"]),
        }
        for column in ENTITY_FIELDS:
            record[column] = _first_nonempty(group, column)
        flags = []
        if not _text(record["address"]):
            flags.append("missing_address")
        if pd.isna(record["longitude"]) or pd.isna(record["latitude"]):
            flags.append("missing_coordinates")
        if not record["price_visible"]:
            flags.append("price_not_visible")
        if record["price_conflict"]:
            flags.append("cross_query_price_conflict")
        record["quality_flag"] = "|".join(flags)
        records.append(record)
    result = pd.DataFrame(records).reindex(columns=CANONICAL_COLUMNS)
    return result.sort_values(CANONICAL_KEY).reset_index(drop=True)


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
        "interests_poi",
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
    entity_columns = columns[2:16]
    for shid, group in observations.sort_values("first_seen_at").groupby(
        "flyai_shid", sort=True
    ):
        record: dict[str, Any] = {
            "flyai_shid": shid,
            "hotel_id": _first_nonempty(group, "hotel_id"),
            "first_seen_at": group["first_seen_at"].min(),
            "last_seen_at": group["last_seen_at"].max(),
        }
        for column in entity_columns:
            record[column] = _first_nonempty(group, column)
        records.append(record)
    return pd.DataFrame(records).reindex(columns=columns)


def build_attraction_date_summary(observations: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "study_label",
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


def _study_manifest(study_label: str) -> dict[str, Any]:
    path = DATA_DIR / "interim" / "study_runs" / f"{study_label}.json"
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def build_query_blocks(
    exposures: pd.DataFrame, observations: pd.DataFrame
) -> pd.DataFrame:
    columns = [
        "study_label",
        "query_block",
        "query_block_order",
        "query_sort",
        "hotel_stars_filter",
        "status",
        "expected_contexts",
        "completed_contexts",
        "raw_exposures",
        "new_canonical_observations",
        "canonical_observations_after",
        "canonical_priced_after",
        "hotel_entities_after",
        "new_hotel_entities",
        "cross_sort_duplicate_rate_percent",
    ]
    records: list[dict[str, Any]] = []
    study_labels = (
        set(exposures["study_label"].dropna().astype(str))
        if "study_label" in exposures
        else set()
    )
    manifest_directory = DATA_DIR / "interim" / "study_runs"
    if manifest_directory.exists():
        study_labels.update(path.stem for path in manifest_directory.glob("*.json"))
    for study_label in sorted(study_labels):
        study_group = exposures.loc[
            exposures["study_label"].astype(str).eq(study_label)
        ].copy()
        previous_hotels: set[str] = set()
        previous_canonical_count = 0
        manifest = _study_manifest(str(study_label))
        manifest_blocks = manifest.get("blocks") or {}
        block_definitions = [
            (str(block_id), block)
            for block_id, block in manifest_blocks.items()
            if block.get("status") != "pending" or block.get("contexts")
        ]
        if not block_definitions and not study_group.empty:
            block_definitions = [
                (
                    str(block_id),
                    {
                        "query_block_order": int(
                            block_group["query_block_order"].iloc[0]
                        ),
                        "query_sort": block_group["query_sort"].iloc[0],
                        "hotel_stars": block_group[
                            "hotel_stars_filter"
                        ].iloc[0],
                        "status": "finalized",
                        "contexts": {},
                    },
                )
                for block_id, block_group in study_group.groupby(
                    "query_block", sort=False
                )
            ]
        block_definitions.sort(
            key=lambda item: int(item[1].get("query_block_order", 0))
        )
        for block_id, block_manifest in block_definitions:
            block_group = study_group.loc[
                study_group["query_block"].astype(str).eq(block_id)
            ].sort_values("query_block_order")
            block_order = int(block_manifest.get("query_block_order", 0))
            through = study_group.loc[
                pd.to_numeric(
                    study_group["query_block_order"], errors="coerce"
                ).le(block_order)
            ]
            canonical_after = build_canonical_observations(through)
            current_hotels = set(canonical_after["flyai_shid"].astype(str))
            raw_count = len(through)
            canonical_count = len(canonical_after)
            records.append(
                {
                    "study_label": study_label,
                    "query_block": block_id,
                    "query_block_order": block_order,
                    "query_sort": block_manifest.get("query_sort")
                    or (
                        block_group.iloc[0]["query_sort"]
                        if not block_group.empty
                        else ""
                    ),
                    "hotel_stars_filter": block_manifest.get("hotel_stars")
                    or (
                        block_group.iloc[0]["hotel_stars_filter"]
                        if not block_group.empty
                        else ""
                    ),
                    "status": block_manifest.get("status", "finalized"),
                    "expected_contexts": manifest.get(
                        "expected_contexts_per_block", pd.NA
                    ),
                    "completed_contexts": len(
                        block_manifest.get("contexts", {})
                    ),
                    "raw_exposures": len(block_group),
                    "new_canonical_observations": max(
                        canonical_count - previous_canonical_count, 0
                    ),
                    "canonical_observations_after": canonical_count,
                    "canonical_priced_after": int(
                        canonical_after["price_visible"].sum()
                    ),
                    "hotel_entities_after": len(current_hotels),
                    "new_hotel_entities": len(current_hotels - previous_hotels),
                    "cross_sort_duplicate_rate_percent": round(
                        (raw_count - canonical_count) / raw_count * 100, 2
                    )
                    if raw_count
                    else 0.0,
                }
            )
            previous_hotels = current_hotels
            previous_canonical_count = canonical_count
    return (
        pd.DataFrame(records)
        .reindex(columns=columns)
        .sort_values(["study_label", "query_block_order"], na_position="last")
        .reset_index(drop=True)
    )


def clean_search_data(*, study_label: str | None = None) -> dict[str, Any]:
    source_path = DATA_DIR / "interim" / "search_exposures_raw.csv"
    if not source_path.exists():
        raise FileNotFoundError(
            "缺少 interim/search_exposures_raw.csv，请先完成飞猪AI采集块"
        )
    source = pd.read_csv(source_path)
    exposures, quarantine, stats = clean_search_exposure_frame(source)
    observations = build_canonical_observations(exposures)
    hotels = build_hotels(observations)
    enrichment_path = DATA_DIR / ENRICHMENT_MASTER_RELATIVE
    enrichment = (
        pd.read_csv(enrichment_path, dtype={"flyai_shid": "string"})
        if enrichment_path.exists()
        else pd.DataFrame(columns=HOTEL_ENRICHMENT_COLUMNS)
    )
    attractions_path = DATA_DIR / "processed" / "attractions.csv"
    attractions = (
        pd.read_csv(attractions_path)
        if attractions_path.exists()
        else pd.DataFrame()
    )
    (
        hotels,
        observations,
        exposures,
        enrichment_stats,
    ) = merge_enrichment_into_frames(
        hotels,
        observations,
        exposures,
        attractions,
        enrichment,
    )
    summary = build_attraction_date_summary(observations)
    query_blocks = build_query_blocks(exposures, observations)

    processed = DATA_DIR / "processed"
    quarantine_dir = DATA_DIR / "quarantine"
    processed.mkdir(parents=True, exist_ok=True)
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    exposures.to_csv(
        processed / "search_exposures.csv", index=False, encoding="utf-8-sig"
    )
    observations.to_csv(
        processed / "search_observations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    hotels.to_csv(processed / "hotels.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(
        processed / "attraction_date_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    query_blocks.to_csv(
        processed / "query_blocks.csv", index=False, encoding="utf-8-sig"
    )
    quarantine.to_csv(
        quarantine_dir / "search_exposures.csv",
        index=False,
        encoding="utf-8-sig",
    )
    selected_exposures = exposures
    selected_observations = observations
    if study_label is not None:
        selected_exposures = exposures.loc[
            exposures["study_label"].astype(str).eq(study_label)
        ]
        selected_observations = observations.loc[
            observations["study_label"].astype(str).eq(study_label)
        ]
    canonical_priced = int(selected_observations["price_visible"].sum())
    cross_sort_duplicates = len(selected_exposures) - len(selected_observations)
    selected_hotels = selected_observations["flyai_shid"].nunique()
    LOGGER.info(
        "清洗完成：%d条曝光，%d条跨排序去重观测，%d条有价，%d家酒店",
        len(selected_exposures),
        len(selected_observations),
        canonical_priced,
        selected_hotels,
    )
    return {
        **stats,
        "study_label": study_label or "all",
        "canonical_observations": len(selected_observations),
        "canonical_priced_observations": canonical_priced,
        "cross_sort_duplicates_removed": cross_sort_duplicates,
        "hotel_entities": selected_hotels,
        "summary_rows": len(summary),
        "query_blocks": len(query_blocks),
        "enrichment": enrichment_stats,
    }
