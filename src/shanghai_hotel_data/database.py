from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from .settings import DATA_DIR


TABLE_FILES = {
    "attractions": "attractions.csv",
    "hotels": "hotels.csv",
    "search_observations": "search_observations.csv",
    "search_changes": "search_changes.csv",
    "attraction_date_summary": "attraction_date_summary.csv",
}
EMPTY_COLUMNS = {
    "attractions": ["attraction_id", "attraction_name"],
    "hotels": ["hotel_id", "flyai_shid", "hotel_name"],
    "search_observations": [
        "search_observation_id",
        "snapshot_label",
        "attraction_id",
        "checkin_date",
        "flyai_shid",
    ],
    "search_changes": [
        "attraction_id",
        "checkin_date",
        "flyai_shid",
        "visibility_change",
    ],
    "attraction_date_summary": [
        "snapshot_label",
        "attraction_id",
        "checkin_date",
    ],
    "collection_runs": [
        "run_id",
        "operation",
        "started_at",
        "finished_at",
        "status",
        "success_count",
        "empty_count",
        "error_count",
        "retry_count",
        "duration_seconds",
        "error_message",
    ],
}


def _read_processed_table(table: str, filename: str) -> pd.DataFrame:
    path = DATA_DIR / "processed" / filename
    if not path.exists():
        return pd.DataFrame(columns=EMPTY_COLUMNS[table])
    return pd.read_csv(path)


def _read_collection_runs() -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for path in sorted((DATA_DIR / "logs").glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and value.get("run_id") and value.get("operation"):
            records.append(
                {column: value.get(column) for column in EMPTY_COLUMNS["collection_runs"]}
            )
    return pd.DataFrame(records).reindex(columns=EMPTY_COLUMNS["collection_runs"])


def load_database(database_path: Path | None = None) -> dict[str, int | str]:
    database_path = database_path or DATA_DIR / "shanghai_hotel_prices.sqlite"
    database_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = database_path.with_name(f".{database_path.name}.tmp")
    if temporary.exists():
        temporary.unlink()

    tables = {
        table: _read_processed_table(table, filename)
        for table, filename in TABLE_FILES.items()
    }
    tables["collection_runs"] = _read_collection_runs()
    try:
        connection = sqlite3.connect(temporary)
        try:
            for table, frame in tables.items():
                frame.to_sql(table, connection, if_exists="replace", index=False)
            connection.executescript(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS ux_attractions_id
                    ON attractions(attraction_id);
                CREATE UNIQUE INDEX IF NOT EXISTS ux_hotels_shid
                    ON hotels(flyai_shid);
                CREATE UNIQUE INDEX IF NOT EXISTS ux_search_observation
                    ON search_observations(
                        snapshot_label, attraction_id, checkin_date, flyai_shid
                    );
                CREATE INDEX IF NOT EXISTS ix_search_observation_scene
                    ON search_observations(attraction_id, checkin_date, snapshot_label);
                CREATE INDEX IF NOT EXISTS ix_search_changes_scene
                    ON search_changes(attraction_id, checkin_date, visibility_change);
                """
            )
            connection.commit()
        finally:
            connection.close()
        os.replace(temporary, database_path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    result: dict[str, int | str] = {
        table: len(frame) for table, frame in tables.items()
    }
    result["database_tables"] = len(tables)
    result["database_path"] = str(database_path)
    return result
