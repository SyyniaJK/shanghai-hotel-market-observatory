from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from shanghai_hotel_data import database


def test_load_database_creates_six_research_tables(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "data"
    processed = data_dir / "processed"
    logs = data_dir / "logs"
    processed.mkdir(parents=True)
    logs.mkdir(parents=True)
    monkeypatch.setattr(database, "DATA_DIR", data_dir)

    pd.DataFrame(
        [{"attraction_id": "A001", "attraction_name": "测试景点"}]
    ).to_csv(processed / "attractions.csv", index=False)
    pd.DataFrame(
        [{"hotel_id": "H001", "flyai_shid": "1001", "hotel_name": "测试酒店"}]
    ).to_csv(processed / "hotels.csv", index=False)

    sqlite_path = data_dir / "test.sqlite"
    counts = database.load_database(sqlite_path)

    assert counts["database_tables"] == 6
    assert counts["attractions"] == 1
    assert counts["hotels"] == 1
    with sqlite3.connect(sqlite_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {
        "attractions",
        "hotels",
        "search_observations",
        "search_changes",
        "attraction_date_summary",
        "collection_runs",
    }.issubset(tables)
