from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from shanghai_hotel_data import database


def test_load_database_creates_seven_research_tables_and_unique_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    pd.DataFrame(
        [
            {
                "search_exposure_id": "E1",
                "study_label": "study",
                "query_block": "sort_distance_asc",
                "attraction_id": "A001",
                "checkin_date": "2099-09-25",
                "flyai_shid": "1001",
            }
        ]
    ).to_csv(processed / "search_exposures.csv", index=False)
    pd.DataFrame(
        [
            {
                "search_observation_id": "O1",
                "study_label": "study",
                "attraction_id": "A001",
                "checkin_date": "2099-09-25",
                "flyai_shid": "1001",
            }
        ]
    ).to_csv(processed / "search_observations.csv", index=False)
    pd.DataFrame(
        [
            {
                "study_label": "study",
                "query_block": "sort_distance_asc",
                "query_block_order": 1,
                "status": "finalized",
            }
        ]
    ).to_csv(processed / "query_blocks.csv", index=False)

    sqlite_path = data_dir / "test.sqlite"
    counts = database.load_database(sqlite_path)

    assert counts["database_tables"] == 7
    assert counts["search_exposures"] == 1
    assert counts["search_observations"] == 1
    with sqlite3.connect(sqlite_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO search_observations
                (search_observation_id, study_label, attraction_id,
                 checkin_date, flyai_shid)
                VALUES ('O2', 'study', 'A001', '2099-09-25', '1001')
                """
            )
    assert {
        "attractions",
        "hotels",
        "search_exposures",
        "search_observations",
        "attraction_date_summary",
        "query_blocks",
        "collection_runs",
    } == tables
