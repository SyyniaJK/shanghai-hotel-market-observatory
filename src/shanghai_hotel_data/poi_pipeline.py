from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .amap import AmapClient, parse_pois
from .settings import DATA_DIR
from .storage import RunTracker, save_raw_json
from .utils import similarity


LOGGER = logging.getLogger("shanghai_hotel_data")


def _choose_attraction(
    configured: dict[str, Any], pois: list[dict[str, Any]]
) -> dict[str, Any]:
    if not pois:
        raise RuntimeError(f"未找到景点: {configured['keyword']}")
    ranked = sorted(
        pois,
        key=lambda poi: (
            similarity(configured["keyword"], poi["name_raw"]),
            1 if str(poi.get("adcode", "")).startswith("31") else 0,
        ),
        reverse=True,
    )
    selected = ranked[0]
    return {
        "attraction_id": configured["attraction_id"],
        "attraction_name": configured["name"],
        "amap_poi_id": selected["amap_poi_id"],
        "amap_name_raw": selected["name_raw"],
        "address": selected["address"],
        "district_name": selected["district_name"],
        "longitude": selected["longitude"],
        "latitude": selected["latitude"],
        "rating": selected["rating"],
        "coordinate_system": "GCJ-02",
        "source": "amap.place.text",
    }


def _collect_attraction(
    client: AmapClient,
    configured: dict[str, Any],
    adcode: str,
    tracker: RunTracker,
) -> dict[str, Any]:
    payload = client.text_search(
        configured["keyword"], city=adcode, offset=10, extensions="all"
    )
    save_raw_json(
        "amap",
        "attraction_text_search",
        payload,
        run_id=tracker.run_id,
        metadata={"keyword": configured["keyword"], "city": adcode},
    )
    pois = parse_pois(payload)
    tracker.record.success_count += len(pois)
    return _choose_attraction(configured, pois)


def collect_attractions(
    client: AmapClient,
    config: dict[str, Any],
) -> dict[str, int]:
    processed = DATA_DIR / "processed"
    attractions: list[dict[str, Any]] = []

    with RunTracker("collect-attractions") as tracker:
        tracker.track_retries(client)
        for configured in config["attractions"]:
            attractions.append(
                _collect_attraction(
                    client, configured, config["amap_adcode"], tracker
                )
            )

        processed.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(attractions).to_csv(
            processed / "attractions.csv", index=False, encoding="utf-8-sig"
        )
        tracker.record.success_count = len(attractions)
        tracker.record.empty_count = max(len(config["attractions"]) - len(attractions), 0)
        LOGGER.info("已保存 %d 个研究景点；酒店由飞猪AI搜索返回", len(attractions))
        return {"attractions": len(attractions)}
