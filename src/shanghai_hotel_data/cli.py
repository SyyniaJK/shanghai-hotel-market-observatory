from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

from .amap import AmapClient, parse_pois
from .cleaning import clean_search_data
from .database import load_database
from .flyai import FlyAIClient, parse_hotel_search_response
from .poi_pipeline import collect_attractions
from .price_pipeline import collect_prices, load_target_dates, validate_future_dates
from .quality import build_quality_report
from .settings import (
    CredentialError,
    DATA_DIR,
    PROJECT_ROOT,
    ensure_data_directories,
    load_credentials,
    load_project_config,
)
from .storage import RunTracker, configure_logging, save_raw_json


LOGGER = logging.getLogger("shanghai_hotel_data")


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _json_print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _amap_client() -> AmapClient:
    return AmapClient(load_credentials().require_amap())


def _flyai_client() -> FlyAIClient:
    credentials = load_credentials()
    config = load_project_config()
    return FlyAIClient(
        credentials.require_flyai(),
        timeout_seconds=float(config.get("flyai_timeout_seconds", 60)),
        max_retries=int(config.get("flyai_max_retries", 2)),
    )


def command_test_amap(args: argparse.Namespace) -> dict[str, object]:
    client = _amap_client()
    config = load_project_config()
    with RunTracker("test-amap") as tracker:
        tracker.track_retries(client)
        payload = client.text_search(
            args.keyword, city=config["amap_adcode"], offset=3
        )
        save_raw_json(
            "amap",
            "smoke_test",
            payload,
            run_id=tracker.run_id,
            metadata={"keyword": args.keyword, "city": config["amap_adcode"]},
        )
        pois = parse_pois(payload)
        tracker.record.success_count = len(pois)
        return {
            "ok": bool(pois),
            "message": "高德Key有效，测试响应已保存且未记录Key。",
            "results": [
                {
                    "name": row["name_raw"],
                    "address": row["address"],
                    "location": [row["longitude"], row["latitude"]],
                }
                for row in pois
            ],
        }


def command_collect_attractions(args: argparse.Namespace) -> dict[str, int]:
    return collect_attractions(_amap_client(), load_project_config())


def command_test_flyai(args: argparse.Namespace) -> dict[str, object]:
    client = _flyai_client()
    config = load_project_config()
    target_dates = load_target_dates(
        Path(args.target_dates).resolve() if args.target_dates else None
    )
    validate_future_dates(target_dates)
    attraction = config["attractions"][0]
    target = target_dates.iloc[0]
    checkin = target["checkin_date"]
    checkout = checkin + timedelta(days=1)
    with RunTracker("test-flyai") as tracker:
        tracker.track_retries(client)
        payload = client.search_hotels(
            destination_name=str(config.get("flyai_destination_name", "上海")),
            poi_name=str(attraction["name"]),
            hotel_types=str(config.get("flyai_hotel_types", "酒店")),
            sort=str(config.get("flyai_sort", "distance_asc")),
            checkin_date=checkin.isoformat(),
            checkout_date=checkout.isoformat(),
        )
        save_raw_json(
            "smoke_test/flyai",
            "search_hotel",
            payload,
            run_id=tracker.run_id,
            metadata={
                "test_only": True,
                "attraction_id": attraction["attraction_id"],
                "checkin_date": checkin.isoformat(),
                "checkout_date": checkout.isoformat(),
            },
        )
        rows, missing_shids = parse_hotel_search_response(payload)
        priced_rows = sum(bool(row["price_visible"]) for row in rows)
        tracker.record.success_count = len(rows)
        tracker.record.empty_count = int(not rows)
        ready = bool(rows) and priced_rows > 0
        return {
            "ok": ready,
            "ready_for_bulk_collection": ready,
            "message": (
                "飞猪AI Key、项目本地CLI、JSON结构和展示价格字段均验证通过。"
                if ready
                else "调用已完成，但没有解析到带展示价格的酒店；暂不要开始批量采集。"
            ),
            "attraction": attraction["name"],
            "checkin_date": checkin.isoformat(),
            "hotel_count": len(rows),
            "priced_hotel_count": priced_rows,
            "missing_shid_count": missing_shids,
            "formal_csv_modified": False,
        }


def command_collect_prices(args: argparse.Namespace) -> dict[str, object]:
    dates = Path(args.target_dates).resolve() if args.target_dates else None
    return collect_prices(
        _flyai_client(),
        load_project_config(),
        snapshot_label=args.snapshot_label,
        target_dates_path=dates,
    )


def command_clean(args: argparse.Namespace) -> dict[str, object]:
    return clean_search_data()


def command_load_db(args: argparse.Namespace) -> dict[str, int | str]:
    path = Path(args.database).resolve() if args.database else None
    return load_database(path)


def command_quality(args: argparse.Namespace) -> dict[str, object]:
    return build_quality_report()


def command_status(args: argparse.Namespace) -> dict[str, object]:
    credentials = load_credentials()
    config = load_project_config()
    target_dates = load_target_dates()
    files: dict[str, dict[str, int | bool]] = {}
    for relative in (
        "processed/attractions.csv",
        "interim/search_observations_raw.csv",
        "processed/hotels.csv",
        "processed/search_observations.csv",
        "processed/search_changes.csv",
        "processed/attraction_date_summary.csv",
        "shanghai_hotel_prices.sqlite",
    ):
        path = DATA_DIR / relative
        files[relative] = {
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else 0,
        }
    labels: list[str] = []
    raw_path = DATA_DIR / "interim" / "search_observations_raw.csv"
    if raw_path.exists():
        try:
            frame = pd.read_csv(raw_path, usecols=["snapshot_label"], dtype=str)
            labels = sorted(frame["snapshot_label"].dropna().unique().tolist())
        except (OSError, ValueError, pd.errors.ParserError):
            labels = []
    max_per_query = int(config.get("flyai_max_results_per_query", 10))
    expected_queries = len(config["attractions"]) * len(target_dates)
    local_bundle = (
        PROJECT_ROOT
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )
    return {
        "credentials": {
            "amap_key_configured": bool(credentials.amap_key),
            "flyai_api_key_configured": bool(credentials.flyai_api_key),
        },
        "runtime": {
            "node_on_path": bool(shutil.which("node")),
            "project_local_flyai_cli_installed": local_bundle.exists(),
        },
        "collection_plan": {
            "attractions": len(config["attractions"]),
            "target_dates": len(target_dates),
            "target_snapshots": int(config["target_snapshot_count"]),
            "queries_per_snapshot": expected_queries,
            "maximum_rows_per_snapshot": expected_queries * max_per_query,
            "maximum_rows_total": (
                expected_queries
                * max_per_query
                * int(config["target_snapshot_count"])
            ),
            "required_snapshot_interval_hours": [
                config.get("minimum_snapshot_interval_hours", 22),
                config.get("maximum_snapshot_interval_hours", 26),
            ],
            "completed_snapshot_labels": labels,
        },
        "files": files,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hotel-data",
        description="上海5个景区附近酒店搜索展示价与Top 10搜索可见性数据工程",
    )
    parser.add_argument("--verbose", action="store_true", help="输出调试日志")
    subparsers = parser.add_subparsers(dest="command", required=True)

    test_amap = subparsers.add_parser("test-amap", help="验证高德Web服务Key")
    test_amap.add_argument("--keyword", default="上海博物馆")
    test_amap.set_defaults(func=command_test_amap)

    attractions = subparsers.add_parser(
        "collect-attractions", help="用高德采集5个研究景点"
    )
    attractions.set_defaults(func=command_collect_attractions)

    test_flyai = subparsers.add_parser(
        "test-flyai", help="用一个景点和一个日期验证飞猪AI搜索"
    )
    test_flyai.add_argument("--target-dates", help="自定义入住日期CSV路径")
    test_flyai.set_defaults(func=command_test_flyai)

    prices = subparsers.add_parser(
        "collect-prices", help="采集一次5景点×24日期的搜索展示价快照"
    )
    prices.add_argument(
        "--snapshot-label",
        required=True,
        help="本轮唯一标签，例如 snapshot_1 或 snapshot_2",
    )
    prices.add_argument("--target-dates", help="自定义入住日期CSV路径")
    prices.set_defaults(func=command_collect_prices)

    clean = subparsers.add_parser("clean", help="清洗搜索观测并比较两次快照")
    clean.set_defaults(func=command_clean)

    database = subparsers.add_parser("load-db", help="重建并加载SQLite数据库")
    database.add_argument("--database", help="自定义SQLite路径")
    database.set_defaults(func=command_load_db)

    quality = subparsers.add_parser(
        "quality-report", help="生成JSON和Markdown数据质量报告"
    )
    quality.set_defaults(func=command_quality)

    status = subparsers.add_parser("status", help="查看凭证、运行时和阶段文件状态")
    status.set_defaults(func=command_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    ensure_data_directories()
    configure_logging(args.verbose)
    try:
        result = args.func(args)
        _json_print(result)
        return 0
    except CredentialError as exc:
        LOGGER.error("%s", exc)
        print(f"\n需要用户操作：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        LOGGER.exception("命令执行失败")
        print(f"\n执行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
