from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

from .analysis import build_analysis_views
from .amap import AmapClient, parse_pois
from .cleaning import clean_search_data
from .database import load_database
from .enrichment import enrich_accessibility, enrich_hotels_amap
from .flyai import FlyAIClient, parse_hotel_search_response
from .poi_pipeline import collect_attractions
from .price_pipeline import (
    archive_legacy_data,
    collect_study,
    load_query_blocks,
    load_target_dates,
    validate_future_dates,
    validate_study_label,
)
from .quality import build_quality_report
from .research import run_research_analysis
from .result_validation import validate_research_results
from .stage_de import run_stage_de
from .web_export import export_web_data
from .settings import (
    CredentialError,
    DATA_DIR,
    PROJECT_ROOT,
    ensure_data_directories,
    load_credentials,
    load_project_config,
)
from .storage import RunTracker, configure_logging, save_raw_json
from .utils import compact_timestamp, configure_console_encoding


LOGGER = logging.getLogger("shanghai_hotel_data")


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


def _default_study_label(config: dict[str, object]) -> str:
    return validate_study_label(
        str(config.get("default_study_label", "cross_section_2026_summer"))
    )


def _local_flyai_bundle() -> Path:
    return (
        PROJECT_ROOT
        / "node_modules"
        / "@fly-ai"
        / "flyai-cli"
        / "dist"
        / "flyai-bundle.cjs"
    )


def _runtime_preflight(*, require_amap: bool) -> dict[str, bool]:
    credentials = load_credentials()
    if require_amap:
        credentials.require_amap()
    credentials.require_flyai()
    node_ready = bool(shutil.which("node"))
    flyai_ready = _local_flyai_bundle().exists()
    if not node_ready:
        raise RuntimeError("找不到 node.exe，请先安装 Node.js 18 或更高版本。")
    if not flyai_ready:
        raise RuntimeError(
            "缺少项目本地飞猪AI CLI，请先在项目目录运行 npm.cmd install。"
        )
    return {
        "node_on_path": node_ready,
        "project_local_flyai_cli_installed": flyai_ready,
        "amap_key_configured": bool(credentials.amap_key),
        "flyai_api_key_configured": bool(credentials.flyai_api_key),
    }


def _attractions_ready(config: dict[str, object]) -> bool:
    path = DATA_DIR / "processed" / "attractions.csv"
    if not path.exists():
        return False
    try:
        frame = pd.read_csv(path, dtype=str)
    except (OSError, pd.errors.ParserError):
        return False
    expected = {
        str(item["attraction_id"])
        for item in config.get("attractions", [])
        if isinstance(item, dict) and item.get("attraction_id")
    }
    actual = (
        set(frame["attraction_id"].dropna().astype(str))
        if "attraction_id" in frame
        else set()
    )
    return len(frame) == len(expected) == 6 and actual == expected


def _enable_overnight_log(study_label: str) -> Path:
    path = (
        DATA_DIR
        / "logs"
        / f"overnight_{study_label}_{compact_timestamp()}.log"
    )
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    return path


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
            "message": "高德Key有效；测试响应已保存，日志中不记录Key。",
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
            sort="distance_asc",
            hotel_stars="",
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
                "query_sort": "distance_asc",
                "hotel_stars_filter": "",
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
                "飞猪AI Key、本地CLI、JSON结构和展示价格字段均验证通过。"
                if ready
                else "调用完成，但没有解析到带展示价格的酒店；暂不要开始批量采集。"
            ),
            "attraction": attraction["name"],
            "checkin_date": checkin.isoformat(),
            "hotel_count": len(rows),
            "priced_hotel_count": priced_rows,
            "missing_shid_count": missing_shids,
            "formal_csv_modified": False,
        }


def _legacy_data_present() -> bool:
    return any(
        path.exists()
        for path in (
            DATA_DIR / "interim" / "search_observations_raw.csv",
            DATA_DIR / "interim" / "flyai_runs",
            DATA_DIR / "processed" / "search_changes.csv",
        )
    )


def _prepare_new_study(config: dict[str, object]) -> dict[str, object]:
    archive_result = archive_legacy_data()
    ensure_data_directories()
    attractions_collected = False
    if not _attractions_ready(config):
        collect_attractions(_amap_client(), config)
        attractions_collected = True
    return {
        "archive": archive_result,
        "attractions_collected": attractions_collected,
    }


def command_collect_study(args: argparse.Namespace) -> dict[str, object]:
    config = load_project_config()
    study_label = validate_study_label(
        args.study_label or _default_study_label(config)
    )
    require_amap = not _attractions_ready(config) or _legacy_data_present()
    runtime = _runtime_preflight(require_amap=require_amap)
    preparation = _prepare_new_study(config)
    if preparation["archive"]["archived"]:
        configure_logging(args.verbose)
    dates = Path(args.target_dates).resolve() if args.target_dates else None
    result = collect_study(
        _flyai_client(),
        config,
        study_label=study_label,
        target_dates_path=dates,
    )
    return {
        **result,
        "runtime": runtime,
        "preparation": preparation,
    }


def command_run_overnight(args: argparse.Namespace) -> dict[str, object]:
    config = load_project_config()
    study_label = validate_study_label(
        args.study_label or _default_study_label(config)
    )
    require_amap = not _attractions_ready(config) or _legacy_data_present()
    runtime = _runtime_preflight(require_amap=require_amap)
    preparation = _prepare_new_study(config)
    if preparation["archive"]["archived"]:
        configure_logging(args.verbose)
    overnight_log = _enable_overnight_log(study_label)
    LOGGER.info("夜间采集日志：%s", overnight_log)
    collection = collect_study(
        _flyai_client(),
        config,
        study_label=study_label,
    )
    cleaned = clean_search_data()
    database = load_database()
    quality = build_quality_report(study_label=study_label)
    target_met = (
        int(cleaned["canonical_priced_observations"])
        >= int(config.get("target_priced_observations", 1500))
    )
    exit_code = 0 if target_met and quality["status"] == "passed" else 3
    return {
        "study_label": study_label,
        "status": "passed" if exit_code == 0 else "needs_attention",
        "runtime": runtime,
        "preparation": preparation,
        "collection": collection,
        "cleaning": cleaned,
        "database": database,
        "quality_report_status": quality["status"],
        "overnight_log": str(overnight_log),
        "_exit_code": exit_code,
    }


def command_clean(args: argparse.Namespace) -> dict[str, object]:
    return clean_search_data()


def command_load_db(args: argparse.Namespace) -> dict[str, int | str]:
    path = Path(args.database).resolve() if args.database else None
    return load_database(path)


def command_quality(args: argparse.Namespace) -> dict[str, object]:
    return build_quality_report(study_label=args.study_label)


def command_enrich_hotels_amap(args: argparse.Namespace) -> dict[str, object]:
    return enrich_hotels_amap(
        _amap_client(),
        load_project_config(),
        review_only=bool(args.review_only),
        include_nearby=not bool(args.no_nearby),
        force=bool(args.force),
        limit=args.limit,
        shids=args.shid,
    )


def command_enrich_accessibility(args: argparse.Namespace) -> dict[str, object]:
    return enrich_accessibility(
        _amap_client(),
        load_project_config(),
        force=bool(args.force),
        limit=args.limit,
        shids=args.shid,
    )


def command_build_analysis(args: argparse.Namespace) -> dict[str, object]:
    return build_analysis_views()


def command_research_analysis(args: argparse.Namespace) -> dict[str, object]:
    return run_research_analysis(stage=args.stage)


def command_validate_results(args: argparse.Namespace) -> dict[str, object]:
    return validate_research_results()


def command_export_web_data(args: argparse.Namespace) -> dict[str, object]:
    return export_web_data()


def command_complete_stage_de(args: argparse.Namespace) -> dict[str, object]:
    return run_stage_de()


def command_status(args: argparse.Namespace) -> dict[str, object]:
    credentials = load_credentials()
    config = load_project_config()
    target_dates = load_target_dates()
    blocks = load_query_blocks(config)
    files: dict[str, dict[str, int | bool]] = {}
    for relative in (
        "processed/attractions.csv",
        "interim/search_exposures_raw.csv",
        "processed/search_exposures.csv",
        "processed/hotels.csv",
        "processed/search_observations.csv",
        "processed/attraction_date_summary.csv",
        "processed/query_blocks.csv",
        "processed/hotel_price_summary.csv",
        "processed/hotel_attraction_visibility_summary.csv",
        "analysis/analysis_manifest.json",
        "analysis/research_findings.md",
        "analysis/chart_catalog.csv",
        "analysis/model_fit_summary.csv",
        "analysis/result_validation_report.json",
        "analysis/validated_research_findings.json",
        "analysis/sensitivity_check_summary.csv",
        "web/metadata.json",
        "web/overview.json",
        "interim/amap_hotel_enrichment.csv",
        "interim/amap_hotel_match_review.csv",
        "interim/enrichment_runs/amap_hotel_enrichment.json",
        "shanghai_hotel_prices.sqlite",
    ):
        path = DATA_DIR / relative
        files[relative] = {
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() else 0,
        }
    manifests: dict[str, object] = {}
    manifest_dir = DATA_DIR / "interim" / "study_runs"
    if manifest_dir.exists():
        for path in sorted(manifest_dir.glob("*.json")):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            block_values = list((value.get("blocks") or {}).values())
            manifests[path.stem] = {
                "status": value.get("status"),
                "completed_blocks": sum(
                    item.get("status") == "finalized" for item in block_values
                ),
                "canonical_priced_observations": value.get(
                    "canonical_priced_observations", 0
                ),
                "risk_control_events": value.get("risk_control_events", 0),
            }
    expected_contexts = len(config["attractions"]) * len(target_dates)
    max_per_query = int(config.get("flyai_max_results_per_query", 10))
    return {
        "credentials": {
            "amap_key_configured": bool(credentials.amap_key),
            "flyai_api_key_configured": bool(credentials.flyai_api_key),
        },
        "runtime": {
            "node_on_path": bool(shutil.which("node")),
            "project_local_flyai_cli_installed": _local_flyai_bundle().exists(),
        },
        "collection_plan": {
            "study_mode": "single_wave_multi_strategy_cross_section",
            "default_study_label": _default_study_label(config),
            "attractions": len(config["attractions"]),
            "target_dates": len(target_dates),
            "query_blocks": len(blocks),
            "contexts_per_block": expected_contexts,
            "maximum_exposures_per_block": expected_contexts * max_per_query,
            "target_priced_observations": int(
                config.get("target_priced_observations", 1500)
            ),
            "study_runs": manifests,
        },
        "files": files,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hotel-data",
        description=(
            "上海6个景区、42个入住日期的酒店搜索展示价与"
            "搜索可见性横截面数据工程"
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="输出调试日志")
    subparsers = parser.add_subparsers(dest="command", required=True)

    test_amap = subparsers.add_parser("test-amap", help="验证高德Web服务Key")
    test_amap.add_argument("--keyword", default="上海博物馆")
    test_amap.set_defaults(func=command_test_amap)

    attractions = subparsers.add_parser(
        "collect-attractions", help="用高德采集6个研究景点"
    )
    attractions.set_defaults(func=command_collect_attractions)

    test_flyai = subparsers.add_parser(
        "test-flyai", help="用一个景点和一个日期验证飞猪AI搜索"
    )
    test_flyai.add_argument("--target-dates", help="自定义入住日期CSV路径")
    test_flyai.set_defaults(func=command_test_flyai)

    collect = subparsers.add_parser(
        "collect-study",
        help="创建或恢复单轮多策略研究，按完整采集块运行至达到1500条",
    )
    collect.add_argument(
        "--study-label",
        help="研究标签；默认 cross_section_2026_summer",
    )
    collect.add_argument("--target-dates", help="自定义入住日期CSV路径")
    collect.set_defaults(func=command_collect_study)

    overnight = subparsers.add_parser(
        "run-overnight",
        help="自动归档、采集、清洗、入库并生成质量报告",
    )
    overnight.add_argument(
        "--study-label",
        help="研究标签；默认 cross_section_2026_summer",
    )
    overnight.set_defaults(func=command_run_overnight)

    clean = subparsers.add_parser(
        "clean", help="清洗曝光并生成跨排序去重正式观测"
    )
    clean.set_defaults(func=command_clean)

    database = subparsers.add_parser("load-db", help="重建并加载SQLite数据库")
    database.add_argument("--database", help="自定义SQLite路径")
    database.set_defaults(func=command_load_db)

    quality = subparsers.add_parser(
        "quality-report", help="生成JSON和Markdown数据质量报告"
    )
    quality.add_argument(
        "--study-label",
        help="研究标签；默认读取 project.json",
    )
    quality.set_defaults(func=command_quality)

    enrich_hotels = subparsers.add_parser(
        "enrich-hotels-amap",
        help="匹配高德酒店POI并采集质量、商圈和周边POI字段",
    )
    enrich_hotels.add_argument(
        "--review-only",
        action="store_true",
        help="只搜索候选并生成复核文件，不采集周边POI",
    )
    enrich_hotels.add_argument(
        "--no-nearby",
        action="store_true",
        help="完成酒店匹配但暂不采集酒店、餐饮和便利店计数",
    )
    enrich_hotels.add_argument(
        "--force",
        action="store_true",
        help="重新请求已处理酒店；会消耗额外高德配额",
    )
    enrich_hotels.add_argument(
        "--limit",
        type=int,
        help="本次最多处理的酒店数，用于小批量验证",
    )
    enrich_hotels.add_argument(
        "--shid",
        action="append",
        help="只处理指定 flyai_shid；可重复传入",
    )
    enrich_hotels.set_defaults(func=command_enrich_hotels_amap)

    accessibility = subparsers.add_parser(
        "enrich-accessibility",
        help="采集地铁便利度并计算酒店到景点的高德直线距离",
    )
    accessibility.add_argument(
        "--force",
        action="store_true",
        help="重新请求已处理酒店；会消耗额外高德配额",
    )
    accessibility.add_argument(
        "--limit",
        type=int,
        help="本次最多处理的酒店数，用于小批量验证",
    )
    accessibility.add_argument(
        "--shid",
        action="append",
        help="只处理指定 flyai_shid；可重复传入",
    )
    accessibility.set_defaults(func=command_enrich_accessibility)

    analysis = subparsers.add_parser(
        "build-analysis",
        help="生成酒店价格波动与分查询块搜索可见性分析视图",
    )
    analysis.set_defaults(func=command_build_analysis)

    research = subparsers.add_parser(
        "research-analysis",
        help="Run the stage A-C research analysis and generate the first nine figures",
    )
    research.add_argument(
        "--stage",
        choices=["all", "prepare", "eda", "price-models", "visibility"],
        default="all",
        help="Analysis stage to run; defaults to the full workflow",
    )
    research.set_defaults(func=command_research_analysis)

    validation = subparsers.add_parser(
        "validate-results",
        help="Run the 12 stage-D sensitivity checks and validate conclusions",
    )
    validation.set_defaults(func=command_validate_results)

    web_export = subparsers.add_parser(
        "export-web-data",
        help="Export the strict stage-E JSON data package under data/web",
    )
    web_export.set_defaults(func=command_export_web_data)

    stage_de = subparsers.add_parser(
        "complete-stage-de",
        help="Run stage D validation, final figures, and stage E JSON export",
    )
    stage_de.set_defaults(func=command_complete_stage_de)

    status = subparsers.add_parser(
        "status", help="查看凭证、运行时、采集计划和阶段文件状态"
    )
    status.set_defaults(func=command_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_console_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    ensure_data_directories()
    configure_logging(args.verbose)
    try:
        result = args.func(args)
        exit_code = (
            int(result.pop("_exit_code", 0))
            if isinstance(result, dict)
            else 0
        )
        _json_print(result)
        return exit_code
    except CredentialError as exc:
        LOGGER.error("%s", exc)
        print(f"\n需要用户操作：{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        LOGGER.warning("用户中断；已完成场景保留在研究清单中，可用同一命令续跑。")
        print(
            "\n采集已中断。重新运行同一命令和研究标签即可从断点继续。",
            file=sys.stderr,
        )
        return 130
    except Exception as exc:
        LOGGER.exception("命令执行失败")
        print(f"\n执行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
