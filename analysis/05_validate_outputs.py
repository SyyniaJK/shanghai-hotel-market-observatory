from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from shanghai_hotel_data.research import (
    ANALYSIS_DIR,
    CHART_CATALOG_FILE,
    MODEL_FIT_FILE,
    _atomic_write_csv,
    _atomic_write_json,
    _json_safe,
)
from shanghai_hotel_data.settings import DATA_DIR
from shanghai_hotel_data.utils import configure_console_encoding
from shanghai_hotel_data.web_export import validate_web_exports


def validate_outputs(*, confirm_visual_qa: bool = False) -> dict[str, object]:
    findings_path = ANALYSIS_DIR / "validated_research_findings.json"
    manifest_path = ANALYSIS_DIR / "analysis_manifest.json"
    findings = json.loads(findings_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    panel = pd.read_csv(
        ANALYSIS_DIR / "hotel_date_panel.csv",
        dtype={"flyai_shid": "string"},
    )
    catalog = pd.read_csv(ANALYSIS_DIR / CHART_CATALOG_FILE)
    fits = pd.read_csv(ANALYSIS_DIR / MODEL_FIT_FILE)
    vif = pd.read_csv(ANALYSIS_DIR / "model_b_vif.csv")
    sensitivity_checks = pd.read_csv(
        ANALYSIS_DIR / "sensitivity_check_summary.csv"
    )
    sensitivity_fits = pd.read_csv(
        ANALYSIS_DIR / "sensitivity_model_fits.csv"
    )
    web_validation = validate_web_exports()

    key_columns = [
        "attraction_id",
        "checkin_date",
        "flyai_shid",
    ]
    checks: dict[str, bool] = {
        "five_research_questions": len(findings["questions"]) == 5,
        "formal_observations_3611": len(panel) == 3611,
        "formal_key_unique": not panel.duplicated(key_columns).any(),
        "prices_positive": panel["display_price"].gt(0).all(),
        "twelve_chart_contracts": len(catalog) == 12,
        "ten_final_core_figures": catalog["frontend_decision"]
        .isin(["core", "core_methodology"])
        .sum()
        == 10,
        "seven_successful_models": (
            len(fits) == 7 and fits["status"].eq("success").all()
        ),
        "all_model_designs_full_rank": fits["design_columns"]
        .eq(fits["design_rank"])
        .all(),
        "model_b_vif_below_5": vif["vif"].lt(5).all(),
        "twelve_sensitivity_checks_completed": (
            len(sensitivity_checks) == 12
        ),
        "sensitivity_model_designs_full_rank": sensitivity_fits[
            "design_columns"
        ]
        .eq(sensitivity_fits["design_rank"])
        .all(),
        "web_json_package_valid": (
            web_validation["status"] == "passed"
            and web_validation["files_validated"] == 10
        ),
        "rating_claim_downgraded": any(
            item["claim"] == "高德评分与价格稳定正相关"
            and item["action"] == "removed_from_headline"
            for item in findings["removed_or_downgraded_claims"]
        ),
        "price_visibility_excluded_from_main_story": (
            catalog.loc[
                catalog["chart_id"].eq(
                    "08_price_visibility_relationship"
                ),
                "frontend_decision",
            ]
            .eq("exclude_from_frontend_main_story")
            .all()
        ),
        "manifest_excludes_transient_logs": not any(
            str(path).lower().endswith(".log")
            for path in manifest["files"]
        ),
    }

    image_checks: list[dict[str, object]] = []
    for row in catalog.itertuples(index=False):
        output = DATA_DIR / Path(str(row.output_path))
        exists = output.exists()
        width = height = 0
        if exists:
            with Image.open(output) as image:
                image.verify()
            with Image.open(output) as image:
                width, height = image.size
        image_checks.append(
            {
                "chart_id": row.chart_id,
                "exists": exists,
                "width": width,
                "height": height,
                "sufficient_resolution": width >= 1600 and height >= 900,
            }
        )
    checks["all_images_exist_and_have_sufficient_resolution"] = all(
        item["exists"] and item["sufficient_resolution"]
        for item in image_checks
    )

    if confirm_visual_qa:
        catalog["visual_qa_status"] = (
            "manual_inspection_passed_2026-07-26"
        )
        _atomic_write_csv(catalog, ANALYSIS_DIR / CHART_CATALOG_FILE)

    report: dict[str, object] = {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "manual_visual_qa_confirmed": confirm_visual_qa,
        "image_checks": image_checks,
        "web_validation": web_validation,
        "important_boundaries": findings["required_caveats"],
    }
    _atomic_write_json(
        report,
        ANALYSIS_DIR / "validation_report.json",
    )
    return report


def main() -> int:
    configure_console_encoding()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--confirm-visual-qa",
        action="store_true",
        help="仅在人工逐图检查后写入视觉验收状态",
    )
    args = parser.parse_args()
    report = validate_outputs(
        confirm_visual_qa=bool(args.confirm_visual_qa)
    )
    print(
        json.dumps(
            _json_safe(report),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
