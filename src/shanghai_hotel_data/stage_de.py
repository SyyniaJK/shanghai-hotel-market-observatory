from __future__ import annotations

from typing import Any

from .research import load_analysis_config
from .research_charts import build_core_figures
from .result_validation import validate_research_results
from .web_export import export_web_data


def run_stage_de() -> dict[str, Any]:
    validation = validate_research_results()
    figures = build_core_figures(load_analysis_config())
    web = export_web_data()
    return {
        "stage_d": {
            "result_validation": validation,
            "figures": figures,
        },
        "stage_e": web,
    }
