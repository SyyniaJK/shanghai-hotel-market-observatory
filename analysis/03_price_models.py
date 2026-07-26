from __future__ import annotations

import json

from shanghai_hotel_data.research import run_research_analysis
from shanghai_hotel_data.utils import configure_console_encoding


if __name__ == "__main__":
    configure_console_encoding()
    result = run_research_analysis(stage="price-models")
    print(json.dumps(result, ensure_ascii=False, indent=2))
