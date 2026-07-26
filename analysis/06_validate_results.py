from __future__ import annotations

import json

from shanghai_hotel_data.result_validation import (
    validate_research_results,
)
from shanghai_hotel_data.utils import configure_console_encoding


if __name__ == "__main__":
    configure_console_encoding()
    print(
        json.dumps(
            validate_research_results(),
            ensure_ascii=False,
            indent=2,
        )
    )
