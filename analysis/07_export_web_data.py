from __future__ import annotations

import json

from shanghai_hotel_data.utils import configure_console_encoding
from shanghai_hotel_data.web_export import export_web_data


if __name__ == "__main__":
    configure_console_encoding()
    print(
        json.dumps(
            export_web_data(),
            ensure_ascii=False,
            indent=2,
        )
    )
