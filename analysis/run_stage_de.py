from __future__ import annotations

import json

from shanghai_hotel_data.stage_de import run_stage_de
from shanghai_hotel_data.utils import configure_console_encoding


if __name__ == "__main__":
    configure_console_encoding()
    print(json.dumps(run_stage_de(), ensure_ascii=False, indent=2))
