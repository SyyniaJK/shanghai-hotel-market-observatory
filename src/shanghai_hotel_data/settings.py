from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"


class ConfigurationError(RuntimeError):
    """配置缺失或不合法。"""


class CredentialError(ConfigurationError):
    """运行实时API所需的密钥尚未配置。"""


@dataclass(frozen=True)
class Credentials:
    amap_key: str | None
    flyai_api_key: str | None

    def require_amap(self) -> str:
        if not self.amap_key:
            raise CredentialError(
                "缺少 AMAP_KEY。请复制 .env.example 为 .env，按 docs/API从零入门教程.md 申请并填写。"
            )
        return self.amap_key

    def require_flyai(self) -> str:
        if not self.flyai_api_key:
            raise CredentialError(
                "缺少 FLYAI_API_KEY。请在项目 .env 中填写飞猪AI Key，"
                "不要把Key写入命令参数、日志或Git。"
            )
        return self.flyai_api_key


def load_credentials() -> Credentials:
    load_dotenv(PROJECT_ROOT / ".env")
    return Credentials(
        amap_key=os.getenv("AMAP_KEY") or None,
        flyai_api_key=os.getenv("FLYAI_API_KEY") or None,
    )


def load_project_config() -> dict[str, Any]:
    path = CONFIG_DIR / "project.json"
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(f"无法读取项目配置 {path}: {exc}") from exc


def ensure_data_directories() -> None:
    for name in ("raw", "interim", "processed", "quarantine", "logs", "archive"):
        (DATA_DIR / name).mkdir(parents=True, exist_ok=True)
