from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

from .settings import DATA_DIR, ensure_data_directories
from .utils import compact_timestamp, iso_timestamp, write_json


LOGGER = logging.getLogger("shanghai_hotel_data")


def configure_logging(verbose: bool = False) -> None:
    ensure_data_directories()
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                DATA_DIR / "logs" / "pipeline.log", encoding="utf-8"
            ),
        ],
        force=True,
    )
    # 高德Key位于GET查询参数中；即使启用--verbose，也禁止HTTP库打印完整URL。
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests.packages.urllib3").setLevel(logging.WARNING)


def new_run_id(prefix: str) -> str:
    return f"{prefix}_{compact_timestamp()}_{uuid4().hex[:8]}"


def save_raw_json(
    source: str,
    operation: str,
    payload: Any,
    *,
    run_id: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    collected_at = iso_timestamp()
    directory = DATA_DIR / "raw" / source / collected_at[:10]
    # Windows系统时钟在极短间隔内可能返回相同的微秒时间戳；附加随机短ID，
    # 避免同一批次连续请求保存原始响应时发生文件名冲突。
    filename = (
        f"{operation}_{run_id}_{compact_timestamp()}_{uuid4().hex[:8]}.json"
    )
    path = directory / filename
    envelope = {
        "source": source,
        "operation": operation,
        "run_id": run_id,
        "collected_at": collected_at,
        "metadata": metadata or {},
        "payload": payload,
    }
    write_json(path, envelope)
    return path


@dataclass
class RunRecord:
    run_id: str
    operation: str
    started_at: str
    finished_at: str | None = None
    status: str = "running"
    success_count: int = 0
    empty_count: int = 0
    error_count: int = 0
    retry_count: int = 0
    duration_seconds: float | None = None
    error_message: str | None = None


class RunTracker:
    def __init__(self, operation: str):
        self.record = RunRecord(
            run_id=new_run_id(operation.replace("-", "_")),
            operation=operation,
            started_at=iso_timestamp(),
        )
        self._started = perf_counter()
        self._retry_counter: Callable[[], int] | None = None

    @property
    def run_id(self) -> str:
        return self.record.run_id

    def track_retries(self, client: Any) -> None:
        """Attach an API client's cumulative retry counter to this run."""
        initial = int(getattr(client, "retry_count", 0))
        self._retry_counter = lambda: max(
            int(getattr(client, "retry_count", 0)) - initial, 0
        )

    def finish(self, status: str = "success", error: Exception | None = None) -> None:
        if self._retry_counter is not None:
            self.record.retry_count = self._retry_counter()
        self.record.finished_at = iso_timestamp()
        self.record.status = status
        self.record.duration_seconds = round(perf_counter() - self._started, 3)
        if error:
            self.record.error_message = str(error)
            self.record.error_count += 1
        output = DATA_DIR / "logs" / f"{self.run_id}.json"
        if not output.exists():
            write_json(output, asdict(self.record))

    def __enter__(self) -> "RunTracker":
        LOGGER.info("开始任务 %s (%s)", self.record.operation, self.run_id)
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc is None:
            self.finish("success")
            LOGGER.info("任务完成 %s", self.run_id)
        else:
            self.finish("failed", exc)
            LOGGER.error("任务失败 %s: %s", self.run_id, exc)
        return False


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
