"""Private JSONL logs under CVT_DATA_DIR/logs (full detail, never committed)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path


def log_event(logs_dir: Path, name: str, stage: str, status: str, **fields) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "stage": stage,
        "status": status,
        **fields,
    }
    with open(logs_dir / f"{name}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
