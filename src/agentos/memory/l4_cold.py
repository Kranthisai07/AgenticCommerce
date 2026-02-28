"""
memory/l4_cold.py — Cold storage archive (L4 memory tier).

Stores old tool audit records as newline-delimited JSON (JSONL) files,
one file per calendar day.  Accessed by MemoryPromoter (archival) and
optionally by audit tooling (read).

Files live in: cold_dir/YYYY-MM-DD.jsonl
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class L4ColdStore:
    """JSONL-based cold archive for aged-out L3 tool audit records."""

    def __init__(self, cold_dir: Path) -> None:
        self._cold_dir = cold_dir

    def archive(self, records: list[dict[str, Any]]) -> None:
        """Append records to today's JSONL archive file."""
        if not records:
            return
        self._cold_dir.mkdir(parents=True, exist_ok=True)
        today = date.today().isoformat()
        archive_path = self._cold_dir / f"{today}.jsonl"
        with archive_path.open("a", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, default=str) + "\n")
        logger.info("l4_archived", count=len(records), date=today)

    def read(self, date_str: str) -> list[dict[str, Any]]:
        """Read all records from a given day's archive."""
        archive_path = self._cold_dir / f"{date_str}.jsonl"
        if not archive_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with archive_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def list_archives(self) -> list[str]:
        """Return sorted list of archive date strings (YYYY-MM-DD)."""
        if not self._cold_dir.exists():
            return []
        return sorted(p.stem for p in self._cold_dir.glob("*.jsonl"))
