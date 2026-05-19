from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


REQUIRED_FIELDS = {
    "subject",
    "relation",
    "object",
    "forward_query",
    "inverse_query",
    "answer_id",
}


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
    return rows


def validate_records(records: Iterable[dict]) -> list[str]:
    errors = []
    for idx, row in enumerate(records):
        missing = REQUIRED_FIELDS.difference(row)
        if missing:
            errors.append(f"row {idx}: missing {sorted(missing)}")
        if "answer_id" in row and not isinstance(row["answer_id"], str):
            errors.append(f"row {idx}: answer_id must be a string")
    return errors

