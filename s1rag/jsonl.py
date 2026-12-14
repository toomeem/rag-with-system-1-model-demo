"""Shared JSONL read, append, and atomic-write helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

ModelT = TypeVar("ModelT", bound=BaseModel)


def read_jsonl(path: Path) -> list[dict]:
    """Read non-empty JSON lines from `path`, returning [] if missing."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_models(path: Path, model_cls: type[ModelT]) -> list[ModelT]:
    """Read and validate each JSON line in `path` as `model_cls`."""
    return [model_cls.model_validate(row) for row in read_jsonl(path)]


def append_jsonl(path: Path, item: dict | BaseModel) -> None:
    """Append one dict or Pydantic model as a JSON line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = item.model_dump_json() if isinstance(item, BaseModel) else json.dumps(item, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_jsonl(path: Path, items: Iterable[dict | BaseModel]) -> None:
    """Atomically write dicts or Pydantic models as JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        (item.model_dump_json() if isinstance(item, BaseModel) else json.dumps(item, ensure_ascii=False)) + "\n"
        for item in items
    ]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(path)
