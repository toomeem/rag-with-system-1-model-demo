"""Versioned prompt templates. A template's file name is the version recorded with each result."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

_PROMPT_DIR = Path(__file__).resolve().parent


class Prompt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    system: str
    user: str

    def messages(self, **fields: str) -> list[dict[str, str]]:
        """Chat messages with the fields filled into both templates."""
        return [
            {"role": "system", "content": self.system.format(**fields)},
            {"role": "user", "content": self.user.format(**fields)},
        ]


def load_prompt(version: str) -> Prompt:
    path = _PROMPT_DIR / f"{version}.yaml"
    return Prompt(version=version, **yaml.safe_load(path.read_text(encoding="utf-8")))
