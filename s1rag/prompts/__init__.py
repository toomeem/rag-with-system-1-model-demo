"""Versioned prompt templates. A template's file name is the version recorded with each result."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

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


class QuestionTemplate(BaseModel):
    """One question for a decision model. The name and instructions may hold fields, such as a passage number."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["predicate", "choice"]
    name: str
    instructions: str
    # A choice question's options, each with what it means. Empty for a yes/no question.
    choices: dict[str, str] = {}

    def question(self, **fields: str) -> dict[str, object]:
        """The question as a decision call takes it."""
        question: dict[str, object] = {
            "type": self.type,
            "name": self.name.format(**fields),
            "instructions": self.instructions.format(**fields),
        }
        if self.type == "choice":
            question["choices"] = [{"value": value, "description": meaning} for value, meaning in self.choices.items()]
        return question


class DecisionPrompt(BaseModel):
    """The text a decision model judges, and the questions it answers about it.

    One text rather than system and user messages: OpenRouter's decisions API rejects system messages.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    input: str
    questions: tuple[QuestionTemplate, ...]

    def input_text(self, **fields: str) -> str:
        return self.input.format(**fields)


def load_prompt(version: str) -> Prompt:
    return Prompt(version=version, **_read_template(version))


def load_decision_prompt(version: str) -> DecisionPrompt:
    return DecisionPrompt(version=version, **_read_template(version))


def _read_template(version: str) -> dict[str, object]:
    path = _PROMPT_DIR / f"{version}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))
