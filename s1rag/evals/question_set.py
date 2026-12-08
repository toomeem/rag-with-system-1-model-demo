"""Read and write the reviewed question set, data/questions.jsonl."""

from __future__ import annotations

from pathlib import Path

from s1rag.schemas import Question


def read_questions(path: Path) -> list[Question]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Question.model_validate_json(line) for line in lines if line.strip()]


def append_question(question: Question, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(question.model_dump_json() + "\n")


def write_questions(questions: list[Question], path: Path) -> None:
    """Replace the file. Written aside first, so a crash cannot leave half a question set."""
    staged = path.with_suffix(".jsonl.tmp")
    staged.write_text("".join(question.model_dump_json() + "\n" for question in questions), encoding="utf-8")
    staged.replace(path)
