"""Review drafted questions: accept, edit the reference answer, or reject; label difficulty and spoilers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.text import Text

from s1rag.config import REPO_ROOT, Settings
from s1rag.evals.gen_questions import (
    DRAFTS_PATH,
    QuestionDraft,
    category_quotas,
)
from s1rag.ingest.extract import extract_markdown
from s1rag.ingest.snapshot import html_path_for_url
from s1rag.jsonl import append_jsonl, read_models
from s1rag.schemas import Question, QuestionCategory

ACCEPTED_TARGET = 150
REJECTED_PATH = REPO_ROOT / "s1rag" / "data" / "rejected_drafts.txt"

Action = Literal["accept", "edit", "reject", "quit"]
_ACTION_KEYS: dict[str, Action | Literal["view"]] = {
    "a": "accept",
    "e": "edit",
    "r": "reject",
    "v": "view",
    "q": "quit",
}


def open_quotas(accepted: list[Question]) -> dict[QuestionCategory, int]:
    """How many more questions each category can take before the set reaches ACCEPTED_TARGET."""
    counts = Counter(question.category for question in accepted)
    return {category: quota - counts[category] for category, quota in category_quotas(ACCEPTED_TARGET).items()}


def pending_drafts(drafts: list[QuestionDraft], rejected: set[str], accepted: list[Question]) -> list[QuestionDraft]:
    """Drafts not yet decided whose category still has room, in draft order."""
    decided = rejected | {question.id for question in accepted}
    quotas = open_quotas(accepted)
    return [draft for draft in drafts if draft.id not in decided and quotas[draft.category] > 0]


def accepted_question(
        draft: QuestionDraft,
        reference_answer: str,
        difficulty: Literal["easy", "hard"],
        spoiler: bool,
) -> Question:
    return Question(
        id=draft.id,
        question=draft.question,
        reference_answer=reference_answer,
        source_urls=draft.source_urls,
        category=draft.category,
        difficulty=difficulty,
        spoiler=spoiler,
    )


def read_rejected(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def append_rejected(draft_id: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(draft_id + "\n")


def review_drafts_interactively(settings: Settings, console: Console) -> int:
    """Walk the pending drafts until the set is full, the drafts run out, or the reviewer quits.

    Each decision is written at once, so quitting loses nothing. Returns the number accepted so far.
    """
    path = settings.runs.questions
    drafts = read_models(DRAFTS_PATH, QuestionDraft)
    rejected = read_rejected(REJECTED_PATH)
    accepted = read_models(path, Question)
    while len(accepted) < ACCEPTED_TARGET:
        pending = pending_drafts(drafts, rejected, accepted)
        if not pending:
            break
        draft = pending[0]
        console.print(_draft_panel(draft, accepted, len(pending)))
        action = _ask_action_showing_pages(draft, console)
        if action == "quit":
            break
        if action == "reject":
            append_rejected(draft.id, REJECTED_PATH)
            rejected.add(draft.id)
            continue
        question = _ask_labels(draft, edit=action == "edit")
        append_jsonl(path, question)
        accepted.append(question)
    return len(accepted)


def _draft_panel(draft: QuestionDraft, accepted: list[Question], pending: int) -> Panel:
    room = ", ".join(f"{category} {left}" for category, left in open_quotas(accepted).items())
    body = "\n".join(
        [
            f"Q: {draft.question}",
            "",
            f"A: {draft.reference_answer}",
            "",
            *draft.source_urls,
            "",
            f"Accepted {len(accepted)}/{ACCEPTED_TARGET}. Room left: {room}. Pending drafts: {pending}.",
        ]
    )
    # Text, not str: rich would read [brackets] in a draft as markup.
    return Panel(Text(body), title=Text(f"{draft.id} · {draft.category}"))


def _ask_action_showing_pages(draft: QuestionDraft, console: Console) -> Action:
    """Ask until the reviewer decides. Viewing the snapshot pages prints them and asks again."""
    while True:
        # Text, not str: rich would read [a] as markup and print "ccept".
        key = Prompt.ask(Text("[a]ccept [e]dit answer [r]eject [v]iew pages [q]uit"), choices=list(_ACTION_KEYS))
        action = _ACTION_KEYS[key]
        if action != "view":
            return action
        for url in draft.source_urls:
            console.print(Panel(Markdown(_snapshot_markdown(url)), title=Text(url)))


def _snapshot_markdown(url: str) -> str:
    """The page as the snapshot saved it, which may differ from the live wiki."""
    path = html_path_for_url(url)
    if not path.is_file():
        return f"(not in the snapshot: {url})"
    return extract_markdown(path.read_bytes(), url) or "(no text extracted)"


def _ask_labels(draft: QuestionDraft, *, edit: bool) -> Question:
    # The scope cap allows an edit only to fix a wrong reference answer, so the question text is not editable.
    reference_answer = Prompt.ask("Reference answer",
                                  default=draft.reference_answer) if edit else draft.reference_answer
    difficulty = Prompt.ask("Difficulty", choices=["easy", "hard"])
    spoiler = Confirm.ask("Spoiler?")
    return accepted_question(draft, reference_answer, difficulty, spoiler)
