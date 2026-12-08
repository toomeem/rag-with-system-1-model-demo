"""S1 chunk repair: S1 judges each flagged chunk, and code acts on its answers.

S1 answers questions; it writes no text. Every repair here joins, cuts or removes text the page already had.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace

from s1rag.config import Settings
from s1rag.ingest.chunk import (
    MAX_TOKENS,
    SECTION_SEPARATOR,
    Chunk,
    link_neighbors,
    split_chunk_id,
    token_count,
)
from s1rag.ingest.quality import SHORT_TOKENS, is_banner_line, is_prose
from s1rag.llm.cache import decide_cached
from s1rag.llm.client import MAX_DECISION_QUESTIONS, YES_PROBABILITY, Choice, Decision
from s1rag.prompts import load_decision_prompt
from s1rag.schemas import ChunkVerdict, QcFlag, RepairAction

PROMPT_VERSION = "repair_v1"
# A clean that removes more than this share of the tokens is not trusted to have removed only chrome. Lines the QC
# banner check recognises are not counted: they are chrome whoever names them.
CLEAN_MIN_KEPT = 0.85
# Joining is for fragments. Two full windows stay apart, or a join would undo the chunker's size limit.
MERGE_MAX_TOKENS = MAX_TOKENS * 3 // 2
# The most cut marks and lines S1 is asked about in one chunk, which bounds the calls a long chunk can take.
MAX_CUT_QUESTIONS = 27
MAX_LINE_QUESTIONS = 100
# How much of each neighbour S1 sees, in characters.
NEIGHBOUR_CHARS = 300
# An overlap shorter than this could be chance, such as a table's pipe at the end of one row and the start of the next.
_MIN_OVERLAP_CHARS = 20
_MAX_OVERLAP_CHARS = 600

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z\"“])")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n\s*")
_BLANK_RUN = re.compile(r"\n{3,}")
_FLAG_MEANINGS: dict[QcFlag, str] = {
    "short": "it is very short",
    "mid_sentence": "it starts or stops partway through a sentence",
    "heading_only": "it is a heading with nothing under it",
    "link_heavy": "it is mostly links",
    "split_table": "a table runs on from the passage before it or into the passage after it",
    "banner": "it has a line of site chrome",
    "navbox": "it looks like a navigation box",
    "near_duplicate": "another page has a passage nearly the same",
}


@dataclass(frozen=True)
class Repair:
    """One judged chunk's row of chunk_lineage: what S1 answered, and what code then did."""

    chunk: Chunk
    verdict: ChunkVerdict
    # "ok" when code refused the verdict's action; note then says why.
    applied: RepairAction
    note: str
    # The stored chunks that now hold this chunk's text. Empty when it was dropped.
    result_ids: tuple[str, ...]


@dataclass(frozen=True)
class RepairedPage:
    chunks: list[Chunk]
    repairs: list[Repair]


@dataclass(frozen=True)
class _Piece:
    """A chunk on its way out, the chunks whose text it holds, and the page index of the last of them."""

    chunk: Chunk
    sources: tuple[str, ...]
    last: int
    joins_next: bool = False


@dataclass(frozen=True)
class _Outcome:
    """What one chunk becomes before any join: its texts, and the action that made them."""

    applied: RepairAction
    note: str
    texts: tuple[str, ...]


def cut_points(text: str) -> list[int]:
    """Offsets where the text may be cut: after a sentence of running text, and at a blank line.

    Each is where the next piece would start. A table or a list has none inside it.
    """
    points = {match.end() for match in _PARAGRAPH_BREAK.finditer(text)}
    offset = 0
    for line in text.splitlines(keepends=True):
        if is_prose(line.strip()):
            points.update(offset + match.end() for match in _SENTENCE_BREAK.finditer(line))
        offset += len(line)
    return sorted(points)[:MAX_CUT_QUESTIONS]


def numbered_passage(text: str) -> tuple[str, int, int]:
    """The text as S1 reads it, and how many lines and cut marks it has.

    Non-blank lines are numbered from 1. Lines past MAX_LINE_QUESTIONS are shown without a number and never asked
    about, so they are always kept.
    """
    points = cut_points(text)
    marks = {point: f"[cut {number}]" for number, point in enumerate(points, start=1)}
    rendered: list[str] = []
    offset = line_number = 0
    for line in text.splitlines(keepends=True):
        start, end, offset = offset, offset + len(line), offset + len(line)
        if not line.strip():
            continue
        line_number += 1
        indent = len(line) - len(line.lstrip())
        if start + indent in marks:
            rendered.append(marks[start + indent])
        inside = [point - start for point in points if start + indent < point < end]
        body = _with_marks(line, inside, marks, start).strip()
        rendered.append(f"{line_number}| {body}" if line_number <= MAX_LINE_QUESTIONS else body)
    return "\n".join(rendered), min(line_number, MAX_LINE_QUESTIONS), len(points)


def _with_marks(line: str, inside: list[int], marks: dict[int, str], start: int) -> str:
    parts: list[str] = []
    previous = 0
    for position in inside:
        parts += [line[previous:position], f"{marks[start + position]} "]
        previous = position
    return "".join([*parts, line[previous:]])


def request_chunk_verdict(
        settings: Settings,
        chunk: Chunk,
        before: Chunk | None,
        after: Chunk | None,
) -> tuple[ChunkVerdict, list[Decision]]:
    """Ask S1 what to do with one flagged chunk. It sees the chunk and the nearest edge of each neighbour.

    The first call asks for the action and as many lines and cut marks as it has room for. The ones left over are
    asked in further calls, and only when the action S1 picked needs them.
    """
    prompt = load_decision_prompt(PROMPT_VERSION)
    action, split, chrome = prompt.questions
    passage, lines, cuts = numbered_passage(chunk.text)
    # Lines go first: most flagged chunks carry a line of site chrome, so clean is the action that most needs answers.
    line_questions = [chrome.question(number=str(number)) for number in range(1, lines + 1)]
    cut_questions = [split.question(number=str(number)) for number in range(1, cuts + 1)]
    room = MAX_DECISION_QUESTIONS - 1
    fields = _passage_fields(chunk, before, after, passage)

    def decide(questions: list[dict[str, object]]) -> Decision:
        return decide_cached(settings, settings.models.s1, prompt, fields, questions)

    first = decide([action.question(), *[*line_questions, *cut_questions][:room]])
    pick = first.answers.choices["action"]
    unasked = unasked_for_action(pick, line_questions[room:], cut_questions[max(0, room - lines):])
    step = MAX_DECISION_QUESTIONS
    later = [decide(unasked[start: start + step]) for start in range(0, len(unasked), step)]
    decisions = [first, *later]
    predicates = {name: yes for decision in decisions for name, yes in decision.answers.predicates.items()}
    return read_chunk_verdict(pick, predicates, lines, cuts), decisions


def _passage_fields(chunk: Chunk, before: Chunk | None, after: Chunk | None, passage: str) -> dict[str, str]:
    return {
        "url": chunk.url,
        "section": SECTION_SEPARATOR.join(chunk.section_path) or "(none)",
        "flags": "; ".join(_FLAG_MEANINGS[flag] for flag in chunk.qc_flags),
        "before": before.text[-NEIGHBOUR_CHARS:] if before else "(none: this is the first passage of the page)",
        "passage": passage,
        "after": after.text[:NEIGHBOUR_CHARS] if after else "(none: this is the last passage of the page)",
    }


def unasked_for_action(
        pick: Choice,
        line_questions: list[dict[str, object]],
        cut_questions: list[dict[str, object]],
) -> list[dict[str, object]]:
    """The questions the first call had no room for that code needs to act on S1's pick: lines to clean, marks to split.

    None for any other action, and none when the pick has no majority, since code then leaves the chunk as it is.
    """
    if pick.probabilities.get(pick.choice, 0.0) < YES_PROBABILITY:
        return []
    return {"clean": line_questions, "split": cut_questions}.get(pick.choice, [])


def read_chunk_verdict(pick: Choice, predicates: Mapping[str, float], lines: int, cuts: int) -> ChunkVerdict:
    """S1's pick and the questions it answered yes to. A pick outside the actions fails validation."""

    def yes(name: str, count: int) -> list[int]:
        # A question the picked action did not need may never have been asked, and is then not a yes.
        return [n for n in range(1, count + 1) if predicates.get(f"{name}_{n}", 0.0) >= YES_PROBABILITY]

    return ChunkVerdict.model_validate(
        {
            "action": pick.choice,
            "action_probabilities": pick.probabilities,
            "split_after_sentence": yes("split_after", cuts),
            "chrome_lines": yes("chrome_line", lines),
        }
    )


def clean_text(text: str, chrome_lines: list[int]) -> str:
    """The text without the numbered lines. Lines are numbered as numbered_passage numbers them."""
    kept: list[str] = []
    line_number = 0
    for line in text.splitlines():
        line_number += bool(line.strip())
        if not line.strip() or line_number not in chrome_lines:
            kept.append(line)
    return _BLANK_RUN.sub("\n\n", "\n".join(kept)).strip()


def split_text(text: str, split_after_sentence: list[int]) -> list[str]:
    """The text cut at the numbered marks."""
    points = cut_points(text)
    cuts = [points[number - 1] for number in split_after_sentence]
    pieces = (text[start:end].strip() for start, end in zip([0, *cuts], [*cuts, len(text)], strict=True))
    return [piece for piece in pieces if piece]


def join_texts(first: str, second: str) -> str:
    """The two texts as one. Words the chunker repeated at the start of the second are written once."""
    longest = min(len(first), len(second), _MAX_OVERLAP_CHARS)
    for size in range(longest, _MIN_OVERLAP_CHARS - 1, -1):
        if first.endswith(second[:size]):
            return first + second[size:]
    return f"{first}\n\n{second}"


def chunk_outcome(chunk: Chunk, verdict: ChunkVerdict | None) -> _Outcome:
    """What the verdict makes of the chunk alone. A join is settled later, when its neighbour is known."""
    if verdict is None or verdict.action == "ok":
        return _Outcome("ok", "", (chunk.text,))
    # The scope cap: an unclear verdict leaves the chunk as it is.
    if verdict.action_probabilities.get(verdict.action, 0.0) < YES_PROBABILITY:
        return _Outcome("ok", f"S1 was unsure: {verdict.action} had no majority", (chunk.text,))
    if verdict.action == "drop":
        return _Outcome("drop", "", ())
    if verdict.action == "clean":
        return _clean_outcome(chunk.text, verdict.chrome_lines)
    if verdict.action == "split":
        return _split_outcome(chunk.text, verdict.split_after_sentence)
    return _Outcome(verdict.action, "", (chunk.text,))


def _clean_outcome(text: str, chrome_lines: list[int]) -> _Outcome:
    if not chrome_lines:
        return _Outcome("ok", "S1 named no line to remove", (text,))
    cleaned = clean_text(text, chrome_lines)
    if not cleaned:
        return _Outcome("ok", "clean would remove every line", (text,))
    # Without this, an edit link is over 15% of a short chunk and the chunks that most need a clean never get one.
    without_known_chrome = clean_text(text, known_chrome_lines(text, chrome_lines))
    kept = token_count(cleaned) / token_count(without_known_chrome)
    if kept < CLEAN_MIN_KEPT:
        note = f"clean would keep {kept:.0%} of the tokens outside known chrome, under {CLEAN_MIN_KEPT:.0%}"
        return _Outcome("ok", note, (text,))
    return _Outcome("clean", "", (cleaned,))


def known_chrome_lines(text: str, chrome_lines: list[int]) -> list[int]:
    """The numbered lines that the QC banner check also recognises as site chrome."""
    numbered = enumerate((line for line in text.splitlines() if line.strip()), start=1)
    return [number for number, line in numbered if number in chrome_lines and is_banner_line(line)]


def _split_outcome(text: str, split_after_sentence: list[int]) -> _Outcome:
    pieces = split_text(text, split_after_sentence)
    if len(pieces) < 2:
        return _Outcome("ok", "S1 named no place to cut", (text,))
    # A cut that leaves a piece QC would flag as short trades one bad chunk for another.
    if min(token_count(piece) for piece in pieces) < SHORT_TOKENS:
        return _Outcome("ok", f"a piece would be under {SHORT_TOKENS} tokens", (text,))
    return _Outcome("split", "", tuple(pieces))


def repair_page(chunks: list[Chunk], verdicts: Mapping[str, ChunkVerdict]) -> RepairedPage:
    """One page's chunks after the verdicts are applied, relinked, with a lineage row for each judged chunk."""
    pieces: list[_Piece] = []
    outcomes: dict[str, _Outcome] = {}
    for index, chunk in enumerate(chunks):
        outcome = chunk_outcome(chunk, verdicts.get(chunk.id))
        new = _pieces(chunk, outcome, index)
        if outcome.applied in ("merge_prev", "merge_next"):
            outcome = replace(outcome, applied="ok", note="there was no passage beside it to join")
        outcomes[chunk.id] = outcome
        joined = _join_to_tail(pieces, new, verdicts, outcomes)
        pieces = [*pieces[:-1], joined, *new[1:]] if joined else [*pieces, *new]
    repaired = link_neighbors([piece.chunk for piece in pieces])
    repairs = [
        Repair(
            chunk=chunk,
            verdict=verdicts[chunk.id],
            applied=outcomes[chunk.id].applied,
            note=outcomes[chunk.id].note,
            result_ids=tuple(piece.chunk.id for piece in pieces if chunk.id in piece.sources),
        )
        for chunk in chunks
        if chunk.id in verdicts
    ]
    return RepairedPage(repaired, repairs)


def _pieces(chunk: Chunk, outcome: _Outcome, index: int) -> list[_Piece]:
    """The chunk's own pieces. The first keeps its id, so a chunk that was only cleaned stays the same point."""
    pieces = [
        _Piece(
            chunk=replace(chunk, text=text, id=chunk.id if number == 0 else split_chunk_id(chunk.id, number)),
            sources=(chunk.id,),
            last=index,
        )
        for number, text in enumerate(outcome.texts)
    ]
    if pieces and outcome.applied == "merge_next":
        pieces[-1] = replace(pieces[-1], joins_next=True)
    return pieces


def _join_to_tail(
        pieces: list[_Piece],
        new: list[_Piece],
        verdicts: Mapping[str, ChunkVerdict],
        outcomes: dict[str, _Outcome],
) -> _Piece | None:
    """The last piece joined to the first new one, when either asked for it and they sat side by side.

    Records the join on the outcomes of the chunk or chunks that asked. The joined piece keeps the earlier id.
    """
    if not pieces or not new or pieces[-1].last != new[0].last - 1:
        return None
    tail, head = pieces[-1], new[0]
    asked_next = [tail.sources[-1]] if tail.joins_next else []
    asked_prev = [head.sources[0]] if _chose(verdicts.get(head.sources[0]), "merge_prev") else []
    if not asked_next and not asked_prev:
        return None
    text = join_texts(tail.chunk.text, head.chunk.text)
    if token_count(text) > MERGE_MAX_TOKENS:
        note = f"the joined passage would pass {MERGE_MAX_TOKENS} tokens"
        outcomes.update({chunk_id: replace(outcomes[chunk_id], note=note) for chunk_id in asked_next + asked_prev})
        return None
    outcomes.update({chunk_id: replace(outcomes[chunk_id], applied="merge_next", note="") for chunk_id in asked_next})
    outcomes.update({chunk_id: replace(outcomes[chunk_id], applied="merge_prev", note="") for chunk_id in asked_prev})
    return _Piece(replace(tail.chunk, text=text), (*tail.sources, *head.sources), head.last, head.joins_next)


def _chose(verdict: ChunkVerdict | None, action: RepairAction) -> bool:
    """True when S1 picked the action with a majority, the rule chunk_outcome applies to every action."""
    if verdict is None or verdict.action != action:
        return False
    return verdict.action_probabilities.get(action, 0.0) >= YES_PROBABILITY


def request_page_repair(settings: Settings, chunks: list[Chunk]) -> tuple[RepairedPage, list[Decision]]:
    """Ask S1 about each flagged chunk of one page, in turn, and apply the verdicts. Calls are cached."""
    verdicts: dict[str, ChunkVerdict] = {}
    decisions: list[Decision] = []
    for index, chunk in enumerate(chunks):
        if not chunk.qc_flags:
            continue
        before = chunks[index - 1] if index else None
        after = chunks[index + 1] if index + 1 < len(chunks) else None
        verdicts[chunk.id], calls = request_chunk_verdict(settings, chunk, before, after)
        decisions += calls
    return repair_page(chunks, verdicts), decisions
