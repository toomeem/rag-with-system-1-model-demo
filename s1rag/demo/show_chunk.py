"""Before and after S1 repair for one chunk, read from chunk_lineage."""

from __future__ import annotations

from collections.abc import Iterable

from s1rag.experiments.runner import RunRecord
from s1rag.ingest.chunk import SECTION_SEPARATOR, Chunk
from s1rag.ingest.repair import Repair, numbered_passage
from s1rag.schemas import Question


def helped_questions(
        result_ids: tuple[str, ...],
        records: Iterable[RunRecord],
        questions: list[Question],
) -> list[Question]:
    """The questions for which the judge marked one of these chunks relevant, in a run on a repaired index."""
    helped = {
        record.question_id
        for record in records
        if record.trace.ingest_s1
           and any(chunk.relevant and chunk.id in result_ids for chunk in record.judgment.chunks)
    }
    return [question for question in questions if question.id in helped]


def chunk_view(repair: Repair, stored: dict[str, Chunk], helped: list[Question]) -> str:
    """What show-chunk prints, top to bottom: the chunk, S1's answers, before, after, and the questions.

    stored holds the index's chunks by id; the repair's results the index lacks are left out of "after".
    """
    chunk = repair.chunk
    after = [stored[chunk_id] for chunk_id in repair.result_ids if chunk_id in stored]
    passage, _lines, _cuts = numbered_passage(chunk.text)
    if after:
        chunks = (
            "\n".join(line for line in (f"Chunk {stored.id}", stored.header, stored.text) if line) for stored in after
        )
        after_text = "\n\n".join([f"After, {len(after)} stored {'chunk' if len(after) == 1 else 'chunks'}:", *chunks])
    else:
        after_text = "After: not in the index."
    if helped:
        helped_lines = [f"- {question.id}: {question.question}" for question in helped]
        question_text = "\n".join(["Golden questions it now helps answer:", *helped_lines])
    else:
        question_text = "No saved run on a repaired index used this chunk to answer a golden question."
    parts = [
        f"{chunk.url}\n{SECTION_SEPARATOR.join(chunk.section_path)}\nChunk {chunk.id}. "
        f"QC flags: {', '.join(chunk.qc_flags)}.",
        _verdict_lines(repair),
        f"Before, with the line numbers and cut marks S1 saw:\n{passage}",
        after_text,
        question_text,
    ]
    return "\n\n".join(parts)


def _verdict_lines(repair: Repair) -> str:
    verdict = repair.verdict
    ranked = sorted(verdict.action_probabilities.items(), key=lambda item: -item[1])
    lines = [
        f"S1 picked {verdict.action}: " + ", ".join(f"{action} {probability:.2f}" for action, probability in ranked),
        f"Done: {repair.applied}." + (f" Not {verdict.action}: {repair.note}." if repair.note else ""),
    ]
    if verdict.chrome_lines:
        lines.append(f"Lines S1 called site chrome: {', '.join(str(n) for n in verdict.chrome_lines)}.")
    if verdict.split_after_sentence:
        lines.append(
            f"Cut marks S1 said start a new subject: {', '.join(str(n) for n in verdict.split_after_sentence)}."
        )
    return "\n".join(lines)


def page_listing(repairs: list[Repair]) -> str:
    """One line per chunk S1 judged on a page, so a chunk id can be picked for show-chunk."""
    if not repairs:
        return "chunk_lineage has no judged chunk for that page."
    return "\n".join(
        f"{repair.chunk.id}  {repair.applied:<10} {', '.join(repair.chunk.qc_flags)}"
        + (f"  ({repair.verdict.action} refused: {repair.note})" if repair.note else "")
        for repair in repairs
    )
