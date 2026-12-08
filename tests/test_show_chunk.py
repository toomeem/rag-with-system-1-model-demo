import unittest
from types import SimpleNamespace

from s1rag.demo.show_chunk import StoredChunk, chunk_view, helped_questions, page_listing, read_stored_chunks
from s1rag.evals.judge import ChunkJudgment, Judgment
from s1rag.experiments.runner import RunRecord
from s1rag.ingest.chunk import Chunk
from s1rag.ingest.repair import Repair
from s1rag.pipeline.trace import Trace
from s1rag.schemas import ChunkVerdict, JudgeVerdict, Question

EDIT = "\\[edit | edit source\\]"
TEXT = f"## Design\n\n{EDIT}\nThe Sultan RS is a sports car. It has four seats."


def _repair(applied: str = "clean", note: str = "", result_ids: tuple[str, ...] = ("c-1",)) -> Repair:
    chunk = Chunk("c-1", TEXT, "https://gta.wiki/w/Sultan_RS#Design", ("Sultan RS", "Design"), 3, None, None,
                  "primary", ("short", "mid_sentence"))
    verdict = ChunkVerdict(
        action="clean", action_probabilities={"ok": 0.2, "clean": 0.7, "drop": 0.1}, split_after_sentence=[2],
        chrome_lines=[2],
    )
    return Repair(chunk, verdict, applied, note, result_ids)


def _question(question_id: str) -> Question:
    return Question(
        id=question_id, question=f"Question {question_id}?", reference_answer="R.", source_urls=[],
        category="lookup", difficulty="easy", spoiler=False,
    )


def _record(question_id: str, ingest_s1: bool, chunks: dict[str, bool]) -> RunRecord:
    judged = [ChunkJudgment(id=chunk_id, relevant=relevant, reason="r") for chunk_id, relevant in chunks.items()]
    verdict = JudgeVerdict(score="correct", reason="r")
    return RunRecord(
        arm="small_s1", question_id=question_id, repeat=0,
        trace=Trace(question="Q?", arm="small_s1", ingest_s1=ingest_s1, steps=[]),
        judgment=Judgment(model="judge", verdict=verdict, chunks=judged, cost_usd=0.0),
    )


class ChunkViewTests(unittest.TestCase):
    def test_shows_s1s_answers_the_numbered_text_before_and_the_stored_text_after(self) -> None:
        after = [StoredChunk("c-1", "GTA VI › Sultan RS › Design", "## Design\n\nThe Sultan RS is a sports car.")]
        view = chunk_view(_repair(), after, [_question("q-1")])
        self.assertEqual(
            view.split("\n\n"),
            [
                "https://gta.wiki/w/Sultan_RS#Design\nSultan RS › Design\nChunk c-1. QC flags: short, mid_sentence.",
                "S1 picked clean: clean 0.70, ok 0.20, drop 0.10\nDone: clean.\n"
                "Lines S1 called site chrome: 2.\nCut marks S1 said start a new subject: 2.",
                "Before, with the line numbers and cut marks S1 saw:\n1| ## Design\n[cut 1]\n"
                f"2| {EDIT}\n3| The Sultan RS is a sports car. [cut 2] It has four seats.",
                "After, 1 stored chunk:",
                "Chunk c-1\nGTA VI › Sultan RS › Design\n## Design",
                "The Sultan RS is a sports car.",
                "Golden questions it now helps answer:\n- q-1: Question q-1?",
            ],
        )

    def test_a_refused_verdict_says_why_and_a_dropped_chunk_has_no_after(self) -> None:
        refused = chunk_view(_repair("ok", "clean would keep 70% of the tokens, under 85%"), [], [])
        self.assertIn("Done: ok. Not clean: clean would keep 70% of the tokens, under 85%.", refused)
        self.assertIn("After: not in the index.", refused)
        self.assertTrue(refused.endswith("No saved run on a repaired index used this chunk to answer a golden question."))

    def test_a_page_lists_each_judged_chunk_with_what_was_done(self) -> None:
        listing = page_listing([_repair(), _repair("ok", "S1 named no line to remove")])
        self.assertEqual(
            listing.splitlines(),
            ["c-1  clean      short, mid_sentence", "c-1  ok         short, mid_sentence  (clean refused: S1 named no line to remove)"],
        )
        self.assertEqual(page_listing([]), "chunk_lineage has no judged chunk for that page.")


class HelpedQuestionsTests(unittest.TestCase):
    def test_only_a_relevant_verdict_on_a_repaired_index_counts(self) -> None:
        records = [
            _record("relevant", True, {"c-1": True, "other": False}),
            _record("relevant", True, {"c-1": True}),
            _record("not-relevant", True, {"c-1": False}),
            _record("old-index", False, {"c-1": True}),
            _record("other-chunk", True, {"other": True}),
        ]
        questions = [_question(record.question_id) for record in records[1:]]
        self.assertEqual([question.id for question in helped_questions(("c-1", "c-2"), records, questions)], ["relevant"])


class ReadStoredChunksTests(unittest.TestCase):
    def test_reads_header_and_text_in_the_order_asked_and_skips_a_missing_id(self) -> None:
        payloads = {"b": {"text": "text b", "header": "GTA VI › b"}, "a": {"text": "text a"}}

        class _Qdrant:
            def retrieve(self, collection_name, ids, with_payload, with_vectors):
                return [SimpleNamespace(id=point_id, payload=payloads[point_id]) for point_id in ids if point_id in payloads]

        chunks = read_stored_chunks(_Qdrant(), ("a", "gone", "b"))
        self.assertEqual(chunks, [StoredChunk("a", None, "text a"), StoredChunk("b", "GTA VI › b", "text b")])


if __name__ == "__main__":
    unittest.main()
