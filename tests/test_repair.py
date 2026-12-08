import unittest
from unittest.mock import patch

from s1rag.ingest import repair
from s1rag.ingest.chunk import Chunk, split_chunk_id, token_count
from s1rag.ingest.repair import (
    MAX_CUT_QUESTIONS,
    MAX_LINE_QUESTIONS,
    MERGE_MAX_TOKENS,
    chunk_outcome,
    clean_text,
    cut_points,
    join_texts,
    numbered_passage,
    read_chunk_verdict,
    repair_page,
    request_chunk_verdict,
    split_text,
)
from s1rag.llm.client import MAX_DECISION_QUESTIONS, Choice, Decision, DecisionAnswers
from s1rag.schemas import ChunkVerdict
from tests.support import settings_with_fake_keys

URL = "https://gta.wiki/w/Vice_Beach"
EDIT = "\\[edit | edit source\\]"
PIER = "The pier in Vice Beach opens at dawn, and the boardwalk shops stay open late through the summer. " * 4
RACES = "Street races start at the Ocean Drive car park after midnight, and the entry fee is five hundred dollars. " * 4
PASSAGE = f"## History\n\n{EDIT}\nThe pier opened in 1984. It burned down twice.\n\n| Part | Price |\n| Skirts | $500 |"


def _chunk(name: str, text: str, flags: tuple = ("short",)) -> Chunk:
    return Chunk(name, text, f"{URL}#History", ("Vice Beach", "History"), 0, None, None, "primary", flags)


def _verdict(action: str, probability: float = 0.9, cuts: tuple = (), chrome: tuple = ()) -> ChunkVerdict:
    return ChunkVerdict(
        action=action,
        action_probabilities={action: probability},
        split_after_sentence=list(cuts),
        chrome_lines=list(chrome),
    )


class NumberedPassageTests(unittest.TestCase):
    def test_lines_are_numbered_and_cut_marks_sit_after_sentences_and_at_blank_lines(self) -> None:
        rendered, lines, cuts = numbered_passage(PASSAGE)
        self.assertEqual(
            rendered.splitlines(),
            [
                "1| ## History",
                "[cut 1]",
                f"2| {EDIT}",
                "3| The pier opened in 1984. [cut 2] It burned down twice.",
                "[cut 3]",
                "4| | Part | Price |",
                "5| | Skirts | $500 |",
            ],
        )
        self.assertEqual((lines, cuts), (5, 3))

    def test_a_table_cell_or_a_list_item_is_not_cut_between_its_sentences(self) -> None:
        self.assertEqual(cut_points("| Brakes | Stops the car. Works well. |\n- It is red. It is fast."), [])

    def test_a_long_chunk_is_asked_about_a_limited_number_of_lines_and_marks(self) -> None:
        text = "\n\n".join(f"Line {number}." for number in range(200))
        rendered, lines, cuts = numbered_passage(text)
        self.assertEqual((lines, cuts), (MAX_LINE_QUESTIONS, MAX_CUT_QUESTIONS))
        self.assertIn(f"{MAX_LINE_QUESTIONS}| Line {MAX_LINE_QUESTIONS - 1}.", rendered.splitlines())
        self.assertEqual(rendered.splitlines()[-1], "Line 199.")


class TextRepairTests(unittest.TestCase):
    def test_clean_removes_the_numbered_lines_and_closes_the_gap(self) -> None:
        text = f"## History\n\n{EDIT}\n\nThe pier opened."
        self.assertEqual(clean_text(text, [2]), "## History\n\nThe pier opened.")
        self.assertEqual(clean_text(PASSAGE, [1, 2]).splitlines()[0], "The pier opened in 1984. It burned down twice.")

    def test_split_cuts_at_the_numbered_marks(self) -> None:
        self.assertEqual(
            split_text(PASSAGE, [2, 3]),
            [
                f"## History\n\n{EDIT}\nThe pier opened in 1984.",
                "It burned down twice.",
                "| Part | Price |\n| Skirts | $500 |",
            ],
        )

    def test_a_join_writes_the_chunkers_overlap_once(self) -> None:
        first = "The pier opened in 1984 and the boardwalk shops followed a year later"
        second = "the boardwalk shops followed a year later, when the tram line reached the beach."
        self.assertEqual(
            join_texts(first, second),
            "The pier opened in 1984 and the boardwalk shops followed a year later, "
            "when the tram line reached the beach.",
        )
        self.assertEqual(join_texts("## Gallery", "### Images\n\nA photo."), "## Gallery\n\n### Images\n\nA photo.")
        # The pipe that ends one row and starts the next is not an overlap.
        rows = ("| Skirts | $500 |", "| Bumpers | $700 |")
        self.assertEqual(join_texts(*rows), "\n\n".join(rows))


class ChunkOutcomeTests(unittest.TestCase):
    def test_an_unflagged_chunk_and_an_ok_verdict_are_left_alone(self) -> None:
        chunk = _chunk("a", PIER)
        for verdict in (None, _verdict("ok")):
            self.assertEqual(chunk_outcome(chunk, verdict).texts, (PIER,))

    def test_a_verdict_without_a_majority_keeps_the_chunk(self) -> None:
        outcome = chunk_outcome(_chunk("a", PIER), _verdict("drop", 0.49))
        self.assertEqual((outcome.applied, outcome.texts), ("ok", (PIER,)))
        self.assertIn("unsure", outcome.note)
        self.assertEqual(chunk_outcome(_chunk("a", PIER), _verdict("drop", 0.5)).texts, ())

    def test_clean_is_refused_when_it_would_keep_under_85_percent(self) -> None:
        text = f"## History\n\n{EDIT}\n{PIER}"
        cleaned = chunk_outcome(_chunk("a", text), _verdict("clean", chrome=(2,)))
        self.assertEqual(cleaned.texts, (f"## History\n\n{PIER.strip()}",))
        refused = chunk_outcome(_chunk("a", text), _verdict("clean", chrome=(3,)))
        self.assertEqual((refused.applied, refused.texts), ("ok", (text,)))
        self.assertIn("under 85%", refused.note)
        self.assertEqual(chunk_outcome(_chunk("a", text), _verdict("clean")).note, "S1 named no line to remove")

    def test_lines_the_banner_check_recognises_do_not_count_toward_the_85_percent(self) -> None:
        short = f"## History\n\n{EDIT}\nJump to navigation"
        cleaned = chunk_outcome(_chunk("a", short), _verdict("clean", chrome=(2, 3)))
        self.assertEqual((cleaned.applied, cleaned.texts), ("clean", ("## History",)))
        # The text under the heading is not a line the banner check knows, so removing it is still held to the limit.
        refused = chunk_outcome(_chunk("a", f"{short}\n{PIER}\n{RACES}"), _verdict("clean", chrome=(2, 3, 5)))
        self.assertEqual(refused.applied, "ok")
        self.assertIn("under 85%", refused.note)

    def test_clean_is_refused_when_it_would_remove_every_line(self) -> None:
        text = f"{EDIT}\nJump to navigation"
        refused = chunk_outcome(_chunk("a", text), _verdict("clean", chrome=(1, 2)))
        self.assertEqual((refused.applied, refused.texts, refused.note), ("ok", (text,), "clean would remove every line"))

    def test_split_is_refused_when_a_piece_would_be_short(self) -> None:
        text = f"{PIER.strip()}\n\n{RACES.strip()}"
        halves = chunk_outcome(_chunk("a", text), _verdict("split", cuts=(4,)))
        self.assertEqual(halves.texts, (PIER.strip(), RACES.strip()))
        refused = chunk_outcome(_chunk("a", text), _verdict("split", cuts=(1,)))
        self.assertEqual((refused.applied, refused.note), ("ok", "a piece would be under 60 tokens"))
        self.assertEqual(chunk_outcome(_chunk("a", text), _verdict("split")).note, "S1 named no place to cut")


class RepairPageTests(unittest.TestCase):
    def test_a_heading_joins_the_next_chunk_and_a_fragment_joins_the_one_before(self) -> None:
        chunks = [_chunk("a", "## History"), _chunk("b", PIER.strip(), ()), _chunk("c", "It burned down twice.")]
        page = repair_page(chunks, {"a": _verdict("merge_next"), "c": _verdict("merge_prev")})
        (joined,) = page.chunks
        self.assertEqual((joined.id, joined.text), ("a", f"## History\n\n{PIER.strip()}\n\nIt burned down twice."))
        self.assertEqual((joined.prev_id, joined.next_id), (None, None))
        self.assertEqual(
            [(row.chunk.id, row.applied, row.note, row.result_ids) for row in page.repairs],
            [("a", "merge_next", "", ("a",)), ("c", "merge_prev", "", ("a",))],
        )

    def test_one_join_serves_two_neighbours_that_both_asked(self) -> None:
        chunks = [_chunk("a", "## History"), _chunk("b", "It burned down twice.")]
        page = repair_page(chunks, {"a": _verdict("merge_next"), "b": _verdict("merge_prev")})
        self.assertEqual([chunk.text for chunk in page.chunks], ["## History\n\nIt burned down twice."])
        self.assertEqual([row.applied for row in page.repairs], ["merge_next", "merge_prev"])

    def test_nothing_is_joined_across_a_dropped_chunk_or_past_the_end_of_the_page(self) -> None:
        chunks = [_chunk("a", "## History"), _chunk("b", "## Gallery"), _chunk("c", "It burned down twice.")]
        verdicts = {"a": _verdict("merge_next"), "b": _verdict("drop"), "c": _verdict("merge_prev")}
        page = repair_page(chunks, verdicts)
        self.assertEqual([chunk.id for chunk in page.chunks], ["a", "c"])
        self.assertEqual((page.chunks[0].next_id, page.chunks[1].prev_id), ("c", "a"))
        self.assertEqual(
            [(row.applied, row.note, row.result_ids) for row in page.repairs],
            [
                ("ok", "there was no passage beside it to join", ("a",)),
                ("drop", "", ()),
                ("ok", "there was no passage beside it to join", ("c",)),
            ],
        )
        alone = repair_page([_chunk("a", "## History")], {"a": _verdict("merge_next")})
        self.assertEqual([row.applied for row in alone.repairs], ["ok"])

    def test_a_join_that_would_pass_the_size_limit_is_refused(self) -> None:
        long = (PIER + RACES) * 3
        self.assertGreater(token_count(long) * 2, MERGE_MAX_TOKENS)
        page = repair_page([_chunk("a", long), _chunk("b", long + " More.")], {"b": _verdict("merge_prev")})
        self.assertEqual([chunk.id for chunk in page.chunks], ["a", "b"])
        self.assertEqual(page.repairs[0].note, f"the joined passage would pass {MERGE_MAX_TOKENS} tokens")

    def test_split_pieces_get_their_own_ids_and_the_first_keeps_the_chunks(self) -> None:
        chunk = _chunk("a", f"{PIER.strip()}\n\n{RACES.strip()}")
        page = repair_page([chunk, _chunk("b", "## Trivia", ())], {"a": _verdict("split", cuts=(4,))})
        self.assertEqual([piece.id for piece in page.chunks], ["a", split_chunk_id("a", 1), "b"])
        self.assertEqual(page.chunks[1].prev_id, "a")
        self.assertEqual(page.repairs[0].result_ids, ("a", split_chunk_id("a", 1)))

    def test_a_cleaned_chunk_keeps_its_id_flags_and_place(self) -> None:
        chunk = _chunk("a", f"## History\n\n{EDIT}\n{PIER}", ("banner",))
        page = repair_page([chunk], {"a": _verdict("clean", chrome=(2,))})
        self.assertEqual(page.chunks, [_chunk("a", f"## History\n\n{PIER.strip()}", ("banner",))])
        self.assertEqual(page.repairs[0].chunk, chunk)


def _decision(action: str | None = None, probability: float = 0.8, **predicates: float) -> Decision:
    choices = {"action": Choice(choice=action, probabilities={action: probability})} if action else {}
    return Decision(DecisionAnswers(choices=choices, predicates=predicates), "nace-ai/drex-max", 400, 0, 0.00002, 0.3)


def _asked(decide) -> list[list[str]]:
    return [[question["name"] for question in call.args[4]] for call in decide.call_args_list]


# 20 lines and 19 cut marks: more than one call has room for.
LONG = "\n\n".join(f"Line {number}." for number in range(20))


class RequestVerdictTests(unittest.TestCase):
    def test_s1_is_asked_for_the_action_each_line_and_each_cut(self) -> None:
        answers = DecisionAnswers(
            choices={"action": Choice(choice="clean", probabilities={"clean": 0.8, "ok": 0.2})},
            predicates={
                **{f"chrome_line_{number}": yes for number, yes in enumerate((0, 0.97, 0.1, 0.2, 0.4), 1)},
                **{f"split_after_{number}": yes for number, yes in enumerate((0.1, 0.5, 0.2), 1)},
            },
        )
        decision = Decision(answers, "nace-ai/drex-max", 400, 0, 0.00002, 0.3)
        chunk = _chunk("b", PASSAGE, ("short", "banner"))
        with patch.object(repair, "decide_cached", return_value=decision) as decide:
            verdict, returned = request_chunk_verdict(settings_with_fake_keys(), chunk, _chunk("a", "x" * 400), None)
        _settings, _spec, prompt, fields, questions = decide.call_args.args
        self.assertEqual(prompt.version, "repair_v1")
        self.assertEqual([question["name"] for question in questions], ["action", *answers.predicates])
        self.assertEqual(len(questions[0]["choices"]), 6)
        self.assertEqual(fields["flags"], "it is very short; it has a line of site chrome")
        self.assertEqual((fields["before"], fields["section"]), ("x" * 300, "Vice Beach › History"))
        self.assertIn("last passage", fields["after"])
        self.assertEqual(fields["passage"], numbered_passage(PASSAGE)[0])
        self.assertEqual(returned, [decision])
        self.assertEqual(
            verdict,
            ChunkVerdict(
                action="clean",
                action_probabilities={"clean": 0.8, "ok": 0.2},
                split_after_sentence=[2],
                chrome_lines=[2],
            ),
        )

    def test_a_clean_asks_about_the_lines_the_first_call_had_no_room_for(self) -> None:
        replies = [_decision("clean", chrome_line_2=0.9), _decision(chrome_line_18=0.7, chrome_line_20=0.2)]
        with patch.object(repair, "decide_cached", side_effect=replies) as decide:
            verdict, decisions = request_chunk_verdict(settings_with_fake_keys(), _chunk("a", LONG), None, None)
        first, second = _asked(decide)
        self.assertEqual(first, ["action", *(f"chrome_line_{number}" for number in range(1, 16))])
        self.assertEqual(second, [f"chrome_line_{number}" for number in range(16, 21)])
        self.assertLessEqual(max(len(first), len(second)), MAX_DECISION_QUESTIONS)
        self.assertEqual((verdict.chrome_lines, verdict.split_after_sentence), ([2, 18], []))
        self.assertEqual(decisions, replies)

    def test_a_split_asks_about_every_mark_in_as_many_calls_as_they_need(self) -> None:
        replies = [_decision("split"), _decision(split_after_4=0.9), _decision(split_after_19=0.6)]
        with patch.object(repair, "decide_cached", side_effect=replies) as decide:
            verdict, decisions = request_chunk_verdict(settings_with_fake_keys(), _chunk("a", LONG), None, None)
        _first, second, third = _asked(decide)
        self.assertEqual(second, [f"split_after_{number}" for number in range(1, 17)])
        self.assertEqual(third, [f"split_after_{number}" for number in range(17, 20)])
        self.assertEqual((verdict.split_after_sentence, len(decisions)), ([4, 19], 3))

    def test_the_leftover_questions_are_not_asked_when_code_would_not_act_on_them(self) -> None:
        for reply in (_decision("ok"), _decision("merge_next"), _decision("drop"), _decision("clean", 0.4)):
            with patch.object(repair, "decide_cached", return_value=reply) as decide:
                request_chunk_verdict(settings_with_fake_keys(), _chunk("a", LONG), None, None)
            self.assertEqual(decide.call_count, 1)

    def test_a_pick_outside_the_actions_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            read_chunk_verdict(Choice(choice="rewrite", probabilities={"rewrite": 1.0}), {}, lines=0, cuts=0)

    def test_only_flagged_chunks_are_sent_and_each_sees_its_neighbours(self) -> None:
        chunks = [_chunk("a", "## History"), _chunk("b", PIER, ()), _chunk("c", "## Gallery")]
        seen = []

        def verdict_for(settings, chunk, before, after):
            seen.append((chunk.id, before and before.id, after and after.id))
            return _verdict("drop"), [Decision(DecisionAnswers(), "nace-ai/drex-max", 1, 0, 0.5, 0.1)]

        with patch.object(repair, "request_chunk_verdict", side_effect=verdict_for):
            page, decisions = repair.request_page_repair(settings_with_fake_keys(), chunks)
        self.assertEqual(seen, [("a", None, "b"), ("c", "b", None)])
        self.assertEqual(([chunk.id for chunk in page.chunks], len(decisions)), (["b"], 2))


if __name__ == "__main__":
    unittest.main()
