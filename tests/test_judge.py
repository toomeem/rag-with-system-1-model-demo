import threading
import unittest
from unittest.mock import patch

from s1rag.evals import judge
from s1rag.evals.judge import request_judgment
from s1rag.llm.client import Completion, Usage
from s1rag.schemas import JudgeChunkVerdict, JudgeVerdict, Question
from tests.support import chunk, settings_with_fake_keys

_QUESTION = Question(
    id="q-1",
    question="How fast is the Vapid Dominator in GTA VI?",
    reference_answer="120 mph.",
    source_urls=["https://gta.wiki/w/Dominator"],
    category="table",
    difficulty="easy",
    spoiler=False,
)


def _completion(cost_usd: float) -> Completion:
    return Completion(text="{}", usage=Usage(model="judge-model", input_tokens=400, output_tokens=30, cost_usd=cost_usd, latency_s=1.5))


class RequestJudgmentTests(unittest.TestCase):
    def test_grades_the_answer_and_each_context_chunk_with_the_judge(self) -> None:
        settings = settings_with_fake_keys()
        replies = {
            judge.ANSWER_PROMPT_VERSION: (JudgeVerdict(score="partial", reason="Half."), _completion(0.01)),
        }

        def fake(settings_, spec, prompt, fields, schema):
            self.assertEqual(spec, settings.models.judge)
            if prompt.version == judge.CHUNK_PROMPT_VERSION:
                relevant = fields["passage"].startswith("https://gta.wiki/w/a")
                return JudgeChunkVerdict(relevant=relevant, reason="r"), _completion(0.002)
            self.assertEqual(fields["reference_answer"], "120 mph.")
            self.assertEqual(fields["answer"], "About 120 [1].")
            return replies[prompt.version]

        with patch.object(judge, "complete_structured_cached", side_effect=fake):
            judgment = request_judgment(settings, _QUESTION, "About 120 [1].", [chunk("a"), chunk("b")])
        self.assertEqual(judgment.score, 0.5)
        self.assertEqual([(c.id, c.relevant) for c in judgment.chunks], [("a", True), ("b", False)])
        self.assertAlmostEqual(judgment.cost_usd, 0.014)

    def test_the_answer_is_graded_while_the_chunks_are(self) -> None:
        chunks_started = threading.Event()

        def fake(settings_, spec, prompt, fields, schema):
            if prompt.version == judge.CHUNK_PROMPT_VERSION:
                chunks_started.set()
                return JudgeChunkVerdict(relevant=True, reason="r"), _completion(0.002)
            # Called one after the other, the answer's call would time out before any chunk call began.
            self.assertTrue(chunks_started.wait(5))
            return JudgeVerdict(score="correct", reason="Yes."), _completion(0.01)

        with patch.object(judge, "complete_structured_cached", side_effect=fake):
            judgment = request_judgment(settings_with_fake_keys(), _QUESTION, "About 120 [1].", [chunk("a")])
        self.assertEqual(judgment.score, 1.0)

    def test_no_context_means_no_chunk_calls(self) -> None:
        reply = (JudgeVerdict(score="incorrect", reason="Made up."), _completion(0.01))
        with patch.object(judge, "complete_structured_cached", return_value=reply) as call:
            judgment = request_judgment(settings_with_fake_keys(), _QUESTION, "It does 200 mph.", [])
        self.assertEqual(call.call_count, 1)
        self.assertEqual((judgment.score, judgment.chunks), (0.0, []))


if __name__ == "__main__":
    unittest.main()
