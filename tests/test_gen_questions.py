import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from s1rag.evals import gen_questions
from s1rag.evals.gen_questions import (
    RETURNING_CATEGORY,
    DraftPlan,
    QuestionDraft,
    SourcePage,
    category_quotas,
    draft_and_save_questions,
    is_confirmed_gta_vi,
    page_categories,
    page_title,
    plan_drafts,
    plan_input_cost_usd,
    request_draft,
    wiki_links,
)
from s1rag.jsonl import read_models
from s1rag.llm.client import Completion, Usage, input_cost_usd
from s1rag.schemas import DraftedQuestion
from tests.support import settings_with_fake_keys

_WIKI = "https://gta.wiki/w/"


def _page(
        name: str,
        *,
        tokens: int = 1000,
        markdown: str = "Plain text.",
        categories: tuple[str, ...] = ("Vehicles in GTA VI",),
        links: tuple[str, ...] = (),
) -> SourcePage:
    return SourcePage(_WIKI + name, categories, markdown, tokens, frozenset(_WIKI + link for link in links))


def _completion(cost_usd: float = 0.02) -> Completion:
    return Completion(text="{}", usage=Usage(model="gpt-6.2-astra", input_tokens=3000, output_tokens=200, cost_usd=cost_usd, latency_s=12.0))


class PageCategoriesTests(unittest.TestCase):
    def test_reads_the_mediawiki_category_list(self) -> None:
        html = b'<script>RLCONF={"wgCategories":["Spoilers","GTA VI"],"wgX":1};</script>'
        self.assertEqual(page_categories(html), ("Spoilers", "GTA VI"))

    def test_a_page_without_the_list_has_no_categories(self) -> None:
        self.assertEqual(page_categories(b"<html></html>"), ())


class ConfirmedGtaViTests(unittest.TestCase):
    def test_any_gta_vi_category_counts(self) -> None:
        self.assertTrue(is_confirmed_gta_vi(("Male characters", "Characters in GTA VI")))

    def test_gta_v_pages_do_not_count(self) -> None:
        self.assertFalse(is_confirmed_gta_vi(("Vehicles in GTA V", "Vehicles in GTA Vice City Stories")))

    def test_leak_rumor_beta_and_speculation_categories_exclude_a_page(self) -> None:
        for flag in ("Sensitive leaked upcoming content", "Beta content", "Pages containing speculation", "Rumors"):
            with self.subTest(flag=flag):
                self.assertFalse(is_confirmed_gta_vi(("GTA VI", flag)))


class WikiLinksTests(unittest.TestCase):
    def test_resolves_wiki_links_to_manifest_urls(self) -> None:
        html = b'<a href="/w/Vice_Beach">x</a><a href="/w/Jason_Duval#Life">y</a><a href="https://other.example/">z</a>'
        self.assertEqual(wiki_links(html, _WIKI + "Page"), {_WIKI + "Vice_Beach", _WIKI + "Jason_Duval"})


class PageTitleTests(unittest.TestCase):
    def test_spaces_and_escapes_are_restored(self) -> None:
        self.assertEqual(page_title(_WIKI + "Nikki_(GTA_VI)"), "Nikki (GTA VI)")
        self.assertEqual(page_title(_WIKI + "Caf%C3%A9_Lua"), "Café Lua")


class CategoryQuotasTests(unittest.TestCase):
    def test_quotas_follow_the_shares_and_sum_to_the_total(self) -> None:
        self.assertEqual(
            category_quotas(250),
            {"lookup": 88, "multi_step": 63, "table": 37, "distractor_trap": 25, "unanswerable": 37},
        )
        for total in (1, 7, 150, 251):
            with self.subTest(total=total):
                self.assertEqual(sum(category_quotas(total).values()), total)


class PlanDraftsTests(unittest.TestCase):
    def test_each_category_draws_only_on_pages_that_fit_it(self) -> None:
        pages = [
            _page("Returning", categories=("GTA VI", RETURNING_CATEGORY)),
            _page("Infobox", markdown="| Top speed | 120 mph |"),
            _page("Hub", markdown="Next to Partner.", links=("Partner",)),
            _page("Partner"),
            *(_page(f"Plain{number}") for number in range(10)),
        ]
        plans = {plan.category: plan.urls for plan in plan_drafts(pages, 7, seed=1)}
        self.assertEqual(plans["distractor_trap"], (_WIKI + "Returning",))
        self.assertEqual(plans["table"], (_WIKI + "Infobox",))
        self.assertEqual(plans["multi_step"], (_WIKI + "Hub", _WIKI + "Partner"))

    def test_no_page_is_used_twice(self) -> None:
        names = [f"P{number}" for number in range(30)]
        pages = [_page(name, markdown=" ".join(names), links=tuple(names)) for name in names]
        urls = [url for plan in plan_drafts(pages, 12, seed=3) for url in plan.urls]
        self.assertEqual(len(urls), len(set(urls)))

    def test_a_partner_linked_only_from_a_navbox_is_not_paired(self) -> None:
        pages = [_page("Hub", markdown="No mention.", links=("Partner",)), _page("Partner")]
        self.assertNotIn("multi_step", {plan.category for plan in plan_drafts(pages, 4, seed=0)})

    def test_pages_outside_the_size_range_are_skipped(self) -> None:
        pages = [_page("Stub", tokens=50), _page("List", tokens=50_000), _page("Fine")]
        self.assertEqual([plan.urls for plan in plan_drafts(pages, 3, seed=0)], [(_WIKI + "Fine",)])

    def test_a_category_short_of_pages_gets_fewer_drafts(self) -> None:
        plans = plan_drafts([_page(f"Plain{number}") for number in range(40)], 20, seed=0)
        counts = Counter(plan.category for plan in plans)
        self.assertEqual(counts["distractor_trap"] + counts["table"] + counts["multi_step"], 0)
        self.assertEqual((counts["lookup"], counts["unanswerable"]), (7, 3))

    def test_the_same_seed_gives_the_same_plan(self) -> None:
        pages = [_page(f"Plain{number}") for number in range(40)]
        self.assertEqual(plan_drafts(pages, 10, seed=5), plan_drafts(list(reversed(pages)), 10, seed=5))


class RequestDraftTests(unittest.TestCase):
    def test_sends_every_whole_page_to_gen_large(self) -> None:
        plan = DraftPlan("multi_step", (_WIKI + "A", _WIKI + "B"))
        pages = {_WIKI + "A": _page("A", markdown="Alpha text."), _WIKI + "B": _page("B", markdown="Beta text.")}
        drafted = DraftedQuestion(question="Which is faster?", reference_answer="A.")
        settings = settings_with_fake_keys()
        with patch.object(gen_questions, "complete_structured", return_value=(drafted, _completion())) as call:
            draft, _completion_ = request_draft(settings, plan, pages)
        spec, messages = call.call_args.args[1], call.call_args.args[2]
        self.assertEqual(spec, settings.models.gen_large)
        self.assertEqual(call.call_args.kwargs["timeout_s"], gen_questions.DRAFT_TIMEOUT_S)
        self.assertIn("Kind of question: multi_step", messages[1]["content"])
        self.assertIn("Page 1: https://gta.wiki/w/A\n\nAlpha text.", messages[1]["content"])
        self.assertIn("Page 2: https://gta.wiki/w/B\n\nBeta text.", messages[1]["content"])
        self.assertEqual((draft.id, draft.source_urls, draft.question), (plan.id, list(plan.urls), "Which is faster?"))


class DraftAndSaveTests(unittest.TestCase):
    def test_only_undrafted_plans_are_sent_and_each_draft_is_saved(self) -> None:
        plans = [DraftPlan("lookup", (_WIKI + "A",)), DraftPlan("lookup", (_WIKI + "B",))]
        pages = {_WIKI + "A": _page("A"), _WIKI + "B": _page("B")}
        drafted = DraftedQuestion(question="Q?", reference_answer="R.")
        reply = (drafted, _completion(0.03))
        with tempfile.TemporaryDirectory() as directory, patch.object(
                gen_questions, "complete_structured", return_value=reply
        ) as call:
            path = Path(directory) / "drafts.jsonl"
            draft_and_save_questions(settings_with_fake_keys(), plans[:1], pages, workers=2, path=path)
            run = draft_and_save_questions(settings_with_fake_keys(), plans, pages, workers=2, path=path)
            saved = read_models(path, QuestionDraft)
        self.assertEqual(call.call_count, 2)
        self.assertEqual((run.planned, run.already_drafted, run.drafted, run.cost_usd), (2, 1, 1, 0.03))
        self.assertEqual([draft.id for draft in saved], [plan.id for plan in plans])

    def test_drafts_that_arrived_are_kept_when_another_fails(self) -> None:
        plans = [DraftPlan("lookup", (_WIKI + "A",)), DraftPlan("lookup", (_WIKI + "B",))]
        pages = {_WIKI + "A": _page("A"), _WIKI + "B": _page("B")}
        replies = [(DraftedQuestion(question="Q?", reference_answer="R."), _completion()), TimeoutError("slow")]
        with tempfile.TemporaryDirectory() as directory, patch.object(
                gen_questions, "complete_structured", side_effect=replies
        ):
            path = Path(directory) / "drafts.jsonl"
            with self.assertRaises(ExceptionGroup):
                draft_and_save_questions(settings_with_fake_keys(), plans, pages, workers=1, path=path)
            self.assertEqual(len(read_models(path, QuestionDraft)), 1)


class PlanCostTests(unittest.TestCase):
    def test_each_draft_is_priced_as_its_own_call(self) -> None:
        spec = settings_with_fake_keys().models.gen_large
        pages = {page.url: page for page in (_page("A", tokens=200_000), _page("B", tokens=200_000))}
        plans = [DraftPlan("lookup", (_WIKI + "A",)), DraftPlan("lookup", (_WIKI + "B",))]
        cost = plan_input_cost_usd(plans, pages, spec)
        self.assertAlmostEqual(cost, 2 * input_cost_usd(spec, 200_000))
        # One 400k-token request is past the long-context threshold, which no single draft reaches.
        self.assertLess(cost, input_cost_usd(spec, 400_000))


if __name__ == "__main__":
    unittest.main()
