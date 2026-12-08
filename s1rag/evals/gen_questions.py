"""Draft evaluation questions from whole snapshot pages, never from chunks.

Questions drafted from chunks would favor what the current chunking already answers well,
which would bias the chunk-repair study.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urlsplit

import tiktoken
from pydantic import BaseModel

from s1rag.config import REPO_ROOT, ModelSpec, Settings
from s1rag.ingest.dedupe import canonical_pages
from s1rag.ingest.extract import canonical_url, extract_markdown
from s1rag.ingest.snapshot import iter_snapshot_pages, normalize_url
from s1rag.llm.client import Completion, complete_structured, input_cost_usd
from s1rag.prompts import load_prompt
from s1rag.schemas import DraftedQuestion, QuestionCategory

PROMPT_VERSION = "draft_question_v1"
DRAFTS_PATH = REPO_ROOT / "s1rag" / "data" / "question_drafts.jsonl"

# Whole percents, so quotas are exact and a tie between remainders goes to the category listed first.
CATEGORY_PERCENTS: dict[QuestionCategory, int] = {
    "lookup": 35,
    "multi_step": 25,
    "table": 15,
    "distractor_trap": 10,
    "unanswerable": 15,
}
# Shorter pages are mostly stubs. Longer ones are list pages too big to send whole.
MIN_PAGE_TOKENS = 200
MAX_PAGE_TOKENS = 8000
# The wiki files content that also appeared in an older game under this category.
RETURNING_CATEGORY = "Returning content in GTA VI"
# Scarcest first, so lookup does not use up the pages only a scarce category can draw on.
_PLANNING_ORDER: tuple[QuestionCategory, ...] = ("distractor_trap", "table", "multi_step", "unanswerable", "lookup")

_CATEGORIES = re.compile(rb'"wgCategories":(\[[^\]]*\])')
_GTA_VI = re.compile(r"\bGTA VI\b")
# The crawl excludes these by URL, but the wiki also files such content on ordinary pages.
_UNCONFIRMED = re.compile(r"\b(speculation|leak\w*|beta|rumou?rs?)\b", re.IGNORECASE)
_WIKI_LINK = re.compile(rb'href="(/w/[^"]+)"')
_TABLE_ROW = re.compile(r"^\s*\|", re.MULTILINE)
# gen_large reads up to two whole pages with reasoning on, which takes far longer than a query's
# models.defaults.timeout_s allows. The live demo keeps the short default.
DRAFT_TIMEOUT_S = 300
# cl100k_base, as chunking counts tokens.
_ENCODING_NAME = "cl100k_base"


@dataclass(frozen=True)
class SourcePage:
    url: str
    categories: tuple[str, ...]
    markdown: str
    tokens: int
    links: frozenset[str]

    @property
    def has_table(self) -> bool:
        return _TABLE_ROW.search(self.markdown) is not None

    @property
    def returning(self) -> bool:
        return RETURNING_CATEGORY in self.categories


@dataclass(frozen=True)
class DraftPlan:
    category: QuestionCategory
    urls: tuple[str, ...]

    @property
    def id(self) -> str:
        """Stable across reruns, so a rerun drafts only the plans it has not drafted yet."""
        key = "\n".join([self.category, *self.urls]).encode("utf-8")
        return "q-" + hashlib.blake2b(key, digest_size=6).hexdigest()


class QuestionDraft(BaseModel):
    """One line of question_drafts.jsonl, waiting for review."""

    id: str
    category: QuestionCategory
    source_urls: list[str]
    question: str
    reference_answer: str
    model: str
    prompt_version: str


@dataclass(frozen=True)
class DraftingRun:
    planned: int
    already_drafted: int
    drafted: int
    cost_usd: float


def page_categories(html: bytes) -> tuple[str, ...]:
    """The wiki categories a saved page lists in its MediaWiki config."""
    match = _CATEGORIES.search(html)
    return tuple(json.loads(match.group(1))) if match else ()


def is_confirmed_gta_vi(categories: tuple[str, ...]) -> bool:
    gta_vi = any(_GTA_VI.search(category) for category in categories)
    return gta_vi and not any(_UNCONFIRMED.search(category) for category in categories)


def wiki_links(html: bytes, page_url: str) -> frozenset[str]:
    """Wiki pages the page links to, written the way the manifest writes URLs."""
    return frozenset(normalize_url(unescape(href.decode("utf-8")), page_url) for href in _WIKI_LINK.findall(html))


def category_quotas(total: int) -> dict[QuestionCategory, int]:
    """How many of total questions each category gets, by largest remainder so they sum to total."""
    quotas = {category: percent * total // 100 for category, percent in CATEGORY_PERCENTS.items()}
    remainders = {category: percent * total % 100 for category, percent in CATEGORY_PERCENTS.items()}
    by_remainder = sorted(remainders, key=lambda category: remainders[category], reverse=True)
    for category in by_remainder[: total - sum(quotas.values())]:
        quotas[category] += 1
    return quotas


def plan_drafts(pages: list[SourcePage], total: int, seed: int) -> list[DraftPlan]:
    """Pick pages for total drafts in the category shares. Each page is used at most once.

    A category with too few eligible pages gets fewer drafts than its quota.
    """
    rng = random.Random(seed)
    sized = sorted((page for page in pages if MIN_PAGE_TOKENS <= page.tokens <= MAX_PAGE_TOKENS), key=_url)
    rng.shuffle(sized)
    eligible = {page.url for page in sized}
    quotas = category_quotas(total)
    used: set[str] = set()
    plans: list[DraftPlan] = []
    for category in _PLANNING_ORDER:
        quota = quotas[category]
        for page in sized:
            if quota == 0:
                break
            urls = _plan_urls(category, page, eligible, used, rng)
            if urls is not None:
                plans.append(DraftPlan(category, urls))
                used.update(urls)
                quota -= 1
    return plans


def _url(page: SourcePage) -> str:
    return page.url


def _plan_urls(
        category: QuestionCategory,
        page: SourcePage,
        eligible: set[str],
        used: set[str],
        rng: random.Random,
) -> tuple[str, ...] | None:
    """The pages a draft of this category would be written from, or None when the page does not fit it."""
    if page.url in used:
        return None
    if category == "table" and not page.has_table:
        return None
    if category == "distractor_trap" and not page.returning:
        return None
    if category != "multi_step":
        return (page.url,)
    # A page named in the text, not only in a navbox, is one the two pages are actually about together.
    linked = sorted((page.links & eligible) - used - {page.url})
    partners = [url for url in linked if page_title(url) in page.markdown]
    return (page.url, rng.choice(partners)) if partners else None


def page_title(url: str) -> str:
    """The title a wiki URL names: https://gta.wiki/w/Vice_Beach becomes Vice Beach."""
    return unquote(urlsplit(url).path.removeprefix("/w/")).replace("_", " ")


def pages_text(pages: list[SourcePage]) -> str:
    return "\n\n---\n\n".join(f"Page {number}: {page.url}\n\n{page.markdown}" for number, page in enumerate(pages, 1))


def plan_input_tokens(plans: list[DraftPlan], pages_by_url: dict[str, SourcePage]) -> int:
    """Page tokens the plans would send, without the prompt itself. For a cost estimate before drafting."""
    return sum(pages_by_url[url].tokens for plan in plans for url in plan.urls)


def plan_input_cost_usd(plans: list[DraftPlan], pages_by_url: dict[str, SourcePage], spec: ModelSpec) -> float:
    """Input cost of the plans' pages, priced one call at a time.

    Pricing the summed tokens as one request would cross the long-context tier and roughly double the estimate.
    """
    return sum(input_cost_usd(spec, plan_input_tokens([plan], pages_by_url)) for plan in plans)


def read_gta_vi_pages() -> list[SourcePage]:
    """Canonical GTA VI pages in the snapshot, leaving out pages filed as leaks, rumors, beta or speculation.

    Reads every saved page, and extracts the GTA VI ones.
    """
    canonical_of: dict[str, str | None] = {}
    candidates: dict[str, tuple[Path, tuple[str, ...]]] = {}
    for url, path in iter_snapshot_pages():
        html = path.read_bytes()
        canonical_of[url] = canonical_url(html, url)
        categories = page_categories(html)
        if is_confirmed_gta_vi(categories):
            candidates[url] = (path, categories)
    kept = canonical_pages(canonical_of)
    encoding = tiktoken.get_encoding(_ENCODING_NAME)
    pages = (
        _read_source_page(url, path, categories, encoding)
        for url, (path, categories) in candidates.items()
        if url in kept
    )
    return [page for page in pages if page is not None]


def _read_source_page(
        url: str,
        path: Path,
        categories: tuple[str, ...],
        encoding: tiktoken.Encoding,
) -> SourcePage | None:
    html = path.read_bytes()
    markdown = extract_markdown(html, url)
    if not markdown:
        return None
    return SourcePage(url, categories, markdown, len(encoding.encode(markdown)), wiki_links(html, url))


def request_draft(
        settings: Settings,
        plan: DraftPlan,
        pages_by_url: dict[str, SourcePage],
) -> tuple[QuestionDraft, Completion]:
    """Ask gen_large for one question of the plan's category, from the plan's whole pages."""
    prompt = load_prompt(PROMPT_VERSION)
    messages = prompt.messages(category=plan.category, pages=pages_text([pages_by_url[url] for url in plan.urls]))
    drafted, completion = complete_structured(
        settings, settings.models.gen_large, messages, DraftedQuestion, timeout_s=DRAFT_TIMEOUT_S
    )
    draft = QuestionDraft(
        id=plan.id,
        category=plan.category,
        source_urls=list(plan.urls),
        question=drafted.question,
        reference_answer=drafted.reference_answer,
        model=completion.model,
        prompt_version=PROMPT_VERSION,
    )
    return draft, completion


def read_drafts(path: Path) -> list[QuestionDraft]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [QuestionDraft.model_validate_json(line) for line in lines if line.strip()]


def append_draft(draft: QuestionDraft, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(draft.model_dump_json() + "\n")


def draft_and_save_questions(
        settings: Settings,
        plans: list[DraftPlan],
        pages_by_url: dict[str, SourcePage],
        workers: int,
        path: Path = DRAFTS_PATH,
) -> DraftingRun:
    """Draft every plan not already in the drafts file, appending each draft as it arrives."""
    done = {draft.id for draft in read_drafts(path)}
    todo = [plan for plan in plans if plan.id not in done]
    cost_usd, errors = 0.0, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(request_draft, settings, plan, pages_by_url) for plan in todo]
        for future in as_completed(futures):
            try:
                draft, completion = future.result()
            except Exception as error:  # noqa: BLE001 - keep the drafts already paid for, then raise
                errors.append(error)
                continue
            append_draft(draft, path)
            cost_usd += completion.cost_usd
    if errors:
        raise ExceptionGroup(f"{len(errors)} of {len(todo)} drafts failed; a rerun retries only those", errors)
    return DraftingRun(len(plans), len(plans) - len(todo), len(todo), cost_usd)
