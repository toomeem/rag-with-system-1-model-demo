"""Typer CLI: snapshot, ingest, ask, compare, questions, review, contamination, run, report, show-chunk."""

from __future__ import annotations

from collections import Counter

import typer
from rich.console import Console

from s1rag.config import Settings, load_settings
from s1rag.demo.compare import comparison_table, request_comparison
from s1rag.demo.show_chunk import chunk_view, helped_questions, page_listing, read_stored_chunks
from s1rag.evals.contamination import CLOSED_BOOK_ARMS, known_closed_book_ids, mark_known_closed_book
from s1rag.evals.gen_questions import (
    DRAFTS_PATH,
    DraftPlan,
    SourcePage,
    category_quotas,
    draft_and_save_questions,
    plan_drafts,
    plan_input_cost_usd,
    plan_input_tokens,
    read_gta_vi_pages,
)
from s1rag.evals.metrics import arm_metrics
from s1rag.evals.question_set import read_questions, write_questions
from s1rag.evals.review import review_drafts_interactively
from s1rag.experiments.runner import (
    RESULTS_DIR,
    ArmRun,
    pilot_questions,
    read_records,
    read_studies,
    results_path,
    run_and_save_arms,
    selected_arms,
    settings_with_arms,
)
from s1rag.experiments.summary import metrics_table
from s1rag.ingest.index import IndexBuild, read_build_complete, read_ingest_s1, rebuild_index
from s1rag.ingest.lineage import read_page_repairs, read_repair
from s1rag.ingest.qdrant_server import open_qdrant
from s1rag.ingest.snapshot import run_snapshot
from s1rag.pipeline.generate import Answer
from s1rag.pipeline.route import config_arm
from s1rag.pipeline.run import answer, open_query_clients
from s1rag.pipeline.trace import Trace, TraceStep
from s1rag.schemas import Question, QuestionCategory

# The query baseline: no S1 anywhere, always gen_large.
ASK_ARM = "baseline_large"
# compare --answer-only runs just this arm, so the live demo pays for and waits on one pipeline, not three.
ANSWER_ONLY_ARM = "all_s1"
# Runs wait on the APIs, not on this machine. A rate-limited run fails after the SDK's retries; the others are saved,
# and running the command again retries only the failed ones.
RUN_WORKERS = 24

app = typer.Typer(help="S1-augmented RAG demo for GTA VI.")


@app.callback()
def main() -> None:
    """Local RAG pipeline with system-1 helpers."""


@app.command("snapshot")
def snapshot() -> None:
    """Fetch pages and save raw HTML (see s1rag.ingest.crawl_settings)."""
    path = run_snapshot()
    typer.echo(f"Manifest: {path}")


@app.command("ingest")
def ingest() -> None:
    """Extract, chunk, embed, and index the frozen snapshot. With ingest.s1 on, S1 repairs and enriches chunks."""
    typer.echo(format_build(rebuild_index()))


@app.command("ask")
def ask(
    question: str,
    show_trace: bool = typer.Option(False, "--trace", help="Print the full trace as JSON instead."),
) -> None:
    """Answer one question from the index with gen_large, citing numbered sources."""
    settings = load_settings()
    with open_query_clients(settings) as clients:
        result, trace = answer(question, config_arm(settings, ASK_ARM), settings, clients)
    typer.echo(trace.model_dump_json(indent=2) if show_trace else format_answer(result, trace))


@app.command("compare")
def compare(
        question: str,
        answer_only: bool = typer.Option(False, "--answer-only", help="Print only the all S1 answer, nothing else."),
) -> None:
    """Answer one question three ways, side by side: closed book, baseline, all S1."""
    settings = load_settings()
    with open_query_clients(settings) as clients:
        if answer_only:
            result, _trace = answer(question, config_arm(settings, ANSWER_ONLY_ARM), settings, clients)
            typer.echo(result.text)
            return
        panels = request_comparison(question, settings, clients)
    Console().print(comparison_table(question, panels))


@app.command("questions")
def questions(
        count: int = typer.Option(250, help="Drafts to plan, split across categories by the design's shares."),
        seed: int = typer.Option(0, help="Page sampling seed. Keep it fixed so a rerun resumes the same plan."),
        workers: int = typer.Option(8, help="gen_large calls in flight at once."),
        yes: bool = typer.Option(False, "--yes", help="Draft without asking to confirm the estimate."),
) -> None:
    """Draft questions with gen_large from whole GTA VI snapshot pages into question_drafts.jsonl."""
    settings = load_settings()
    pages = read_gta_vi_pages()
    pages_by_url = {page.url: page for page in pages}
    plans = plan_drafts(pages, count, seed)
    typer.echo(format_plan(plans, category_quotas(count), pages_by_url, settings, len(pages)))
    if not yes and not typer.confirm("Draft these with gen_large?"):
        raise typer.Abort()
    run = draft_and_save_questions(settings, plans, pages_by_url, workers)
    typer.echo(
        f"Drafted {run.drafted} ({run.already_drafted} of {run.planned} were already drafted), "
        f"${run.cost_usd:.2f}. Saved to {DRAFTS_PATH}."
    )


@app.command("review")
def review() -> None:
    """Accept, edit or reject drafted questions until 150 are accepted."""
    settings = load_settings()
    accepted = review_drafts_interactively(settings, Console())
    typer.echo(f"{accepted} questions accepted in {settings.runs.questions}.")


@app.command("run")
def run(
        study: list[str] = typer.Option([], help="A study from experiments/arms.yaml. Repeatable."),
        arm: list[str] = typer.Option([], help="An arm by name. Repeatable."),
        workers: int = typer.Option(RUN_WORKERS, help="Questions in flight at once."),
        unknown_only: bool = typer.Option(False, help="Summarize only questions not known closed book."),
        limit: int | None = typer.Option(
            None, min=1, help="Pilot: run only this many questions, the first by id. A later full run keeps them."
        ),
        yes: bool = typer.Option(False, "--yes", help="Run without asking to confirm."),
) -> None:
    """Run arms over the reviewed questions, judge each answer, and save results per arm."""
    settings = load_settings()
    studies = read_studies(settings)
    settings = settings_with_arms(settings, studies.arms)
    arm_names = selected_arms(studies, study, arm)
    questions = _reviewed_questions(settings)
    _confirm_run(settings, arm_names, pilot_questions(questions, limit), yes)
    for arm_run in run_and_save_arms(settings, arm_names, questions, workers, limit=limit):
        typer.echo(format_arm_run(arm_run))
    summarized = [
        question for question in pilot_questions(questions, limit) if not (unknown_only and question.known_closed_book)
    ]
    _print_metrics(f"{len(summarized)} questions", arm_names, summarized)


@app.command("contamination")
def contamination(
        workers: int = typer.Option(RUN_WORKERS, help="Questions in flight at once."),
        yes: bool = typer.Option(False, "--yes", help="Run without asking to confirm."),
) -> None:
    """Study 0: ask both generators closed book, judge them, and set known_closed_book on questions.jsonl."""
    settings = load_settings()
    questions = _reviewed_questions(settings)
    arm_names = list(CLOSED_BOOK_ARMS)
    _confirm_run(settings, arm_names, questions, yes)
    run_and_save_arms(settings, arm_names, questions, workers)
    records = [record for name in arm_names for record in read_records(results_path(RESULTS_DIR, name))]
    known = known_closed_book_ids(records)
    write_questions(mark_known_closed_book(questions, known), settings.runs.questions)
    typer.echo(f"{len(known & {question.id for question in questions})} of {len(questions)} known closed book.")
    _print_metrics("Closed book, all questions", arm_names, questions)


@app.command("show-chunk")
def show_chunk(
        target: str = typer.Argument(help="A chunk id, or a page URL to list the chunks S1 judged on that page."),
) -> None:
    """A chunk before and after S1 repair, with S1's answers and the golden questions it now helps answer."""
    settings = load_settings()
    if target.startswith(("http://", "https://")):
        typer.echo(page_listing(read_page_repairs(settings.store.lineage_path, target)))
        return
    repair = read_repair(settings.store.lineage_path, target)
    if repair is None:
        raise typer.BadParameter(f"chunk_lineage has no chunk {target}; S1 judges only the chunks QC flagged")
    qdrant = open_qdrant(settings)
    try:
        if not (read_build_complete(qdrant) and read_ingest_s1(qdrant)):
            raise typer.BadParameter("the current index build was made without ingestion S1, so it has no repairs")
        after = read_stored_chunks(qdrant, repair.result_ids)
    finally:
        qdrant.close()
    records = (record for path in sorted(RESULTS_DIR.glob("*.jsonl")) for record in read_records(path))
    helped = helped_questions(repair.result_ids, records, read_questions(settings.runs.questions))
    typer.echo(chunk_view(repair, after, helped))


def _reviewed_questions(settings: Settings) -> list[Question]:
    questions = read_questions(settings.runs.questions)
    if not questions:
        raise typer.BadParameter(f"no reviewed questions in {settings.runs.questions}; run review first")
    return questions


def _confirm_run(settings: Settings, arm_names: list[str], questions: list[Question], yes: bool) -> None:
    runs = len(arm_names) * len(questions) * settings.runs.repeats
    typer.echo(
        f"Arms: {', '.join(arm_names)}. Up to {runs} runs ({len(questions)} questions x "
        f"{settings.runs.repeats} repeats per arm); saved runs are skipped, and a run another arm saved from the "
        f"same pipeline is copied. Each other run calls paid APIs."
    )
    if not yes and not typer.confirm("Run?"):
        raise typer.Abort()


def format_build(build: IndexBuild) -> str:
    lines = [
        f"Indexed {build.chunks} chunks from {build.pages} pages ({build.skipped_pages} pages had no text). "
        f"Left out {build.alias_pages} second copies of a page and {build.repeated_chunks} repeated chunks. "
        f"Embeddings: {build.embedding_tokens} tokens, ${build.cost_usd:.4f}. ingest_s1={build.ingest_s1}"
    ]
    if build.ingest_s1:
        # A rebuild replays stored S1 answers, so this is what the calls cost when first made, not this build's bill.
        lines.append(f"S1 repair and enrich: {build.s1_calls} calls, ${build.s1_cost_usd:.2f} at first-call cost.")
    return "\n".join(lines)


def format_arm_run(arm_run: ArmRun) -> str:
    return (
        f"{arm_run.arm}: ran {arm_run.ran}, copied {arm_run.reused} from arms with the same pipeline, "
        f"{arm_run.already_run} already saved. Spent: pipeline ${arm_run.pipeline_cost_usd:.2f}, "
        f"judge ${arm_run.judge_cost_usd:.2f}."
    )


def _print_metrics(title: str, arm_names: list[str], questions: list[Question]) -> None:
    rows = [arm_metrics(name, read_records(results_path(RESULTS_DIR, name)), questions) for name in arm_names]
    Console().print(metrics_table(title, rows))


def format_plan(
        plans: list[DraftPlan],
        quotas: dict[QuestionCategory, int],
        pages_by_url: dict[str, SourcePage],
        settings: Settings,
        page_count: int,
) -> str:
    """Drafts planned of each category's quota, and the input cost of the pages they send."""
    counts = Counter(plan.category for plan in plans)
    per_category = ", ".join(f"{category} {counts[category]}/{quota}" for category, quota in quotas.items())
    tokens = plan_input_tokens(plans, pages_by_url)
    spec = settings.models.gen_large
    cost_usd = plan_input_cost_usd(plans, pages_by_url, spec)
    return (
        f"{page_count} GTA VI pages. Planned {len(plans)} drafts: {per_category}.\n"
        f"Pages sent to {spec.model}: {tokens} tokens, ${cost_usd:.2f} of input "
        f"before output and reasoning tokens."
    )


def format_answer(result: Answer, trace: Trace) -> str:
    sources = [
        f"{'*' if number in result.citations else ' '} {f'[{number}]':>4} {ranked.relevance:.2f}  {ranked.chunk.url}"
        for number, ranked in enumerate(result.sources, start=1)
    ]
    total = f"Total ${trace.cost_usd:.4f} in {trace.latency_s:.1f}s. Index build ingest_s1={trace.ingest_s1}."
    return "\n".join(
        [result.text, "", "Sources (* cited):", *sources, "", *map(_format_step, trace.steps), total]
    )


def _format_step(step: TraceStep) -> str:
    return (
        f"{step.name:<9} {step.model or '-':<24} {step.input_tokens:>6} in {step.output_tokens:>5} out  "
        f"${step.cost_usd:.4f}  {step.latency_s:.2f}s"
    )


if __name__ == "__main__":
    app()
