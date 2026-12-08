"""Typer CLI: snapshot, ingest, ask, compare, questions, review, contamination, run, report, show-chunk."""

from __future__ import annotations

import typer
from rich.console import Console

from s1rag.config import load_settings
from s1rag.demo.compare import comparison_table, request_comparison
from s1rag.ingest.index import rebuild_index
from s1rag.ingest.snapshot import run_snapshot
from s1rag.pipeline.generate import Answer
from s1rag.pipeline.route import config_arm
from s1rag.pipeline.run import answer, open_query_clients
from s1rag.pipeline.trace import Trace, TraceStep

# The query baseline: no S1 anywhere, always gen_large.
ASK_ARM = "baseline_large"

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
    """Extract, chunk, embed, and index the frozen snapshot."""
    build = rebuild_index()
    typer.echo(
        f"Indexed {build.chunks} chunks from {build.pages} pages "
        f"({build.skipped_pages} pages had no text). "
        f"Left out {build.alias_pages} second copies of a page and {build.repeated_chunks} repeated chunks. "
        f"Embeddings: {build.embedding_tokens} tokens, ${build.cost_usd:.4f}. "
        f"ingest_s1={build.ingest_s1}"
    )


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
def compare(question: str) -> None:
    """Answer one question three ways, side by side: closed book, baseline, all S1."""
    settings = load_settings()
    with open_query_clients(settings) as clients:
        panels = request_comparison(question, settings, clients)
    Console().print(comparison_table(question, panels))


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
