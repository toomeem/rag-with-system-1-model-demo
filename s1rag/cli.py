"""Typer CLI: snapshot, ingest, ask, compare, questions, review, contamination, run, report, show-chunk."""

from __future__ import annotations

import typer

from s1rag.ingest.index import rebuild_index
from s1rag.ingest.snapshot import run_snapshot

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
        f"Embeddings: {build.embedding_tokens} tokens, ${build.cost_usd:.4f}. "
        f"ingest_s1={build.ingest_s1}"
    )


if __name__ == "__main__":
    app()