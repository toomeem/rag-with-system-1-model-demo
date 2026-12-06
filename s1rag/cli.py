"""Typer CLI: snapshot, ingest, ask, compare, questions, review, contamination, run, report, show-chunk."""

from __future__ import annotations

import typer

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


if __name__ == "__main__":
    app()