"""Typer CLI: snapshot, ingest, ask, compare, questions, review, contamination, run, report, show-chunk."""

from __future__ import annotations

from pathlib import Path

import typer

from s1rag.ingest.snapshot import DEFAULT_URLS_PATH, run_discover

app = typer.Typer(help="S1-augmented RAG demo for GTA VI.")


@app.callback()
def main() -> None:
    """Local RAG pipeline with system-1 helpers."""


def _run_url_discovery(
        seed: list[str],
        output: Path,
        max_pages: int | None,
) -> None:
    path = run_discover(seed, output=output, max_pages=max_pages)
    typer.echo(f"Wrote {path}")


@app.command("snapshot")
@app.command("discover-urls", hidden=True)
def snapshot(
        seed: list[str] = typer.Option(
            ["https://gta.wiki/"],
            "--seed",
            "-s",
            help="Seed URL(s) for same-site crawl.",
        ),
        output: Path = typer.Option(
            DEFAULT_URLS_PATH,
            "--output",
            "-o",
            help="Where to write the URL catalog JSON.",
        ),
        max_pages: int | None = typer.Option(
            None,
            "--max-pages",
            help="Stop after this many pages per seed (default: no limit).",
        ),
) -> None:
    """Discover same-site URLs from seeds (URL catalog for the frozen snapshot)."""
    _run_url_discovery(seed, output, max_pages)


if __name__ == "__main__":
    app()
