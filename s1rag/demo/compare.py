"""Side-by-side: closed book, baseline, all S1 for one question."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import urlsplit

from rich.table import Table
from rich.text import Text

from s1rag.config import Settings
from s1rag.pipeline.generate import Answer
from s1rag.pipeline.run import QueryClients, answer
from s1rag.pipeline.s1_filter import MIN_KEPT
from s1rag.pipeline.trace import Trace, TraceStep

# Title and arm of each panel, left to right.
PANELS = (("Closed book", "closed_book_large"), ("Baseline", "baseline_large"), ("All S1", "all_s1"))


@dataclass(frozen=True)
class Panel:
    title: str
    arm: str
    answer: Answer
    trace: Trace


def request_comparison(question: str, settings: Settings, clients: QueryClients) -> list[Panel]:
    """Run the three arms at once on the current index build. Each run calls the paid APIs."""

    def request_panel(panel: tuple[str, str]) -> Panel:
        title, arm = panel
        result, trace = answer(question, arm, settings, clients)
        return Panel(title, arm, result, trace)

    # The audience waits for the slowest arm, not for all three in turn.
    with ThreadPoolExecutor(max_workers=len(PANELS)) as pool:
        return list(pool.map(request_panel, PANELS))


def comparison_table(question: str, panels: list[Panel]) -> Table:
    # Text, not str: rich would read an answer's [2] as markup.
    table = Table(title=Text(question), caption=Text(_build_note(panels)), expand=True)
    for panel in panels:
        table.add_column(Text(f"{panel.title} ({panel.arm})"), ratio=1, overflow="fold")
    table.add_row(*(Text(panel_text(panel)) for panel in panels))
    return table


def panel_text(panel: Panel) -> str:
    """What one panel shows, top to bottom: route, answer, chunks, then cost and latency."""
    steps = {step.name: step for step in panel.trace.steps}
    parts = [
        _route_line(steps.get("route")),
        panel.answer.text,
        _chunk_lines(panel.answer, steps.get("filter")),
        _cost_line(panel.trace, steps.get("generate")),
    ]
    return "\n\n".join(part for part in parts if part)


def _build_note(panels: list[Panel]) -> str:
    builds = {panel.trace.ingest_s1 for panel in panels} - {None}
    return "Index build ingest_s1=" + ", ".join(str(build) for build in sorted(builds))


def _route_line(step: TraceStep | None) -> str:
    if step is None:
        return ""
    outputs = step.outputs
    if "complexity" not in outputs:
        return f"Route: gen_{outputs['generator']} ({step.inputs['routing']})"
    return (
        f"Route: gen_{outputs['generator']}. "
        f"S1 called it {outputs['complexity']}, {outputs['task_type']}: {outputs['reason']}"
    )


def _chunk_lines(result: Answer, filter_step: TraceStep | None) -> str:
    if filter_step is None:
        if not result.sources:
            return ""
        lines = [_source_line(number, ranked.chunk.url, result) for number, ranked in enumerate(result.sources, 1)]
        return "\n".join(["Sources (* cited):", *lines])
    verdicts = filter_step.outputs["chunks"]
    kept = [verdict for verdict in verdicts if verdict["kept"]]
    dropped = [verdict for verdict in verdicts if not verdict["kept"]]
    lines = [f"S1 kept {len(kept)} of {len(verdicts)} chunks (* cited):"]
    for number, verdict in enumerate(kept, 1):
        lines.append(f"{_source_line(number, verdict['url'], result)}: {_kept_reason(verdict)}")
    if dropped:
        lines.append(f"S1 dropped {len(dropped)}:")
    lines += [f"       {_short_url(verdict['url'])}: {verdict['reason']}" for verdict in dropped]
    return "\n".join(lines)


def _source_line(number: int, url: str, result: Answer) -> str:
    return f"{'*' if number in result.citations else ' '} {f'[{number}]':>4} {_short_url(url)}"


def _kept_reason(verdict: dict[str, object]) -> str:
    if verdict["relevant"]:
        return str(verdict["reason"])
    return f"not relevant, kept so the generator has {MIN_KEPT} chunks. {verdict['reason']}"


def _short_url(url: str) -> str:
    """The page and section without the host, so a source fits in a narrow column."""
    parts = urlsplit(url)
    page = parts.path.removeprefix("/w/")
    return f"{page}#{parts.fragment}" if parts.fragment else page


def _cost_line(trace: Trace, generate_step: TraceStep | None) -> str:
    total = f"${trace.cost_usd:.4f} in {trace.latency_s:.1f}s"
    if generate_step is None:
        return f"{total}. No generator call: S1 found too little to answer from."
    return f"{total}. {generate_step.model} read {generate_step.input_tokens} tokens."
