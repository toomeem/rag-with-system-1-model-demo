"""Side-by-side: closed book, baseline, all S1 for one question."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import urlsplit

from rich.table import Table
from rich.text import Text

from s1rag.config import Settings
from s1rag.pipeline.generate import Answer
from s1rag.pipeline.route import config_arm
from s1rag.pipeline.run import QueryClients, answer
from s1rag.pipeline.s1_filter import MIN_KEPT
from s1rag.pipeline.trace import AssignedRouteStep, FilterStep, GenerateStep, S1RouteStep, Trace, VerdictRecord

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
        result, trace = answer(question, config_arm(settings, arm), settings, clients)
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
    trace = panel.trace
    parts = [
        _route_line(trace),
        panel.answer.text,
        _chunk_lines(panel.answer, trace.step(FilterStep)),
        _cost_line(trace),
    ]
    return "\n\n".join(part for part in parts if part)


def _build_note(panels: list[Panel]) -> str:
    builds = {panel.trace.ingest_s1 for panel in panels} - {None}
    return "Index build ingest_s1=" + ", ".join(str(build) for build in sorted(builds))


def _route_line(trace: Trace) -> str:
    s1_step, assigned_step = trace.step(S1RouteStep), trace.step(AssignedRouteStep)
    if s1_step is not None:
        decision = s1_step.decision
        sureness = decision.complexity_probabilities.get(decision.complexity, 0.0)
        return (
            f"Route: gen_{s1_step.generator}. "
            f"S1 called it {decision.complexity} (p={sureness:.2f}), {decision.task_type}"
        )
    if assigned_step is not None:
        return f"Route: gen_{assigned_step.generator} ({assigned_step.routing})"
    return ""


def _chunk_lines(result: Answer, filter_step: FilterStep | None) -> str:
    if filter_step is None:
        if not result.sources:
            return ""
        lines = [_source_line(number, ranked.chunk.url, result) for number, ranked in enumerate(result.sources, 1)]
        return "\n".join(["Sources (* cited):", *lines])
    if not filter_step.covered:
        return _not_covered_lines(filter_step.chunks)
    kept = [verdict for verdict in filter_step.chunks if verdict.kept]
    dropped = [verdict for verdict in filter_step.chunks if not verdict.kept]
    lines = [f"S1 kept {len(kept)} of {len(filter_step.chunks)} chunks (* cited):"]
    for number, verdict in enumerate(kept, 1):
        lines.append(f"{_source_line(number, verdict.url, result)}: {_kept_label(verdict)}")
    if dropped:
        lines.append(f"S1 dropped {len(dropped)}:")
    lines += [f"       {_short_url(verdict.url)}: p={verdict.probability:.2f}" for verdict in dropped]
    return "\n".join(lines)


def _not_covered_lines(verdicts: list[VerdictRecord]) -> str:
    """No generator ran, so nothing was kept for it. Show what S1 thought of each chunk."""
    relevant = sum(verdict.relevant for verdict in verdicts)
    lines = [f"S1 found {relevant} of {len(verdicts)} chunks relevant:"]
    for verdict in verdicts:
        label = "relevant" if verdict.relevant else "not relevant"
        lines.append(f"       {_short_url(verdict.url)}: {label}, p={verdict.probability:.2f}")
    return "\n".join(lines)


def _source_line(number: int, url: str, result: Answer) -> str:
    return f"{'*' if number in result.citations else ' '} {f'[{number}]':>4} {_short_url(url)}"


def _kept_label(verdict: VerdictRecord) -> str:
    if verdict.relevant:
        return f"p={verdict.probability:.2f}"
    return f"p={verdict.probability:.2f}, not relevant, kept so the generator has {MIN_KEPT} chunks"


def _short_url(url: str) -> str:
    """The page and section without the host, so a source fits in a narrow column."""
    parts = urlsplit(url)
    page = parts.path.removeprefix("/w/")
    return f"{page}#{parts.fragment}" if parts.fragment else page


def _cost_line(trace: Trace) -> str:
    total = f"${trace.cost_usd:.4f} in {trace.latency_s:.1f}s"
    replayed = _cached_s1_calls(trace)
    if replayed:
        # The audience should know the numbers are the first run's, not what this run just spent.
        total += f" (includes {replayed} cached S1 calls at their first-run cost and latency)"
    generate_step = trace.step(GenerateStep)
    if generate_step is None:
        return f"{total}. No generator call: S1 found too little to answer from."
    return f"{total}. {generate_step.model} read {generate_step.input_tokens} tokens."


def _cached_s1_calls(trace: Trace) -> int:
    route_step, filter_step = trace.step(S1RouteStep), trace.step(FilterStep)
    routed = int(route_step is not None and route_step.cached)
    filtered = int(filter_step is not None and filter_step.cached)
    return routed + filtered
