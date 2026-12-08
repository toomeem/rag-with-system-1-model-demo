"""A terminal table of arm metrics, printed after a run. report.html is the full write-up."""

from __future__ import annotations

from rich.table import Table

from s1rag.evals.metrics import ArmMetrics, Estimate

# Metric name, column title, and how many decimals to show.
_COLUMNS = (
    ("accuracy", "Accuracy", 2),
    ("unanswerable_handled", "Unans. handled", 2),
    ("distractor_rate", "Distractors", 2),
    ("recall_at_12", "Recall@12", 2),
    ("context_precision", "Ctx precision", 2),
    ("generator_tokens", "Gen tokens", 0),
    ("cost_usd", "$/question", 4),
)


def metrics_table(title: str, rows: list[ArmMetrics]) -> Table:
    table = Table(title=title)
    table.add_column("Arm")
    for _name, header, _decimals in _COLUMNS:
        table.add_column(header, justify="right")
    table.add_column("p50 / p95 s", justify="right")
    for row in rows:
        cells = [format_estimate(row.estimates[name], decimals) for name, _header, decimals in _COLUMNS]
        table.add_row(row.arm, *cells, f"{row.latency_p50_s:.1f} / {row.latency_p95_s:.1f}")
    return table


def format_estimate(estimate: Estimate | None, decimals: int) -> str:
    """The mean with its 95% interval below it. A dash when the metric applies to no question."""
    if estimate is None:
        return "-"
    return f"{estimate.mean:.{decimals}f}\n[{estimate.low:.{decimals}f}, {estimate.high:.{decimals}f}]"
