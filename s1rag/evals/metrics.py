"""Per-arm metrics, overall and per question category, with 95% bootstrap confidence intervals.

Each metric is first averaged over a question's repeats, and the bootstrap resamples questions,
so a question run three times counts once.
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urldefrag

from rich.table import Table

from s1rag.experiments.runner import RunRecord
from s1rag.pipeline.trace import ContextStep, FilterStep, GenerateStep, RerankStep, SourceRecord
from s1rag.schemas import Question

BOOTSTRAP_RESAMPLES = 2000
DISTRACTOR_ROLE = "distractor"


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float
    high: float
    # Questions the mean is over. Fewer than the arm's when the metric does not apply to every question.
    questions: int


@dataclass(frozen=True)
class ArmMetrics:
    arm: str
    # Keyed by metric name. None when the metric applies to none of the arm's questions.
    estimates: dict[str, Estimate | None]
    latency_p50_s: float
    latency_p95_s: float


# Value of one record, or None when the metric does not apply to it.
RecordValue = Callable[[RunRecord, Question], float | None]


def accuracy(record: RunRecord, question: Question) -> float:
    return record.judgment.score


def unanswerable_handled(record: RunRecord, question: Question) -> float | None:
    """1 when the bot said the answer is not covered. Only RAG arms have that sentence to look for."""
    if question.category != "unanswerable" or record.trace.ingest_s1 is None:
        return None
    generate_step, filter_step = record.trace.step(GenerateStep), record.trace.step(FilterStep)
    if generate_step is None:
        return float(filter_step is not None and not filter_step.covered)
    return float(generate_step.not_covered)


def distractor_rate(record: RunRecord, question: Question) -> float | None:
    sources = context_sources(record)
    if not sources:
        return None
    return sum(source.source_role == DISTRACTOR_ROLE for source in sources) / len(sources)


def recall_at_keep(record: RunRecord, question: Question) -> float | None:
    """1 when a page the question was written from is among the reranked chunks. Unanswerable questions have none."""
    rerank_step = record.trace.step(RerankStep)
    if rerank_step is None or question.category == "unanswerable":
        return None
    pages = {urldefrag(chunk.url).url for chunk in rerank_step.chunks}
    return float(bool(pages & set(question.source_urls)))


def context_precision(record: RunRecord, question: Question) -> float | None:
    chunks = record.judgment.chunks
    if not chunks:
        return None
    return sum(chunk.relevant for chunk in chunks) / len(chunks)


def generator_tokens(record: RunRecord, question: Question) -> float:
    """Input tokens sent to the generator. 0 when S1 found too little and no generator was called."""
    generate_step = record.trace.step(GenerateStep)
    return 0.0 if generate_step is None else float(generate_step.input_tokens)


def cost_usd(record: RunRecord, question: Question) -> float:
    """The pipeline's API calls, S1 included. The judge is the evaluation's cost, not the arm's."""
    return record.trace.cost_usd


METRICS: dict[str, RecordValue] = {
    "accuracy": accuracy,
    "unanswerable_handled": unanswerable_handled,
    "distractor_rate": distractor_rate,
    "recall_at_12": recall_at_keep,
    "context_precision": context_precision,
    "generator_tokens": generator_tokens,
    "cost_usd": cost_usd,
}


def context_sources(record: RunRecord) -> list[SourceRecord]:
    """The chunks the generator read, in context order."""
    context_step = record.trace.step(ContextStep)
    if context_step is None:
        return []
    filter_step, rerank_step = record.trace.step(FilterStep), record.trace.step(RerankStep)
    ranked = filter_step.chunks if filter_step is not None else rerank_step.chunks if rerank_step else []
    by_id = {source.id: source for source in ranked}
    return [by_id[chunk_id] for chunk_id in context_step.chunk_ids]


def question_means(
        records: list[RunRecord],
        questions_by_id: dict[str, Question],
        value: RecordValue,
) -> list[float]:
    """Each question's mean over its repeats, leaving out records the metric does not apply to."""
    values: dict[str, list[float]] = defaultdict(list)
    for record in records:
        result = value(record, questions_by_id[record.question_id])
        if result is not None:
            values[record.question_id].append(result)
    return [statistics.fmean(question_values) for _question_id, question_values in sorted(values.items())]


def bootstrap(values: list[float], seed: int = 0, resamples: int = BOOTSTRAP_RESAMPLES) -> Estimate | None:
    """The mean and a 95% percentile bootstrap interval. Seeded, so a report rebuild gives the same interval."""
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(resamples))
    return Estimate(
        mean=statistics.fmean(values),
        low=means[int(0.025 * resamples)],
        high=means[int(0.975 * resamples) - 1],
        questions=len(values),
    )


def arm_metrics(arm: str, records: list[RunRecord], questions: list[Question]) -> ArmMetrics:
    """The arm's metrics over the given questions. Records for other questions are left out."""
    questions_by_id = {question.id: question for question in questions}
    kept = [record for record in records if record.question_id in questions_by_id]
    latencies = [record.trace.latency_s for record in kept]
    return ArmMetrics(
        arm=arm,
        estimates={name: bootstrap(question_means(kept, questions_by_id, value)) for name, value in METRICS.items()},
        latency_p50_s=_quantile(latencies, 0.50),
        latency_p95_s=_quantile(latencies, 0.95),
    )


def _quantile(values: list[float], fraction: float) -> float:
    """Linear-interpolated quantile, so p50 and p95 exist for a handful of runs too. NaN when there are none."""
    if not values:
        return float("nan")
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[round(fraction * 100) - 1]


_SUMMARY_COLUMNS = (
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
    for _name, header, _decimals in _SUMMARY_COLUMNS:
        table.add_column(header, justify="right")
    table.add_column("p50 / p95 s", justify="right")
    for row in rows:
        cells = [
            "-"
            if (est := row.estimates[name]) is None
            else f"{est.mean:.{decimals}f}\n[{est.low:.{decimals}f}, {est.high:.{decimals}f}]"
            for name, _header, decimals in _SUMMARY_COLUMNS
        ]
        table.add_row(row.arm, *cells, f"{row.latency_p50_s:.1f} / {row.latency_p95_s:.1f}")
    return table
