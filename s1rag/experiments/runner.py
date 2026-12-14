"""Run arms over the question set: answer, judge, and save one record per question and repeat.

Arms that run the same pipeline share answers. When any arm has saved a record for the same index build, filter
setting, generator, question and repeat, the runner copies it instead of paying for it again. Duplicate arms then
cost nothing, and a routed arm pays only for the questions no fixed arm has answered on its route.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel
from rich.table import Table

from s1rag.config import REPO_ROOT, ArmSettings, Settings
from s1rag.evals.judge import Judgment, request_judgment
from s1rag.ingest.index import read_build_complete, read_ingest_s1
from s1rag.jsonl import append_jsonl, read_jsonl
from s1rag.parallel import map_and_save
from s1rag.pipeline.route import RoutedArm, assigned_arm, config_arm, generator_for, random_routes, request_route
from s1rag.pipeline.run import QueryClients, answer_with_route, open_query_clients, request_route_steps
from s1rag.pipeline.trace import AssignedRouteStep, ContextStep, S1RouteStep, Trace, TraceStep
from s1rag.schemas import Generator, Question

if TYPE_CHECKING:
    from s1rag.evals.metrics import ArmMetrics, Estimate

ARMS_PATH = Path(__file__).resolve().parent / "arms.yaml"
RESULTS_DIR = REPO_ROOT / "s1rag" / "data" / "results"


class RunRecord(BaseModel):
    """One line of results/<arm>.jsonl."""

    arm: str
    question_id: str
    repeat: int
    trace: Trace
    judgment: Judgment


@dataclass(frozen=True)
class Studies:
    """Every arm, from config.yaml and arms.yaml, and the arms each study compares."""

    arms: dict[str, ArmSettings]
    studies: dict[str, list[str]]


@dataclass(frozen=True)
class ArmRun:
    """What one run of an arm did. Costs cover only the records it paid for, not the ones it copied."""

    arm: str
    already_run: int
    ran: int
    reused: int
    pipeline_cost_usd: float
    judge_cost_usd: float


@dataclass(frozen=True)
class TaskResult:
    record: RunRecord
    reused: bool


# Everything that decides an answer apart from sampling: reads the index, which build, filter on, generator.
PipelineKey = tuple[bool, bool | None, bool, Generator]
Donors = dict[tuple[PipelineKey, str, int], RunRecord]


def parse_studies(config_arms: dict[str, ArmSettings], payload: dict) -> Studies:
    """Merge arms.yaml's arms into config.yaml's. A name defined twice, or a study naming no arm, is an error."""
    extra = {name: ArmSettings(name=name, **arm) for name, arm in payload.get("arms", {}).items()}
    twice = sorted(config_arms.keys() & extra.keys())
    if twice:
        raise ValueError(f"arms defined in both config.yaml and arms.yaml: {', '.join(twice)}")
    arms = {**config_arms, **extra}
    studies = {study: list(names) for study, names in payload.get("studies", {}).items()}
    unknown = sorted({name for names in studies.values() for name in names} - arms.keys())
    if unknown:
        raise ValueError(f"studies name arms that are not defined: {', '.join(unknown)}")
    return Studies(arms, studies)


def read_studies(settings: Settings, path: Path = ARMS_PATH) -> Studies:
    return parse_studies(settings.arms, yaml.safe_load(path.read_text(encoding="utf-8")))


def selected_arms(studies: Studies, study_names: Iterable[str], arm_names: Iterable[str]) -> list[str]:
    """The named studies' arms, then the named arms, each once, in the order named."""
    unknown_studies = sorted(set(study_names) - studies.studies.keys())
    unknown_arms = sorted(set(arm_names) - studies.arms.keys())
    if unknown_studies or unknown_arms:
        raise ValueError(f"unknown studies {unknown_studies} or arms {unknown_arms}")
    named = [arm for study in study_names for arm in studies.studies[study]] + list(arm_names)
    return list(dict.fromkeys(named))


def settings_with_arms(settings: Settings, arms: dict[str, ArmSettings]) -> Settings:
    """Settings whose arms include arms.yaml's, so config_arm and assigned_arm can find them."""
    return settings.model_copy(update={"arms": arms})


def check_build(arm: ArmSettings, build_ingest_s1: bool | None) -> None:
    """Refuse an arm the current index build cannot serve. build_ingest_s1 is None when there is no finished build."""
    if arm.rag is False:
        return
    if build_ingest_s1 is None:
        raise RuntimeError(f"arm {arm.name} reads the index, and there is no finished index build")
    if arm.ingest_s1 is not None and arm.ingest_s1 != build_ingest_s1:
        raise RuntimeError(f"arm {arm.name} needs ingest_s1={arm.ingest_s1}; the current build has {build_ingest_s1}")


def read_current_build(clients: QueryClients | None) -> bool | None:
    """The finished build's ingest_s1, or None when there are no clients or the build stopped partway."""
    if clients is None or not read_build_complete(clients.qdrant):
        return None
    return read_ingest_s1(clients.qdrant)


def request_s1_large_count(settings: Settings, questions: list[Question]) -> int:
    """How many questions the S1 router sends to gen_large. Random routing sends the same number."""
    return sum(generator_for(request_route(settings, question.question)[0]) == "large" for question in questions)


def routes_for_repeat(
        settings: Settings,
        arm: ArmSettings,
        questions: list[Question],
        repeat: int,
        large_count: int | None,
) -> dict[str, RoutedArm]:
    """Each question's routed arm. Random routing is seeded by the repeat, so a rerun routes the same way."""
    if arm.routing == "oracle":
        return {question.id: assigned_arm(settings, arm.name, oracle_route(question)) for question in questions}
    if arm.routing == "random":
        if large_count is None:
            raise ValueError("random routing needs the S1 router's large count")
        generators = random_routes([question.question for question in questions], large_count, seed=repeat)
        return {
            question.id: assigned_arm(settings, arm.name, generator)
            for question, generator in zip(questions, generators, strict=True)
        }
    routed = config_arm(settings, arm.name)
    return {question.id: routed for question in questions}


def pilot_questions(questions: list[Question], limit: int | None) -> list[Question]:
    """All questions, or the first limit by id. Ids are hashes, so the first few by id mix the categories."""
    if limit is None:
        return questions
    return sorted(questions, key=lambda question: question.id)[:limit]


def pipeline_key(arm: ArmSettings, build_ingest_s1: bool | None, generator: Generator) -> PipelineKey:
    rag = arm.rag is not False
    return rag, build_ingest_s1 if rag else None, bool(arm.filter), generator


def record_generator(record: RunRecord, arm: ArmSettings) -> Generator:
    """The generator the record's question was routed to: its route step's, or the arm's fixed one."""
    for step in record.trace.steps:
        if isinstance(step, (S1RouteStep, AssignedRouteStep)):
            return step.generator
    if arm.routing == "small" or arm.routing == "large":
        return arm.routing
    raise ValueError(f"a record of arm {arm.name}, which routes by {arm.routing}, has no route step")


def donor_records(arms: dict[str, ArmSettings], records_by_arm: dict[str, list[RunRecord]]) -> Donors:
    """Saved records by the pipeline that made them, the question and the repeat. The first arm listed wins."""
    donors: Donors = {}
    for name, records in records_by_arm.items():
        arm = arms[name]
        for record in records:
            key = pipeline_key(arm, record.trace.ingest_s1, record_generator(record, arm))
            donors.setdefault((key, record.question_id, record.repeat), record)
    return donors


def reused_record(donor: RunRecord, arm_name: str, route_steps: list[TraceStep]) -> RunRecord:
    """The donor's answer and judgment filed under this arm, with this arm's route step in front."""
    steps = [*route_steps, *(step for step in donor.trace.steps if step.name != "route")]
    trace = donor.trace.model_copy(update={"arm": arm_name, "steps": steps})
    return donor.model_copy(update={"arm": arm_name, "trace": trace})


def pending_tasks(questions: list[Question], repeats: int, done: set[tuple[str, int]]) -> list[tuple[Question, int]]:
    return [
        (question, repeat)
        for repeat in range(repeats)
        for question in questions
        if (question.id, repeat) not in done
    ]


def request_judged_answer(
        question: Question,
        repeat: int,
        routed: RoutedArm,
        settings: Settings,
        clients: QueryClients | None,
        build_ingest_s1: bool | None,
        donors: Donors,
) -> TaskResult:
    """Route the question, then copy a saved answer from the same pipeline, or answer and judge it.

    S1 routing calls S1 (cached). Only a question with no saved answer calls the generator and the judge, and both
    replay a cached reply when this repeat sent the same messages before.
    """
    generator, route_steps = request_route_steps(question.question, settings, routed.routing)
    donor = donors.get((pipeline_key(routed.arm, build_ingest_s1, generator), question.id, repeat))
    if donor is not None:
        return TaskResult(reused_record(donor, routed.name, route_steps), reused=True)
    result, trace = answer_with_route(
        question.question, routed, settings, clients, generator, route_steps, sample=repeat
    )
    context = [ranked.chunk for ranked in result.sources] if trace.step(ContextStep) is not None else []
    judgment = request_judgment(settings, question, result.text, context)
    record = RunRecord(arm=routed.name, question_id=question.id, repeat=repeat, trace=trace, judgment=judgment)
    return TaskResult(record, reused=False)


def results_path(results_dir: Path, arm_name: str) -> Path:
    return results_dir / f"{arm_name}.jsonl"


def read_records(path: Path) -> list[RunRecord]:
    return [RunRecord.model_validate(row) for row in read_jsonl(path)]


def append_record(record: RunRecord, path: Path) -> None:
    append_jsonl(path, record)


def run_and_save_arm(
        settings: Settings,
        arm_name: str,
        questions: list[Question],
        clients: QueryClients | None,
        workers: int,
        results_dir: Path = RESULTS_DIR,
        limit: int | None = None,
) -> ArmRun:
    """Run every question and repeat the arm's results file lacks, appending each record as it arrives.

    limit runs only that many questions (see pilot_questions); routes are still drawn over all of them, so a later
    full run agrees with the pilot. settings must carry arms.yaml's arms (see settings_with_arms). Calls the paid APIs.
    """
    arm = settings.arms[arm_name]
    build = read_current_build(clients)
    check_build(arm, build)
    path = results_path(results_dir, arm_name)
    done = {(record.question_id, record.repeat) for record in read_records(path)}
    todo = pending_tasks(pilot_questions(questions, limit), settings.runs.repeats, done)
    routes = _routes_by_repeat(settings, arm, questions, {repeat for _question, repeat in todo})
    donors = donor_records(settings.arms, read_records_by_arm(list(settings.arms), results_dir))
    results = map_and_save(
        todo,
        lambda task: request_judged_answer(
            task[0], task[1], routes[task[1]][task[0].id], settings, clients, build, donors
        ),
        lambda result: append_record(result.record, path),
        max_workers=workers,
        error_label="runs",
    )
    paid = [result.record for result in results if not result.reused]
    return ArmRun(
        arm=arm_name,
        already_run=len(done),
        ran=len(paid),
        reused=len(results) - len(paid),
        pipeline_cost_usd=sum(record.trace.cost_usd for record in paid),
        judge_cost_usd=sum(record.judgment.cost_usd for record in paid),
    )


def read_records_by_arm(arm_names: list[str], results_dir: Path) -> dict[str, list[RunRecord]]:
    return {name: read_records(results_path(results_dir, name)) for name in arm_names}


def _routes_by_repeat(
        settings: Settings,
        arm: ArmSettings,
        questions: list[Question],
        repeats: set[int],
) -> dict[int, dict[str, RoutedArm]]:
    large_count = request_s1_large_count(settings, questions) if arm.routing == "random" and repeats else None
    return {repeat: routes_for_repeat(settings, arm, questions, repeat, large_count) for repeat in repeats}


def oracle_route(question: Question) -> Generator:
    """Route by the reviewer's label, which the S1 router never sees."""
    return "large" if question.difficulty == "hard" else "small"


CLOSED_BOOK_ARMS = ("closed_book_small", "closed_book_large")


def known_closed_book_ids(records: list[RunRecord]) -> set[str]:
    """Questions either generator got correct closed book in any repeat."""
    return {
        record.question_id
        for record in records
        if record.arm in CLOSED_BOOK_ARMS and record.judgment.verdict.score == "correct"
    }


def mark_known_closed_book(questions: list[Question], known: set[str]) -> list[Question]:
    """Set known_closed_book from this check alone, so a rerun also clears a flag it no longer earns."""
    return [question.model_copy(update={"known_closed_book": question.id in known}) for question in questions]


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
        cells = [format_estimate(row.estimates[name], decimals) for name, _header, decimals in _SUMMARY_COLUMNS]
        table.add_row(row.arm, *cells, f"{row.latency_p50_s:.1f} / {row.latency_p95_s:.1f}")
    return table


def format_estimate(estimate: Estimate | None, decimals: int) -> str:
    """The mean with its 95% interval below it. A dash when the metric applies to no question."""
    if estimate is None:
        return "-"
    return f"{estimate.mean:.{decimals}f}\n[{estimate.low:.{decimals}f}, {estimate.high:.{decimals}f}]"


def run_and_save_arms(
        settings: Settings,
        arm_names: list[str],
        questions: list[Question],
        workers: int,
        results_dir: Path = RESULTS_DIR,
        limit: int | None = None,
) -> list[ArmRun]:
    """Run each arm in turn. The index is opened only when an arm reads it. Calls the paid APIs."""
    # A missing judge key would otherwise surface only after the paid answer it was meant to grade.
    settings.api_key(settings.models.judge.provider)
    needs_index = any(settings.arms[name].rag is not False for name in arm_names)
    with open_query_clients(settings) if needs_index else nullcontext(None) as clients:
        return [
            run_and_save_arm(settings, name, questions, clients, workers, results_dir, limit) for name in arm_names
        ]
