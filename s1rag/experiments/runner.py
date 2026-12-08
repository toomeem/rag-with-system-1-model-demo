"""Run arms over the question set: answer, judge, and save one record per question and repeat."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel

from s1rag.config import REPO_ROOT, ArmSettings, Settings
from s1rag.evals.judge import Judgment, request_judgment
from s1rag.experiments.oracle import oracle_route
from s1rag.ingest.index import read_build_complete, read_ingest_s1
from s1rag.pipeline.route import RoutedArm, assigned_arm, config_arm, generator_for, random_routes, request_route
from s1rag.pipeline.run import QueryClients, answer, open_query_clients
from s1rag.pipeline.trace import ContextStep, Trace
from s1rag.schemas import Question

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
    arm: str
    already_run: int
    ran: int
    pipeline_cost_usd: float
    judge_cost_usd: float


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
) -> RunRecord:
    """Answer one question with the arm, then judge the answer and the chunks the generator read."""
    result, trace = answer(question.question, routed, settings, clients)
    context = [ranked.chunk for ranked in result.sources] if trace.step(ContextStep) is not None else []
    judgment = request_judgment(settings, question, result.text, context)
    return RunRecord(arm=routed.name, question_id=question.id, repeat=repeat, trace=trace, judgment=judgment)


def results_path(results_dir: Path, arm_name: str) -> Path:
    return results_dir / f"{arm_name}.jsonl"


def read_records(path: Path) -> list[RunRecord]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [RunRecord.model_validate_json(line) for line in lines if line.strip()]


def append_record(record: RunRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.model_dump_json() + "\n")


def run_and_save_arm(
        settings: Settings,
        arm_name: str,
        questions: list[Question],
        clients: QueryClients | None,
        workers: int,
        results_dir: Path = RESULTS_DIR,
) -> ArmRun:
    """Run every question and repeat the arm's results file lacks, appending each record as it arrives.

    settings must carry arms.yaml's arms (see settings_with_arms). Calls the paid APIs.
    """
    arm = settings.arms[arm_name]
    check_build(arm, read_current_build(clients))
    path = results_path(results_dir, arm_name)
    done = {(record.question_id, record.repeat) for record in read_records(path)}
    todo = pending_tasks(questions, settings.runs.repeats, done)
    large_count = request_s1_large_count(settings, questions) if arm.routing == "random" else None
    routes = {
        repeat: routes_for_repeat(settings, arm, questions, repeat, large_count)
        for repeat in {repeat for _question, repeat in todo}
    }
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(request_judged_answer, question, repeat, routes[repeat][question.id], settings, clients)
            for question, repeat in todo
        ]
        records = _save_as_completed(futures, path)
    return ArmRun(
        arm=arm_name,
        already_run=len(done),
        ran=len(records),
        pipeline_cost_usd=sum(record.trace.cost_usd for record in records),
        judge_cost_usd=sum(record.judgment.cost_usd for record in records),
    )


def _save_as_completed(futures: list, path: Path) -> list[RunRecord]:
    """Append each record as it arrives. A failure is raised only after the others are saved, as they are paid for."""
    records: list[RunRecord] = []
    errors: list[Exception] = []
    for future in as_completed(futures):
        try:
            record = future.result()
        except Exception as error:  # noqa: BLE001 - see the docstring
            errors.append(error)
            continue
        append_record(record, path)
        records.append(record)
    if errors:
        raise ExceptionGroup(f"{len(errors)} of {len(futures)} runs failed; a rerun retries only those", errors)
    return records


def run_and_save_arms(
        settings: Settings,
        arm_names: list[str],
        questions: list[Question],
        workers: int,
        results_dir: Path = RESULTS_DIR,
) -> list[ArmRun]:
    """Run each arm in turn. The index is opened only when an arm reads it. Calls the paid APIs."""
    # A missing judge key would otherwise surface only after the paid answer it was meant to grade.
    settings.api_key(settings.models.judge.provider)
    needs_index = any(settings.arms[name].rag is not False for name in arm_names)
    with open_query_clients(settings) if needs_index else nullcontext(None) as clients:
        return [run_and_save_arm(settings, name, questions, clients, workers, results_dir) for name in arm_names]
