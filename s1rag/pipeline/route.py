"""S1 router, the routing an arm uses, and random routing for study 2."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

from s1rag.config import ArmSettings, Settings
from s1rag.llm.cache import decide_cached
from s1rag.llm.client import Decision, DecisionAnswers
from s1rag.prompts import load_decision_prompt
from s1rag.schemas import Generator, RouteDecision

PROMPT_VERSION = "route_v2"


@dataclass(frozen=True)
class FixedRoute:
    """Every question goes to the same generator."""

    generator: Generator


@dataclass(frozen=True)
class S1Route:
    """S1 picks the generator for each question."""


@dataclass(frozen=True)
class AssignedRoute:
    """The runner picked the generator, because the choice depends on other runs or on the question's labels."""

    generator: Generator
    by: Literal["random", "oracle"]


Routing = FixedRoute | S1Route | AssignedRoute


@dataclass(frozen=True)
class RoutedArm:
    """An arm from settings.arms and the routing for one question. Build it with config_arm or assigned_arm."""

    arm: ArmSettings
    routing: Routing

    def __post_init__(self) -> None:
        # Results are filed under the arm's name, so a routing its config does not name must never run.
        if not routing_matches(self.arm, self.routing):
            raise ValueError(f"arm {self.arm.name} routes by {self.arm.routing}, which contradicts {self.routing}")

    @property
    def name(self) -> str:
        return self.arm.name


def config_arm(settings: Settings, arm_name: str) -> RoutedArm:
    """An arm whose config names its routing: small, large or s1."""
    arm = settings.arms[arm_name]
    routing = _named_routing(arm)
    if routing is None:
        raise ValueError(f"arm {arm_name} routes by {arm.routing}, so its routes come from the runner")
    return RoutedArm(arm, routing)


def assigned_arm(settings: Settings, arm_name: str, generator: Generator) -> RoutedArm:
    """A random or oracle arm with the generator the runner picked for this question."""
    arm = settings.arms[arm_name]
    # Repeats the rule in routing_matches to narrow arm.routing to what AssignedRoute.by accepts,
    # and to say why in the error.
    if arm.routing != "random" and arm.routing != "oracle":
        raise ValueError(f"arm {arm_name} routes by {arm.routing}, so the runner cannot assign its routes")
    return RoutedArm(arm, AssignedRoute(generator, by=arm.routing))


def routing_matches(arm: ArmSettings, routing: Routing) -> bool:
    """True when the routing is the one the arm's config names, or one the runner may assign to it."""
    if isinstance(routing, AssignedRoute):
        return _named_routing(arm) is None and routing.by == arm.routing
    return routing == _named_routing(arm)


def _named_routing(arm: ArmSettings) -> FixedRoute | S1Route | None:
    """The routing the arm's config names. None for random and oracle, whose routes the runner assigns."""
    if arm.routing == "small" or arm.routing == "large":
        return FixedRoute(arm.routing)
    if arm.routing == "s1":
        return S1Route()
    return None


def request_route(settings: Settings, question: str) -> tuple[RouteDecision, Decision]:
    """Ask S1 how hard the question is. It sees the question and nothing retrieved."""
    prompt = load_decision_prompt(PROMPT_VERSION)
    questions = [template.question() for template in prompt.questions]
    decision = decide_cached(settings, settings.models.s1, prompt, {"question": question}, questions)
    return read_route_decision(decision.answers), decision


def read_route_decision(answers: DecisionAnswers) -> RouteDecision:
    """S1's picks for the two choice questions. A pick outside the options fails validation."""
    complexity, task_type = answers.choices["complexity"], answers.choices["task_type"]
    return RouteDecision.model_validate(
        {
            "complexity": complexity.choice,
            "complexity_probabilities": complexity.probabilities,
            "task_type": task_type.choice,
        }
    )


def generator_for(decision: RouteDecision) -> Generator:
    """Only a complex question goes to the large generator."""
    return "large" if decision.complexity == "complex" else "small"


def random_routes(questions: list[str], large_count: int, seed: int) -> list[Generator]:
    """Send exactly large_count of the questions to the large generator, in the order given.

    Questions are ranked by a hash of the seed and the question, and the first large_count go to large,
    so a rerun with the same seed and count routes each question the same way.
    """
    if not 0 <= large_count <= len(questions):
        raise ValueError(f"large_count {large_count} is outside 0..{len(questions)}")
    ranked = sorted(range(len(questions)), key=lambda index: (_draw(seed, questions[index]), index))
    to_large = set(ranked[:large_count])
    return ["large" if index in to_large else "small" for index in range(len(questions))]


def _draw(seed: int, question: str) -> bytes:
    return hashlib.blake2b(f"{seed}\n{question}".encode("utf-8"), digest_size=8).digest()
