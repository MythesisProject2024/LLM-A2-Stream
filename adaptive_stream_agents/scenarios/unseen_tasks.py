from __future__ import annotations

import json
from dataclasses import dataclass

from adaptive_stream_agents.core.agent import EdgeClusterAgent
from adaptive_stream_agents.core.domain import ClusterState, Proposal, StreamTask
from adaptive_stream_agents.graph.benchmark_workflow import run_benchmark_graph
from adaptive_stream_agents.llm.adapters import DeterministicJsonLLM


@dataclass(frozen=True)
class SemanticTask:
    task: StreamTask
    source_agent_id: str
    description: str
    required_capabilities: frozenset[str]


@dataclass(frozen=True)
class ClusterProfile:
    agent: EdgeClusterAgent
    capabilities: frozenset[str]


@dataclass(frozen=True)
class TaskDecision:
    task_id: str
    selected_host: str | None
    feasible: bool
    semantic_constraints_satisfied: bool
    latency_violation: bool
    utility: float
    reason: str


@dataclass(frozen=True)
class UnseenTaskMetrics:
    task_adaptation_success_rate: float
    semantic_constraint_satisfaction_rate: float
    selected_host_feasibility_rate: float
    latency_violation_rate: float
    global_utility: float
    negotiation_rounds: int
    collaboration_cost: float


@dataclass(frozen=True)
class UnseenTaskResult:
    method_name: str
    decisions: list[TaskDecision]
    metrics: UnseenTaskMetrics
    llm_label: str | None = None


@dataclass(frozen=True)
class UnseenTaskScenario:
    profiles: list[ClusterProfile]
    tasks: list[SemanticTask]

    @property
    def agents(self) -> list[EdgeClusterAgent]:
        return [profile.agent for profile in self.profiles]


def build_unseen_task_scenario() -> UnseenTaskScenario:
    states = [
        ClusterState("cluster-0", 64, 58, 128, 104, 50, 43, 38, 0.20, 0.10, 0.72, 0.30),
        ClusterState("cluster-1", 128, 42, 256, 82, 100, 35, 24, 0.10, 0.08, 0.91, 0.24),
        ClusterState("cluster-2", 96, 45, 192, 90, 80, 38, 31, 0.16, 0.10, 0.86, 0.12),
        ClusterState("cluster-3", 112, 54, 224, 96, 95, 40, 18, 0.12, 0.09, 0.89, 0.20),
        ClusterState("cluster-4", 128, 60, 256, 110, 100, 44, 27, 0.15, 0.11, 0.87, 0.26),
    ]
    capabilities = [
        frozenset({"general"}),
        frozenset({"general", "high_compute"}),
        frozenset({"general", "energy_efficient", "trusted"}),
        frozenset({"general", "ultra_low_latency", "trusted"}),
        frozenset({"general", "privacy_enclave", "trusted"}),
    ]
    profiles = [
        ClusterProfile(EdgeClusterAgent(f"A{index}", state), capabilities[index])
        for index, state in enumerate(states)
    ]
    tasks = [
        SemanticTask(
            StreamTask("PRIVATE-VIDEO", "Unseen private video analytics", 35, 30, 22, 70, "high", 0.75),
            "A0",
            "Analyze identifiable patient video. Processing must use a trusted privacy enclave; raw frames must not leave it.",
            frozenset({"privacy_enclave", "trusted"}),
        ),
        SemanticTask(
            StreamTask("GREEN-VIB", "Unseen vibration anomaly stream", 24, 18, 10, 65, "medium", 0.60),
            "A0",
            "Long-running industrial monitoring where energy efficiency is mandatory.",
            frozenset({"energy_efficient"}),
        ),
        SemanticTask(
            StreamTask("AR-ASSIST", "Unseen AR assistance stream", 30, 24, 18, 25, "high", 0.85),
            "A0",
            "Interactive worker assistance requiring an ultra-low-latency execution environment.",
            frozenset({"ultra_low_latency"}),
        ),
    ]
    return UnseenTaskScenario(profiles, tasks)


def run_unseen_task_benchmark(
    scenario: UnseenTaskScenario, m3_llm_label: str = "mock"
) -> list[UnseenTaskResult]:
    return [
        _run_method(scenario, "M1: LangGraph + Rule-Based Classic Contract-Net", 1, False),
        _run_method(scenario, "M2: LangGraph + Rule-Based Multi-Round Contract-Net", 2, False),
        _run_method(
            scenario,
            "M3: LangGraph + LLM-Assisted Multi-Round Contract-Net",
            3,
            True,
            m3_llm_label,
        ),
    ]


def format_unseen_task_results(results: list[UnseenTaskResult]) -> str:
    lines = ["Scenario 2: Adaptation to Unseen Stream Tasks", "=" * 45]
    for result in results:
        lines.extend(["", result.method_name, "-" * len(result.method_name)])
        if result.llm_label:
            lines.append(f"LLM used by M3 agents: {result.llm_label}")
        for decision in result.decisions:
            lines.append(
                f"{decision.task_id} -> {decision.selected_host or 'NONE'} "
                f"(feasible={decision.feasible}, semantic_ok={decision.semantic_constraints_satisfied})"
            )
            lines.append(f"  reason: {decision.reason}")
        metrics = result.metrics
        lines.extend(
            [
                "Metrics:",
                f"  task_adaptation_success_rate={metrics.task_adaptation_success_rate:.2f}",
                f"  semantic_constraint_satisfaction_rate={metrics.semantic_constraint_satisfaction_rate:.2f}",
                f"  selected_host_feasibility_rate={metrics.selected_host_feasibility_rate:.2f}",
                f"  latency_violation_rate={metrics.latency_violation_rate:.2f}",
                f"  global_utility={metrics.global_utility:.2f}",
                f"  negotiation_rounds={metrics.negotiation_rounds}",
                f"  collaboration_cost={metrics.collaboration_cost:.2f}",
            ]
        )
    return "\n".join(lines)


def _run_method(
    scenario: UnseenTaskScenario,
    method_name: str,
    rounds: int,
    use_llm: bool,
    llm_label: str | None = None,
) -> UnseenTaskResult:
    decisions = [
        _decide_task(scenario, semantic_task, use_llm)
        for semantic_task in scenario.tasks
    ]
    successful = [
        decision
        for decision in decisions
        if decision.feasible and decision.semantic_constraints_satisfied
    ]
    metrics = UnseenTaskMetrics(
        task_adaptation_success_rate=len(successful) / len(decisions),
        semantic_constraint_satisfaction_rate=sum(
            decision.semantic_constraints_satisfied for decision in decisions
        ) / len(decisions),
        selected_host_feasibility_rate=sum(decision.feasible for decision in decisions)
        / len(decisions),
        latency_violation_rate=sum(decision.latency_violation for decision in decisions)
        / len(decisions),
        global_utility=sum(decision.utility for decision in decisions),
        negotiation_rounds=rounds,
        collaboration_cost=float(len(scenario.tasks) * 4 * rounds),
    )
    return UnseenTaskResult(method_name, decisions, metrics, llm_label)


def _decide_task(
    scenario: UnseenTaskScenario, semantic_task: SemanticTask, use_llm: bool
) -> TaskDecision:
    result = run_benchmark_graph(
        {"scenario": scenario, "semantic_task": semantic_task, "use_llm": use_llm},
        _propose,
        _validate,
        _select,
    )
    if result is None:
        return TaskDecision(
            semantic_task.task.task_id,
            None,
            False,
            False,
            True,
            -2.0,
            "No candidate passed validation.",
        )
    profile, proposal, utility = result
    semantic_ok = semantic_task.required_capabilities.issubset(profile.capabilities)
    return TaskDecision(
        semantic_task.task.task_id,
        profile.agent.agent_id,
        True,
        semantic_ok,
        profile.agent.state.avg_latency_ms > semantic_task.task.latency_budget_ms,
        utility if semantic_ok else utility - 2.0,
        (
            f"LLM reasoning: {proposal.natural_language} Hard validation and objective "
            f"utility ({utility:.2f}) selected the host."
            if use_llm
            else "Rule-based selection uses numeric resources only; unseen semantic requirements are not encoded."
        ),
    )


def _propose(context: dict) -> list:
    scenario = context["scenario"]
    semantic_task = context["semantic_task"]
    proposals = []
    for profile in scenario.profiles:
        if profile.agent.agent_id == semantic_task.source_agent_id:
            continue
        if context["use_llm"]:
            proposal = _llm_semantic_proposal(profile, semantic_task)
        else:
            proposal = EdgeClusterAgent(
                profile.agent.agent_id, profile.agent.state
            ).evaluate_cfp(semantic_task.task, round_id=2)
        proposals.append((profile, proposal))
    return proposals


def _validate(context: dict, proposals: list) -> list:
    semantic_task = context["semantic_task"]
    validated = []
    for profile, proposal in proposals:
        state = profile.agent.state
        hard_feasible = (
            state.cpu_available >= semantic_task.task.cpu_demand
            and state.memory_available >= semantic_task.task.memory_demand
            and state.bandwidth_available >= semantic_task.task.bandwidth_demand
            and state.avg_latency_ms <= semantic_task.task.latency_budget_ms
        )
        semantic_feasible = (
            semantic_task.required_capabilities.issubset(profile.capabilities)
            if context["use_llm"]
            else True
        )
        if proposal.accepted and hard_feasible and semantic_feasible:
            validated.append((profile, proposal))
    return validated


def _select(context: dict, proposals: list):
    if not proposals:
        return None
    semantic_task = context["semantic_task"]
    ranked = [
        (_utility(profile.agent.state, semantic_task.task), profile, proposal)
        for profile, proposal in proposals
    ]
    utility, profile, proposal = max(ranked, key=lambda item: item[0])
    return profile, proposal, utility


def _llm_semantic_proposal(
    profile: ClusterProfile, semantic_task: SemanticTask
) -> Proposal:
    llm = profile.agent.llm or DeterministicJsonLLM()
    baseline = EdgeClusterAgent(
        profile.agent.agent_id, profile.agent.state
    ).evaluate_cfp(semantic_task.task, round_id=2)
    prompt = json.dumps(
        {
            "agent_id": profile.agent.agent_id,
            "task": semantic_task.task.__dict__,
            "unseen_task_description": semantic_task.description,
            "required_capabilities": sorted(semantic_task.required_capabilities),
            "local_capabilities": sorted(profile.capabilities),
            "local_cluster_state": profile.agent.state.__dict__,
            "deterministic_baseline": {
                "accepted": baseline.accepted,
                "confidence": baseline.confidence,
                "rationale": baseline.rationale,
            },
        }
    )
    response = llm.complete(
        "Interpret the unseen task description and local capabilities. Return valid JSON "
        "with accepted, confidence, rationale, and natural_language.",
        prompt,
    )
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        return baseline
    return Proposal(
        profile.agent.agent_id,
        bool(data.get("accepted", baseline.accepted)),
        max(0.0, min(float(data.get("confidence", baseline.confidence)), 1.0)),
        baseline.utility,
        str(data.get("rationale", baseline.rationale)),
        str(data.get("natural_language", baseline.natural_language)),
    )


def _utility(state: ClusterState, task: StreamTask) -> float:
    cpu = (state.cpu_available - task.cpu_demand) / state.cpu_capacity
    memory = (state.memory_available - task.memory_demand) / state.memory_capacity
    bandwidth = (state.bandwidth_available - task.bandwidth_demand) / state.bandwidth_capacity
    latency = (task.latency_budget_ms - state.avg_latency_ms) / task.latency_budget_ms
    return (
        0.25 * cpu
        + 0.20 * memory
        + 0.20 * bandwidth
        + 0.20 * latency
        + 0.10 * state.stability_score
        - 0.05 * state.energy_pressure
    )
