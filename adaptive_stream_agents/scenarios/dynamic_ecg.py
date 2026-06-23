from __future__ import annotations

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from adaptive_stream_agents.core.agent import EdgeClusterAgent
from adaptive_stream_agents.core.domain import ClusterState, StreamTask
from adaptive_stream_agents.graph.langgraph_contractnet import ContractNetConfig, LangGraphContractNetSession
from adaptive_stream_agents.graph.benchmark_workflow import run_benchmark_graph


CRITICALITY_WEIGHT = {"low": 1.0, "medium": 1.5, "high": 2.0, "emergency": 3.0}


@dataclass(frozen=True)
class WorkloadPoint:
    cpu_used: float
    memory_used: float
    bandwidth_used: float
    latency_ms: float


@dataclass(frozen=True)
class DynamicEcgScenario:
    agents: list[EdgeClusterAgent]
    task: StreamTask
    initiator_id: str
    horizon: Mapping[str, tuple[WorkloadPoint, ...]]


@dataclass(frozen=True)
class DynamicEcgMetrics:
    selected_host: str | None
    confidence: float
    current_feasibility: float
    horizon_feasibility_rate: float
    qos_violation_rate: float
    latency_deadline_violation_rate: float
    minimum_resource_margin: float
    post_migration_stability: float
    prediction_aware_regret: float
    global_utility: float
    negotiation_rounds: int
    collaboration_cost: float
    collaboration_time_ms: float


@dataclass(frozen=True)
class DynamicEcgBenchmarkResult:
    method_name: str
    metrics: DynamicEcgMetrics
    reason: str
    llm_label: str | None = None


def build_dynamic_ecg_scenario() -> DynamicEcgScenario:
    task = StreamTask(
        task_id="ECG-DYN",
        stream_type="ECG",
        cpu_demand=28.0,
        memory_demand=16.0,
        bandwidth_demand=10.0,
        latency_budget_ms=45,
        criticality="high",
        dynamicity=0.90,
    )

    horizon = {
        "A0": _trace((60, 104, 44, 40), (61, 105, 45, 42), 11),
        "A1": _trace((52, 90, 36, 30), (55, 96, 39, 32), 11),
        "A2": _trace((36, 65, 30, 28), (96, 132, 70, 58), 11),
        "A3": _trace((58, 102, 46, 33), (62, 109, 51, 35), 11),
        "A4": _trace((112, 222, 78, 34), (119, 232, 86, 38), 11),
    }
    states = [
        _state_from_trace("cluster-0", 64, 128, 50, horizon["A0"], 0.72, 0.30),
        _state_from_trace("cluster-1", 110, 192, 90, horizon["A1"], 0.90, 0.22),
        _state_from_trace("cluster-2", 128, 200, 90, horizon["A2"], 0.74, 0.26),
        _state_from_trace("cluster-3", 96, 192, 85, horizon["A3"], 0.84, 0.27),
        _state_from_trace("cluster-4", 128, 256, 95, horizon["A4"], 0.78, 0.40),
    ]
    agents = [EdgeClusterAgent(f"A{index}", state) for index, state in enumerate(states)]
    return DynamicEcgScenario(agents=agents, task=task, initiator_id="A0", horizon=MappingProxyType(horizon))


def run_dynamic_ecg_benchmark(
    scenario: DynamicEcgScenario,
    m3_llm_label: str = "mock",
    max_rounds: int = 3,
    consensus_margin: float = 0.15,
    epsilon: float = 0.03,
    min_score: float = 0.60,
) -> list[DynamicEcgBenchmarkResult]:
    return [
        _run_classic_contract_net(scenario),
        _run_rule_based_multi_round(scenario),
        _run_llm_langgraph_multi_round(
            scenario,
            m3_llm_label,
            max_rounds=max_rounds,
            consensus_margin=consensus_margin,
            epsilon=epsilon,
            min_score=min_score,
        ),
    ]


def format_dynamic_ecg_results(results: list[DynamicEcgBenchmarkResult]) -> str:
    lines = ["Scenario 1: Dynamic ECG Offloading Benchmark", "=" * 45]
    for result in results:
        metrics = result.metrics
        lines.extend(["", result.method_name, "-" * len(result.method_name)])
        if result.llm_label:
            lines.append(f"LLM used by M3 agents: {result.llm_label}")
        lines.append(f"selected_host={metrics.selected_host or 'NONE'} confidence={metrics.confidence:.2f}")
        lines.append(f"reason: {result.reason}")
        lines.extend(
            [
                "Metrics:",
                f"  current_feasibility={metrics.current_feasibility:.2f}",
                f"  horizon_feasibility_rate={metrics.horizon_feasibility_rate:.2f}",
                f"  qos_violation_rate={metrics.qos_violation_rate:.2f}",
                f"  latency_deadline_violation_rate={metrics.latency_deadline_violation_rate:.2f}",
                f"  minimum_resource_margin={metrics.minimum_resource_margin:.2f}",
                f"  post_migration_stability={metrics.post_migration_stability:.2f}",
                f"  prediction_aware_regret={metrics.prediction_aware_regret:.2f}",
                f"  global_utility={metrics.global_utility:.2f}",
                f"  negotiation_rounds={metrics.negotiation_rounds}",
                f"  collaboration_cost={metrics.collaboration_cost:.2f}",
                f"  collaboration_time_ms={metrics.collaboration_time_ms:.2f}",
            ]
        )
    return "\n".join(lines)


def _run_classic_contract_net(scenario: DynamicEcgScenario) -> DynamicEcgBenchmarkResult:
    selected_host, confidence = run_benchmark_graph(
        {"scenario": scenario},
        lambda context: [
            EdgeClusterAgent(agent.agent_id, agent.state).evaluate_cfp(
                context["scenario"].task, round_id=1
            )
            for agent in context["scenario"].agents
            if agent.agent_id != context["scenario"].initiator_id
        ],
        lambda _context, proposals: [proposal for proposal in proposals if proposal.accepted],
        lambda _context, proposals: _select_proposal_by_confidence(proposals),
    )
    return DynamicEcgBenchmarkResult(
        "M1: LangGraph + Rule-Based Classic Contract-Net",
        _compute_metrics(scenario, selected_host, confidence, negotiation_rounds=1),
        "Single-round award using only the current state at time t.",
    )


def _run_rule_based_multi_round(scenario: DynamicEcgScenario) -> DynamicEcgBenchmarkResult:
    selected_host, confidence = run_benchmark_graph(
        {"scenario": scenario},
        lambda context: [
            agent.agent_id
            for agent in context["scenario"].agents
            if agent.agent_id != context["scenario"].initiator_id
        ],
        lambda context, candidates: [
            agent_id
            for agent_id in candidates
            if _horizon_feasibility_rate(context["scenario"], agent_id) > 0
        ],
        lambda context, candidates: _select_candidate_by_utility(
            context["scenario"], candidates
        ),
    )

    return DynamicEcgBenchmarkResult(
        "M2: LangGraph + Rule-Based Multi-Round Contract-Net",
        _compute_metrics(scenario, selected_host, confidence, negotiation_rounds=2),
        "Prediction-aware refinement selects the host with the best utility over t..t+10.",
    )


def _run_llm_langgraph_multi_round(
    scenario: DynamicEcgScenario,
    llm_label: str,
    max_rounds: int,
    consensus_margin: float,
    epsilon: float,
    min_score: float,
) -> DynamicEcgBenchmarkResult:
    session = LangGraphContractNetSession(
        agents=scenario.agents,
        task=scenario.task,
        initiator_id=scenario.initiator_id,
        config=ContractNetConfig(
            max_rounds=max_rounds,
            consensus_margin=consensus_margin,
            epsilon=epsilon,
            min_score=min_score,
        ),
    )
    session.run()
    result = run_benchmark_graph(
        {"scenario": scenario},
        lambda context: [
            agent.evaluate_cfp(
                context["scenario"].task,
                round_id=2,
                refinement="Evaluate the full predicted workload horizon before proposing.",
            )
            for agent in context["scenario"].agents
            if agent.agent_id != context["scenario"].initiator_id
        ],
        _validate_dynamic_llm_proposals,
        _select_dynamic_llm_by_utility,
    )
    if result is None:
        selected_host, confidence = None, 0.0
    else:
        proposal, _utility = result
        selected_host, confidence = proposal.agent_id, proposal.confidence
    return DynamicEcgBenchmarkResult(
        "M3: LangGraph + LLM-Assisted Multi-Round Contract-Net",
        _compute_metrics(scenario, selected_host, confidence, negotiation_rounds=max_rounds),
        "LangGraph agents use the selected LLM for CFP/refinement reasoning. Hard "
        "constraints validate proposals and objective utility selects the final host; "
        "LLM confidence is not used for ranking.",
        llm_label,
    )


def _select_proposal_by_confidence(proposals: list) -> tuple[str | None, float]:
    if not proposals:
        return None, 0.0
    best = max(proposals, key=lambda proposal: proposal.confidence)
    return best.agent_id, best.confidence


def _select_candidate_by_utility(
    scenario: DynamicEcgScenario, candidates: list[str]
) -> tuple[str | None, float]:
    if not candidates:
        return None, 0.0
    utility, selected = max(
        [(_horizon_utility(scenario, agent_id), agent_id) for agent_id in candidates],
        key=lambda item: item[0],
    )
    confidence = max(0.0, min(1.0, utility / CRITICALITY_WEIGHT[scenario.task.criticality]))
    return selected, confidence


def _validate_dynamic_llm_proposals(context: dict, proposals: list) -> list:
    scenario = context["scenario"]
    valid = []
    for proposal in proposals:
        agent = next(agent for agent in scenario.agents if agent.agent_id == proposal.agent_id)
        current_feasible = (
            agent.state.cpu_available >= scenario.task.cpu_demand
            and agent.state.memory_available >= scenario.task.memory_demand
            and agent.state.bandwidth_available >= scenario.task.bandwidth_demand
            and agent.state.avg_latency_ms <= scenario.task.latency_budget_ms
        )
        horizon_feasible = _horizon_feasibility_rate(scenario, proposal.agent_id) == 1.0
        if proposal.accepted and current_feasible and horizon_feasible:
            valid.append(proposal)
    return valid


def _select_dynamic_llm_by_utility(context: dict, proposals: list):
    if not proposals:
        return None
    scenario = context["scenario"]
    ranked = [
        (_horizon_utility(scenario, proposal.agent_id), proposal)
        for proposal in proposals
    ]
    utility, best = max(ranked, key=lambda item: item[0])
    return best, utility


def _compute_metrics(
    scenario: DynamicEcgScenario,
    selected_host: str | None,
    confidence: float,
    negotiation_rounds: int,
) -> DynamicEcgMetrics:
    if selected_host is None:
        return DynamicEcgMetrics(
            None, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0,
            _oracle_utility(scenario), -2.0, negotiation_rounds,
            _collaboration_cost(negotiation_rounds), _collaboration_time_ms(negotiation_rounds),
        )

    margins = _margins_over_horizon(scenario, selected_host)
    feasible = [1.0 if min(point) >= 0 else 0.0 for point in margins]
    latency_ok = [1.0 if point[3] >= 0 else 0.0 for point in margins]
    horizon_feasibility = sum(feasible) / len(feasible)
    latency_violation = 1.0 - (sum(latency_ok) / len(latency_ok))
    stability = sum(sum(point) / len(point) for point in margins) / len(margins)
    min_margin = min(min(point) for point in margins)
    utility = _horizon_utility(scenario, selected_host)
    regret = _oracle_utility(scenario) - utility

    return DynamicEcgMetrics(
        selected_host,
        confidence,
        feasible[0],
        horizon_feasibility,
        1.0 - horizon_feasibility,
        latency_violation,
        min_margin,
        stability,
        regret,
        utility,
        negotiation_rounds,
        _collaboration_cost(negotiation_rounds),
        _collaboration_time_ms(negotiation_rounds),
    )


def _margins_over_horizon(scenario: DynamicEcgScenario, agent_id: str) -> list[tuple[float, float, float, float]]:
    agent = next(agent for agent in scenario.agents if agent.agent_id == agent_id)
    task = scenario.task
    trace = scenario.horizon[agent_id]
    state = agent.state
    return [
        (
            (state.cpu_capacity - point.cpu_used - task.cpu_demand) / state.cpu_capacity,
            (state.memory_capacity - point.memory_used - task.memory_demand) / state.memory_capacity,
            (state.bandwidth_capacity - point.bandwidth_used - task.bandwidth_demand) / state.bandwidth_capacity,
            (task.latency_budget_ms - point.latency_ms) / task.latency_budget_ms,
        )
        for point in trace
    ]


def _horizon_feasibility_rate(scenario: DynamicEcgScenario, agent_id: str) -> float:
    margins = _margins_over_horizon(scenario, agent_id)
    return sum(1.0 for point in margins if min(point) >= 0) / len(margins)


def _horizon_utility(scenario: DynamicEcgScenario, agent_id: str) -> float:
    margins = _margins_over_horizon(scenario, agent_id)
    feasibility = _horizon_feasibility_rate(scenario, agent_id)
    latency_violations = sum(1.0 for point in margins if point[3] < 0) / len(margins)
    stability = sum(sum(point) / len(point) for point in margins) / len(margins)
    return (
        CRITICALITY_WEIGHT[scenario.task.criticality] * stability
        - 3.0 * (1.0 - feasibility)
        - 2.0 * latency_violations
    )


def _oracle_utility(scenario: DynamicEcgScenario) -> float:
    candidate_ids = [agent.agent_id for agent in scenario.agents if agent.agent_id != scenario.initiator_id]
    return max(_horizon_utility(scenario, agent_id) for agent_id in candidate_ids)


def _trace(start: tuple[float, float, float, float], end: tuple[float, float, float, float], size: int) -> tuple[WorkloadPoint, ...]:
    points: list[WorkloadPoint] = []
    for index in range(size):
        ratio = index / max(size - 1, 1)
        values = [start[i] + (end[i] - start[i]) * ratio for i in range(4)]
        points.append(WorkloadPoint(*values))
    return tuple(points)


def _state_from_trace(
    cluster_id: str,
    cpu_capacity: float,
    memory_capacity: float,
    bandwidth_capacity: float,
    trace: tuple[WorkloadPoint, ...],
    stability_score: float,
    energy_pressure: float,
) -> ClusterState:
    first = trace[0]
    last = trace[-1]
    return ClusterState(
        cluster_id,
        cpu_capacity,
        first.cpu_used,
        memory_capacity,
        first.memory_used,
        bandwidth_capacity,
        first.bandwidth_used,
        first.latency_ms,
        max((last.cpu_used - first.cpu_used) / cpu_capacity, 0.0),
        max((last.memory_used - first.memory_used) / memory_capacity, 0.0),
        stability_score,
        energy_pressure,
    )


def _parse_selected_host(transcript_text: str) -> str | None:
    match = re.search(r"Final decision: migrate ECG task ECG-DYN to (A\d)", transcript_text)
    return match.group(1) if match else None


def _parse_confidence(transcript_text: str) -> float:
    match = re.search(r"confidence ([0-9.]+)", transcript_text)
    return float(match.group(1).rstrip(".")) if match else 0.0


def _collaboration_cost(negotiation_rounds: int) -> float:
    return float(4 * negotiation_rounds)


def _collaboration_time_ms(negotiation_rounds: int) -> float:
    return 100.0 * negotiation_rounds + 5.0 * _collaboration_cost(negotiation_rounds)
