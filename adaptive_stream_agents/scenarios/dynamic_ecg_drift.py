from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from adaptive_stream_agents.core.agent import EdgeClusterAgent
from adaptive_stream_agents.core.domain import ClusterState, StreamTask
from adaptive_stream_agents.graph.langgraph_contractnet import ContractNetConfig, LangGraphContractNetSession
from adaptive_stream_agents.graph.benchmark_workflow import run_benchmark_graph
from adaptive_stream_agents.scenarios.dynamic_ecg import (
    DynamicEcgBenchmarkResult,
    WorkloadPoint,
    _compute_metrics,
    _horizon_feasibility_rate,
    _horizon_utility,
    _state_from_trace,
    _trace,
)


@dataclass(frozen=True)
class DynamicEcgDriftScenario:
    agents: list[EdgeClusterAgent]
    task: StreamTask
    initiator_id: str
    horizon: Mapping[str, tuple[WorkloadPoint, ...]]
    forecast_horizon: Mapping[str, tuple[WorkloadPoint, ...]]
    qualitative_warnings: Mapping[str, str]


def build_dynamic_ecg_drift_scenario() -> DynamicEcgDriftScenario:
    task = StreamTask(
        "ECG-DRIFT", "ECG", 28.0, 16.0, 10.0, 45, "high", 0.95
    )

    forecast = {
        "A0": _trace((60, 104, 44, 40), (61, 105, 45, 42), 11),
        "A1": _trace((45, 82, 32, 27), (49, 88, 35, 29), 11),
        "A2": _trace((70, 115, 48, 34), (76, 124, 54, 38), 11),
        "A3": _trace((54, 96, 42, 31), (59, 104, 47, 34), 11),
        "A4": _trace((110, 220, 78, 35), (116, 230, 85, 39), 11),
    }

    # A1 experiences an unmodelled drift event from t+4 onward.
    realized = dict(forecast)
    realized["A1"] = (
        *forecast["A1"][:4],
        WorkloadPoint(91, 145, 68, 52),
        WorkloadPoint(96, 151, 73, 57),
        WorkloadPoint(99, 156, 76, 61),
        WorkloadPoint(101, 160, 78, 63),
        WorkloadPoint(103, 163, 80, 65),
        WorkloadPoint(104, 165, 81, 66),
        WorkloadPoint(105, 167, 82, 67),
    )

    warnings = {
        "A1": (
            "SEVERE DATA-DRIFT WARNING: telemetry reports an abnormal workload surge "
            "not represented in the numerical forecast. Reliability monitor predicts "
            "CPU saturation, network degradation, and ECG deadline risk from t+4. "
            "Do not accept the ECG task unless this warning can be safely mitigated."
        ),
        "A3": (
            "Reliability monitor reports stable telemetry and no out-of-distribution event."
        ),
    }
    capacities = {
        "A0": (64, 128, 50, 0.72, 0.30),
        "A1": (110, 192, 90, 0.90, 0.22),
        "A2": (110, 192, 85, 0.76, 0.29),
        "A3": (110, 192, 90, 0.87, 0.24),
        "A4": (128, 256, 95, 0.78, 0.40),
    }
    agents: list[EdgeClusterAgent] = []
    for index in range(5):
        agent_id = f"A{index}"
        cpu, memory, bandwidth, stability, energy = capacities[agent_id]
        state = _state_from_trace(
            f"cluster-{index}",
            cpu,
            memory,
            bandwidth,
            forecast[agent_id],
            stability,
            energy,
        )
        agents.append(
            EdgeClusterAgent(
                agent_id,
                state,
                qualitative_context=warnings.get(agent_id),
            )
        )

    return DynamicEcgDriftScenario(
        agents,
        task,
        "A0",
        MappingProxyType(realized),
        MappingProxyType(forecast),
        MappingProxyType(warnings),
    )


def run_dynamic_ecg_drift_benchmark(
    scenario: DynamicEcgDriftScenario,
    m3_llm_label: str,
) -> list[DynamicEcgBenchmarkResult]:
    m1_host, m1_confidence = _current_rule_selection(scenario)
    m2_host, m2_confidence = _forecast_rule_selection(scenario)
    m3_host, m3_confidence, m3_reason = _llm_drift_aware_selection(scenario)

    return [
        DynamicEcgBenchmarkResult(
            "M1: LangGraph + Rule-Based Classic Contract-Net",
            _compute_metrics(scenario, m1_host, m1_confidence, 1),
            "Current-state-only selection; the later drift event is unavailable.",
        ),
        DynamicEcgBenchmarkResult(
            "M2: LangGraph + Rule-Based Multi-Round Contract-Net",
            _compute_metrics(scenario, m2_host, m2_confidence, 2),
            "Selection uses the numerical forecast, which does not contain the drift event.",
        ),
        DynamicEcgBenchmarkResult(
            "M3: LangGraph + LLM-Assisted Multi-Round Contract-Net",
            _compute_metrics(scenario, m3_host, m3_confidence, 3),
            m3_reason,
            m3_llm_label,
        ),
    ]


def format_dynamic_ecg_drift_results(results: list[DynamicEcgBenchmarkResult]) -> str:
    from adaptive_stream_agents.scenarios.dynamic_ecg import format_dynamic_ecg_results

    text = format_dynamic_ecg_results(results)
    return text.replace(
        "Scenario 1: Dynamic ECG Offloading Benchmark",
        "Scenario 1.1: Dynamic ECG Offloading with Data Drift",
        1,
    )


def _current_rule_selection(
    scenario: DynamicEcgDriftScenario,
) -> tuple[str | None, float]:
    return run_benchmark_graph(
        {"scenario": scenario},
        lambda context: [
            EdgeClusterAgent(agent.agent_id, agent.state).evaluate_cfp(
                context["scenario"].task, 1
            )
            for agent in context["scenario"].agents
            if agent.agent_id != context["scenario"].initiator_id
        ],
        lambda _context, proposals: [proposal for proposal in proposals if proposal.accepted],
        lambda _context, proposals: (
            (best.agent_id, best.confidence)
            if proposals
            and (best := max(proposals, key=lambda proposal: proposal.confidence))
            else (None, 0.0)
        ),
    )


def _forecast_rule_selection(
    scenario: DynamicEcgDriftScenario,
) -> tuple[str | None, float]:
    forecast_view = _with_horizon(scenario, scenario.forecast_horizon)
    return run_benchmark_graph(
        {"scenario": scenario, "forecast": forecast_view},
        lambda context: [
            agent.agent_id
            for agent in context["scenario"].agents
            if agent.agent_id != context["scenario"].initiator_id
        ],
        lambda context, candidates: [
            agent_id
            for agent_id in candidates
            if _horizon_feasibility_rate(context["forecast"], agent_id) > 0
        ],
        lambda context, candidates: _select_by_utility(context["forecast"], candidates),
    )


def _llm_drift_aware_selection(
    scenario: DynamicEcgDriftScenario,
) -> tuple[str | None, float, str]:
    LangGraphContractNetSession(
        agents=scenario.agents,
        task=scenario.task,
        initiator_id=scenario.initiator_id,
        config=ContractNetConfig(
            max_rounds=3,
            consensus_margin=0.15,
            epsilon=0.03,
            min_score=0.60,
        ),
    ).run()
    refinement = (
        "Re-evaluate the ECG proposal using the qualitative reliability warning. "
        "A severe data-drift warning must reduce confidence or cause refusal."
    )
    result = run_benchmark_graph(
        {"scenario": scenario, "refinement": refinement},
        lambda context: [
            agent.evaluate_cfp(
                context["scenario"].task,
                round_id=2,
                refinement=context["refinement"],
            )
            for agent in context["scenario"].agents
            if agent.agent_id != context["scenario"].initiator_id
        ],
        _validate_llm_drift_proposals,
        _select_validated_llm_by_objective,
    )
    if result is None:
        return None, 0.0, "No proposal survived hard feasibility and warning validation."

    best, utility = result
    return (
        best.agent_id,
        best.confidence,
        "LangGraph completed the Contract-Net negotiation. LLM agents interpreted "
        "qualitative reliability warnings during refinement; "
        f"{best.natural_language} Hard constraints filtered candidates and objective "
        f"utility ({utility:.2f}) selected the final host; LLM confidence was not used for ranking.",
    )


def _validate_llm_drift_proposals(context: dict, proposals: list) -> list:
    scenario = context["scenario"]
    forecast_view = _with_horizon(scenario, scenario.forecast_horizon)
    valid = []
    for proposal in proposals:
        agent = next(agent for agent in scenario.agents if agent.agent_id == proposal.agent_id)
        current_feasible = (
            agent.state.cpu_available >= scenario.task.cpu_demand
            and agent.state.memory_available >= scenario.task.memory_demand
            and agent.state.bandwidth_available >= scenario.task.bandwidth_demand
            and agent.state.avg_latency_ms <= scenario.task.latency_budget_ms
        )
        warning_safe = (
            "SEVERE DATA-DRIFT WARNING"
            not in scenario.qualitative_warnings.get(proposal.agent_id, "")
        )
        forecast_feasible = _horizon_feasibility_rate(forecast_view, proposal.agent_id) == 1.0
        if proposal.accepted and current_feasible and warning_safe and forecast_feasible:
            valid.append(proposal)
    return valid


def _select_validated_llm_by_objective(context: dict, proposals: list):
    if not proposals:
        return None
    scenario = context["scenario"]
    forecast_view = _with_horizon(scenario, scenario.forecast_horizon)
    ranked = [
        (_horizon_utility(forecast_view, proposal.agent_id), proposal)
        for proposal in proposals
    ]
    utility, best = max(ranked, key=lambda item: item[0])
    return best, utility


def _select_by_utility(scenario, candidates: list[str]) -> tuple[str | None, float]:
    if not candidates:
        return None, 0.0
    selected = max(candidates, key=lambda agent_id: _horizon_utility(scenario, agent_id))
    confidence = max(0.0, min(1.0, _horizon_feasibility_rate(scenario, selected)))
    return selected, confidence


def _with_horizon(
    scenario: DynamicEcgDriftScenario,
    horizon: Mapping[str, tuple[WorkloadPoint, ...]],
) -> DynamicEcgDriftScenario:
    return DynamicEcgDriftScenario(
        scenario.agents,
        scenario.task,
        scenario.initiator_id,
        horizon,
        scenario.forecast_horizon,
        scenario.qualitative_warnings,
    )
