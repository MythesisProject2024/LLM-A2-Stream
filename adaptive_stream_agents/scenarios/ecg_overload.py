from __future__ import annotations

from dataclasses import dataclass

from adaptive_stream_agents.core.agent import EdgeClusterAgent
from adaptive_stream_agents.core.domain import ClusterState, StreamTask


@dataclass(frozen=True)
class Scenario:
    agents: list[EdgeClusterAgent]
    task: StreamTask
    initiator_id: str


def build_ecg_overload_scenario() -> Scenario:
    task = StreamTask(
        task_id="ECG-42",
        stream_type="ECG",
        cpu_demand=22.0,
        memory_demand=12.0,
        bandwidth_demand=8.0,
        latency_budget_ms=45,
        criticality="high",
        dynamicity=0.85,
    )

    states = [
        ClusterState("cluster-0", 64, 60, 128, 100, 50, 45, 38, 0.28, 0.12, 0.72, 0.30),
        ClusterState("cluster-1", 96, 42, 192, 92, 80, 39, 27, 0.10, 0.08, 0.91, 0.22),
        ClusterState("cluster-2", 96, 48, 160, 83, 75, 40, 33, 0.42, 0.22, 0.70, 0.31),
        ClusterState("cluster-3", 64, 50, 128, 90, 45, 32, 49, 0.18, 0.10, 0.62, 0.36),
        ClusterState("cluster-4", 128, 110, 256, 220, 95, 78, 31, 0.08, 0.08, 0.88, 0.48),
    ]

    agents = [EdgeClusterAgent(f"A{index}", state) for index, state in enumerate(states)]
    return Scenario(agents=agents, task=task, initiator_id="A0")

