import unittest
from importlib.util import find_spec

from adaptive_stream_agents.core.agent import EdgeClusterAgent
from adaptive_stream_agents.core.domain import ClusterState, StreamTask
from adaptive_stream_agents.core.protocol import ContractNetSession
from adaptive_stream_agents.cli import _parse_agent_models
from adaptive_stream_agents.graph.langgraph_contractnet import ContractNetConfig, LangGraphContractNetSession
from adaptive_stream_agents.llm.adapters import DeterministicJsonLLM
from adaptive_stream_agents.scenarios.conflict_resolution import (
    build_conflict_resolution_scenario,
    run_conflict_benchmark,
)
from adaptive_stream_agents.scenarios.dynamic_ecg import (
    build_dynamic_ecg_scenario,
    run_dynamic_ecg_benchmark,
)
from adaptive_stream_agents.scenarios.dynamic_ecg_drift import (
    build_dynamic_ecg_drift_scenario,
    run_dynamic_ecg_drift_benchmark,
)
from adaptive_stream_agents.scenarios.ecg_overload import build_ecg_overload_scenario
from adaptive_stream_agents.scenarios.unseen_tasks import (
    build_unseen_task_scenario,
    run_unseen_task_benchmark,
)


class ContractNetScenarioTest(unittest.TestCase):
    def test_ecg_scenario_reaches_consensus_on_a1(self) -> None:
        scenario = build_ecg_overload_scenario()
        transcript = ContractNetSession(
            agents=scenario.agents,
            task=scenario.task,
            initiator_id=scenario.initiator_id,
        ).run()

        text = transcript.to_text()

        self.assertIn("Final decision: migrate ECG task ECG-42 to A1", text)
        self.assertIn("Prediction-Aware Refinement", text)
        self.assertIn("Task migration accepted", text)
        self.assertIn("A3 -> A0: The task is risky", text)
        self.assertIn("Consensus margin reached", text)

    def test_no_feasible_candidate_stops_without_migration(self) -> None:
        task = StreamTask(
            task_id="ECG-99",
            stream_type="ECG",
            cpu_demand=80.0,
            memory_demand=80.0,
            bandwidth_demand=60.0,
            latency_budget_ms=30,
            criticality="high",
            dynamicity=0.90,
        )
        agents = [
            EdgeClusterAgent(
                f"A{index}",
                ClusterState(
                    cluster_id=f"cluster-{index}",
                    cpu_capacity=64,
                    cpu_used=55,
                    memory_capacity=128,
                    memory_used=100,
                    bandwidth_capacity=50,
                    bandwidth_used=35,
                    avg_latency_ms=40,
                    predicted_cpu_growth=0.30,
                    predicted_memory_growth=0.20,
                    stability_score=0.60,
                    energy_pressure=0.40,
                ),
            )
            for index in range(5)
        ]

        transcript = ContractNetSession(
            agents=agents,
            task=task,
            initiator_id="A0",
            min_score=0.60,
        ).run()

        text = transcript.to_text()

        self.assertIn("No feasible candidate satisfies the minimum score", text)
        self.assertIn("No edge-cluster migration is approved", text)

    def test_agent_can_use_llm_adapter_for_proposal_language(self) -> None:
        scenario = build_ecg_overload_scenario()
        agent = scenario.agents[1]
        agent.llm = DeterministicJsonLLM()

        proposal = agent.evaluate_cfp(scenario.task, round_id=1)

        self.assertTrue(proposal.accepted)
        self.assertGreaterEqual(proposal.confidence, 0.60)
        self.assertIn("Reasoning:", proposal.natural_language)

    @unittest.skipIf(find_spec("langgraph") is None, "LangGraph is not installed")
    def test_langgraph_engine_reaches_consensus_on_a1(self) -> None:
        scenario = build_ecg_overload_scenario()
        for agent in scenario.agents:
            agent.llm = DeterministicJsonLLM()

        transcript = LangGraphContractNetSession(
            agents=scenario.agents,
            task=scenario.task,
            initiator_id=scenario.initiator_id,
            config=ContractNetConfig(max_rounds=3, consensus_margin=0.15, epsilon=0.03, min_score=0.60),
        ).run()

        text = transcript.to_text()

        self.assertIn("Final decision: migrate ECG task ECG-42 to A1", text)
        self.assertIn("Reasoning:", text)

    def test_parse_agent_models_supports_mixed_llms(self) -> None:
        models = _parse_agent_models("A0=llama3,A1=phi,A4=ollama/gpt-oss:20b-cloud")

        self.assertEqual(models["A0"], "llama3")
        self.assertEqual(models["A1"], "phi")
        self.assertEqual(models["A4"], "ollama/gpt-oss:20b-cloud")

    def test_conflict_scenario_shows_overcommitment_then_resolution(self) -> None:
        results = run_conflict_benchmark(build_conflict_resolution_scenario())

        classic = results[0]
        multi_round = results[1]
        llm_assisted = results[2]

        self.assertEqual(classic.metrics.conflict_resolution_rate, 0.0)
        self.assertGreater(classic.metrics.resource_overcommitment_rate, 0.0)
        self.assertEqual(multi_round.metrics.conflict_resolution_rate, 1.0)
        self.assertEqual(multi_round.metrics.critical_task_acceptance_rate, 1.0)
        self.assertGreater(multi_round.metrics.load_balance_index, 0.0)
        self.assertGreater(multi_round.metrics.collaboration_cost, 0.0)
        self.assertGreater(multi_round.metrics.collaboration_time_ms, 0.0)
        self.assertEqual(llm_assisted.llm_label, "mock")
        self.assertIn("LLM proposal reasoning", llm_assisted.allocations[0].reason)

    def test_dynamic_ecg_scenario_penalizes_future_workload_risk(self) -> None:
        scenario = build_dynamic_ecg_scenario()
        for agent in scenario.agents:
            agent.llm = DeterministicJsonLLM()

        results = run_dynamic_ecg_benchmark(scenario, m3_llm_label="mock")
        classic = results[0]
        multi_round = results[1]
        llm_assisted = results[2]

        self.assertEqual(classic.metrics.selected_host, "A2")
        self.assertGreater(classic.metrics.qos_violation_rate, 0.0)
        self.assertEqual(multi_round.metrics.selected_host, "A1")
        self.assertEqual(multi_round.metrics.qos_violation_rate, 0.0)
        self.assertEqual(llm_assisted.llm_label, "mock")

    def test_dynamic_ecg_drift_scenario_uses_qualitative_warning(self) -> None:
        scenario = build_dynamic_ecg_drift_scenario()
        for agent in scenario.agents:
            agent.llm = DeterministicJsonLLM()

        results = run_dynamic_ecg_drift_benchmark(scenario, m3_llm_label="mock")
        rule_multi_round = results[1]
        llm_assisted = results[2]

        self.assertEqual(rule_multi_round.metrics.selected_host, "A1")
        self.assertGreater(rule_multi_round.metrics.latency_deadline_violation_rate, 0.0)
        self.assertNotEqual(llm_assisted.metrics.selected_host, "A1")
        self.assertNotEqual(llm_assisted.metrics.selected_host, "A4")
        self.assertEqual(llm_assisted.metrics.selected_host, "A3")
        self.assertEqual(llm_assisted.metrics.latency_deadline_violation_rate, 0.0)

    def test_unseen_task_scenario_uses_semantic_constraints(self) -> None:
        scenario = build_unseen_task_scenario()
        for agent in scenario.agents:
            agent.llm = DeterministicJsonLLM()

        results = run_unseen_task_benchmark(scenario, m3_llm_label="mock")
        classic, multi_round, llm_assisted = results

        self.assertLess(classic.metrics.task_adaptation_success_rate, 1.0)
        self.assertLess(multi_round.metrics.task_adaptation_success_rate, 1.0)
        self.assertEqual(llm_assisted.metrics.task_adaptation_success_rate, 1.0)
        self.assertEqual(
            llm_assisted.metrics.semantic_constraint_satisfaction_rate, 1.0
        )


if __name__ == "__main__":
    unittest.main()
