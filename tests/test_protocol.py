from adaptive_stream_agents.core.protocol import ContractNetSession
from adaptive_stream_agents.scenarios.ecg_overload import build_ecg_overload_scenario


def test_ecg_scenario_reaches_consensus_on_a1() -> None:
    scenario = build_ecg_overload_scenario()
    transcript = ContractNetSession(
        agents=scenario.agents,
        task=scenario.task,
        initiator_id=scenario.initiator_id,
    ).run()

    text = transcript.to_text()

    assert "Final decision: migrate ECG task ECG-42 to A1" in text
    assert "Prediction-Aware Refinement" in text
    assert "Task migration accepted" in text

