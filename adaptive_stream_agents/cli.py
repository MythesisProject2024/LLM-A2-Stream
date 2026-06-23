from __future__ import annotations

import argparse

from adaptive_stream_agents.core.protocol import ContractNetSession
from adaptive_stream_agents.graph.langgraph_contractnet import ContractNetConfig, LangGraphContractNetSession
from adaptive_stream_agents.llm.adapters import DeterministicJsonLLM, OllamaChatLLM, OpenAIChatLLM
from adaptive_stream_agents.scenarios.conflict_resolution import (
    build_conflict_resolution_scenario,
    format_conflict_results,
    run_conflict_benchmark,
)
from adaptive_stream_agents.scenarios.dynamic_ecg import (
    build_dynamic_ecg_scenario,
    format_dynamic_ecg_results,
    run_dynamic_ecg_benchmark,
)
from adaptive_stream_agents.scenarios.dynamic_ecg_drift import (
    build_dynamic_ecg_drift_scenario,
    format_dynamic_ecg_drift_results,
    run_dynamic_ecg_drift_benchmark,
)
from adaptive_stream_agents.scenarios.ecg_overload import build_ecg_overload_scenario
from adaptive_stream_agents.scenarios.unseen_tasks import (
    build_unseen_task_scenario,
    format_unseen_task_results,
    run_unseen_task_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a 5-agent contract-net negotiation for IoT-edge-cloud stream scheduling."
    )
    parser.add_argument(
        "--format",
        choices=("text", "latex"),
        default="text",
        help="Output format for the negotiation transcript.",
    )
    parser.add_argument(
        "--scenario",
        choices=("ecg", "conflict", "dynamic-ecg", "dynamic-ecg-drift", "unseen-tasks"),
        default="ecg",
        help="Benchmark scenario to run.",
    )
    parser.add_argument(
        "--engine",
        choices=("classic", "langgraph"),
        default="classic",
        help="Run the original Python protocol or the LangGraph agentic workflow.",
    )
    parser.add_argument(
        "--llm",
        choices=("none", "mock", "openai", "ollama"),
        default="mock",
        help="LLM adapter used by agents when running the LangGraph engine.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="Default model name for --llm openai or --llm ollama.",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Base URL for Ollama when using --llm ollama.",
    )
    parser.add_argument(
        "--agent-models",
        default="",
        help=(
            "Optional comma-separated model map, for example "
            "A0=llama3,A1=phi,A2=phi,A3=llama3,A4=ollama/gpt-oss:20b-cloud."
        ),
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=3,
        help="Maximum number of CFP/refinement rounds before consensus is forced.",
    )
    parser.add_argument(
        "--consensus-margin",
        type=float,
        default=0.15,
        help="Stop when the best proposal exceeds the second-best by this confidence margin.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.03,
        help="Stop when the best proposal score changes less than this value between rounds.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.60,
        help="Minimum confidence score required for a proposal to be feasible.",
    )
    args = parser.parse_args()

    if args.scenario == "conflict":
        scenario = build_conflict_resolution_scenario()
        llm_label = _configure_agent_llms(args, scenario.agents)
        print(format_conflict_results(run_conflict_benchmark(scenario, m3_llm_label=llm_label)))
        return

    if args.scenario == "dynamic-ecg":
        scenario = build_dynamic_ecg_scenario()
        llm_label = _configure_agent_llms(args, scenario.agents)
        print(
            format_dynamic_ecg_results(
                run_dynamic_ecg_benchmark(
                    scenario,
                    m3_llm_label=llm_label,
                    max_rounds=args.max_rounds,
                    consensus_margin=args.consensus_margin,
                    epsilon=args.epsilon,
                    min_score=args.min_score,
                )
            )
        )
        return

    if args.scenario == "dynamic-ecg-drift":
        scenario = build_dynamic_ecg_drift_scenario()
        llm_label = _configure_agent_llms(args, scenario.agents)
        print(
            format_dynamic_ecg_drift_results(
                run_dynamic_ecg_drift_benchmark(
                    scenario,
                    m3_llm_label=llm_label,
                )
            )
        )
        return

    if args.scenario == "unseen-tasks":
        scenario = build_unseen_task_scenario()
        llm_label = _configure_agent_llms(args, scenario.agents)
        print(
            format_unseen_task_results(
                run_unseen_task_benchmark(scenario, m3_llm_label=llm_label)
            )
        )
        return

    scenario = build_ecg_overload_scenario()
    if args.engine == "langgraph":
        _configure_agent_llms(args, scenario.agents)

        session = LangGraphContractNetSession(
            agents=scenario.agents,
            task=scenario.task,
            initiator_id=scenario.initiator_id,
            config=ContractNetConfig(
                max_rounds=args.max_rounds,
                consensus_margin=args.consensus_margin,
                epsilon=args.epsilon,
                min_score=args.min_score,
            ),
        )
    else:
        session = ContractNetSession(
            agents=scenario.agents,
            task=scenario.task,
            initiator_id=scenario.initiator_id,
            max_rounds=args.max_rounds,
            consensus_margin=args.consensus_margin,
            epsilon=args.epsilon,
            min_score=args.min_score,
        )
    transcript = session.run()

    if args.format == "latex":
        print(transcript.to_latex())
    else:
        print(transcript.to_text())


def _parse_agent_models(raw_value: str) -> dict[str, str]:
    if not raw_value.strip():
        return {}

    result: dict[str, str] = {}
    for item in raw_value.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --agent-models item: {item!r}. Use A1=model_name.")
        agent_id, model = item.split("=", 1)
        result[agent_id.strip()] = model.strip()
    return result


def _configure_agent_llms(args: argparse.Namespace, agents) -> str:
    agent_models = _parse_agent_models(args.agent_models)
    if args.llm in {"none", "mock"}:
        for agent in agents:
            agent.llm = DeterministicJsonLLM()
        return "mock"

    if args.llm == "openai":
        labels: list[str] = []
        for agent in agents:
            model = agent_models.get(agent.agent_id, args.model)
            agent.llm = OpenAIChatLLM(model=model)
            labels.append(f"{agent.agent_id}={model}")
        return "openai(" + ",".join(labels) + ")"

    if args.llm == "ollama":
        labels = []
        for agent in agents:
            model = agent_models.get(agent.agent_id, args.model)
            agent.llm = OllamaChatLLM(model=model, base_url=args.ollama_url)
            labels.append(f"{agent.agent_id}={model}")
        return "ollama(" + ",".join(labels) + ")"

    raise ValueError(f"Unsupported LLM adapter: {args.llm}")
