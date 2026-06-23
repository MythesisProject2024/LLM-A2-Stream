# Adaptive Stream Application Scheduling in Distributed IoT-Edge-Cloud

This project is a small, runnable prototype of an agentic-AI scheduling solution for adaptive stream applications in a heterogeneous and fluctuating IoT-edge-cloud environment.

The system models five representative edge-cluster nodes, `A0` to `A4`. Each agent sees only its local cluster state and exchanges natural-language intents with other representative agents. The project now contains two execution engines:

- `classic`: a custom Python implementation of the protocol.
- `langgraph`: a LangGraph state graph where each protocol stage is represented as a graph node.

The negotiation follows a Contract-Net Protocol variant:

1. `A0` detects that an ECG stream exceeds local capacity and sends a call for proposals.
2. Candidate agents respond with natural-language proposals or refusals.
3. If several candidates are feasible and no stopping condition is satisfied, the initiator asks for prediction-aware refinements.
4. The initiator stops refinement and broadcasts the consensus decision.

## Run

```powershell
python -m adaptive_stream_agents
```

Run the LangGraph agentic workflow with offline mock LLM responses:

```powershell
python -m adaptive_stream_agents --engine langgraph --llm mock
```

Install optional dependencies before using LangGraph or OpenAI:

```powershell
pip install -r requirements.txt
```

Run LangGraph with one OpenAI-backed LLM adapter per agent:

```powershell
set OPENAI_API_KEY=your_api_key_here
python -m adaptive_stream_agents --engine langgraph --llm openai --model gpt-4o-mini
```

Run LangGraph with Ollama. This can use local models such as `llama3` or `phi`, or any model name your Ollama environment supports:

```powershell
python -m adaptive_stream_agents --engine langgraph --llm ollama --model llama3
```

Run the conflict-resolution benchmark. In this benchmark, `M1` and `M2` remain rule-based, while `M3` always uses the selected LLM adapter for proposal reasoning:

```powershell
python -m adaptive_stream_agents --scenario conflict --llm mock
python -m adaptive_stream_agents --scenario conflict --llm ollama --model llama3
python -m adaptive_stream_agents --scenario conflict --llm ollama --agent-models A0=llama3,A1=phi,A2=phi,A3=llama3,A4=ollama/gpt-oss:20b-cloud
```

Run the dynamic ECG workload-fluctuation benchmark. In this benchmark, `M1` uses the current state only, `M2` uses prediction-aware rule-based refinement, and `M3` uses LangGraph with the selected LLM adapter:

```powershell
python -m adaptive_stream_agents --scenario dynamic-ecg --llm mock
python -m adaptive_stream_agents --scenario dynamic-ecg --llm ollama --model llama3
```

Run Scenario 1.1 with an unmodelled data-drift event and a qualitative reliability warning:

```powershell
python -m adaptive_stream_agents --scenario dynamic-ecg-drift --llm mock
python -m adaptive_stream_agents --scenario dynamic-ecg-drift --llm ollama --model llama3
```

Run Scenario 2 with unseen task descriptions and qualitative requirements:

```powershell
python -m adaptive_stream_agents --scenario unseen-tasks --llm mock
python -m adaptive_stream_agents --scenario unseen-tasks --llm ollama --model llama3
```

All benchmark methods use LangGraph orchestration:

- `M1`: LangGraph + rule-based classic Contract-Net.
- `M2`: LangGraph + rule-based multi-round Contract-Net.
- `M3`: LangGraph + LLM-assisted multi-round Contract-Net.

For `M3`, LLM confidence never selects the final host directly. Hard resource and
latency constraints filter proposals first, qualitative warnings are validated, and
the objective utility ranks the remaining candidates.

Use different models for different agents:

```powershell
python -m adaptive_stream_agents --engine langgraph --llm ollama --agent-models A0=llama3,A1=phi,A2=phi,A3=llama3,A4=ollama/gpt-oss:20b-cloud
```

Generate a LaTeX-style transcript:

```powershell
python -m adaptive_stream_agents --format latex
```

Tune the consensus stopping conditions:

```powershell
python -m adaptive_stream_agents --max-rounds 5 --consensus-margin 0.15 --epsilon 0.03 --min-score 0.60
```

## Project Structure

- `adaptive_stream_agents/core/domain.py`: stream task, cluster state, proposal, and message models.
- `adaptive_stream_agents/core/agent.py`: local reasoning performed by one representative edge node.
- `adaptive_stream_agents/core/protocol.py`: multi-round Contract-Net negotiation and consensus selection.
- `adaptive_stream_agents/graph/langgraph_contractnet.py`: LangGraph state graph for CFP, refinement, stop checking, and consensus.
- `adaptive_stream_agents/scenarios/ecg_overload.py`: the five-agent ECG overload scenario.
- `adaptive_stream_agents/llm/adapters.py`: extension point for replacing deterministic local reasoning with an LLM.
- `requirements.txt`: optional dependencies for LangGraph and OpenAI-backed LLM calls.
- `tests/test_protocol.py`: regression test for the ECG consensus scenario.

## Why This Design

Each representative node keeps a local vision of its homogeneous edge cluster:

- available CPU, memory, and bandwidth;
- latency level;
- predicted workload growth;
- stability score;
- energy pressure.

The current default reasoning engine is deterministic so the project runs without external services. In the LangGraph engine, each `EdgeClusterAgent` can receive its own LLM adapter. The adapter interprets the local state and returns a structured proposal plus a natural-language rationale.

Available LLM adapters:

- `DeterministicJsonLLM`: offline JSON-producing mock LLM for tests and demos.
- `OpenAIChatLLM`: real OpenAI chat model adapter using `OPENAI_API_KEY`.
- `OllamaChatLLM`: Ollama adapter for local lightweight edge models or Ollama-supported cloud-routed models.

## Refinement Stopping Conditions

Refinement stops when one of these conditions is true:

1. `max_rounds` is reached.
2. The best feasible proposal exceeds the second-best proposal by `consensus_margin`.
3. The best feasible proposal score changes less than `epsilon` between two consecutive rounds and remains above `min_score`.
4. No feasible candidate exists, meaning no proposal is accepted with confidence greater than or equal to `min_score`.

If no feasible candidate exists, the protocol broadcasts that no edge-cluster migration is approved. A later version could then trigger cloud offloading, stream degradation, or task splitting.

## Example Outcome

In the included scenario, `A1` and `A2` initially accept the ECG migration. After the prediction-aware refinement, `A1` remains stable while `A2` reduces confidence because of expected workload increase. The final consensus migrates the ECG task to `A1`.
