# LangSmith Trace Capture Guide

## 1. Environment Configuration

Add the following variables to `.env` (never commit `.env` or expose API keys in logs):

```env
GEMINI_API_KEY=your_gemini_api_key_here
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=repairflow-ai
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

## 2. Reproducing the Two Required Traces

### Trace A: Successful Execution

Customer confirms tomorrow's visit, provides complete repair details, and receives a valid technician assignment:

```bash
python -m app.orchestration.cli_demo --scenario success --mode live-llm
```

*(Use `--mode deterministic` to run offline without calling Gemini. Note: `--mode live-llm` uses in-memory checkpointing and does not persist to PostgreSQL or MongoDB; use `--mode integrated` for full DB persistence.)*

### Trace B: Failed / Escalated Execution

Customer reports a burning smell (or asks an unsupported question), causing the graph to route to `human_escalation_node` and pause via `interrupt(...)`:

```bash
python -m app.orchestration.cli_demo --scenario escalate --live-llm --human-action needs_follow_up
```

## 3. Inspecting & Saving Real Trace Links

1. Open [LangSmith](https://smith.langchain.com) and navigate to project **`repairflow-ai`**.
2. Locate the latest **`LangGraph`** root runs matching your execution timestamps.
3. Expand each run to inspect:
   - Executed graph nodes (`calling_node`, `detail_node`, `knowledge_node`, `decision_node`, `human_escalation_node`).
   - Underlying `ChatGoogleGenerativeAI` LLM calls, prompts, structured outputs, and latency.
   - Any exceptions or escalation payloads.
4. Click **Share** (or copy the browser URL) on each real run and paste the authentic URLs below before submission:

## 4. Captured Trace URLs

- **Successful Execution Trace URL (`WF-SUCCESS`, `completed`):** https://smith.langchain.com/o/5fe89409-4fe3-45e1-9626-a3a1264dd951/projects/p/aea3a749-8884-49a9-86e4-912c096e48aa/r/01a2c7b7-490a-7352-853a-8609f105e05c?poll=true
- **FIFO Backfill Execution Trace URL (`WF-BACKFILL`, `completed`):** https://smith.langchain.com/o/5fe89409-4fe3-45e1-9626-a3a1264dd951/projects/p/aea3a749-8884-49a9-86e4-912c096e48aa/r/01a2c7c4-adac-7cf0-bff9-049a387a6d7f?poll=true
- **Failed / Escalated Execution Trace URL (`WF-ESCALATE`, `needs_follow_up`):** https://smith.langchain.com/o/5fe89409-4fe3-45e1-9626-a3a1264dd951/projects/p/aea3a749-8884-49a9-86e4-912c096e48aa/r/01a2c7b7-8707-7ad2-b512-fff21b80c29b?poll=true
