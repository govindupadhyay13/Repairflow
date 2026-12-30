# RepairFlow AI

RepairFlow AI is a multi-agent appliance repair coordination system built with Python, Pydantic v2, LangChain, LangGraph, PostgreSQL, MongoDB, and ChromaDB.

## Problem Statement

An appliance repair service manages daily appointments (10 booked visits, 3 technicians with distinct skills and base locations in Bengaluru, and 4 FIFO waiting-list customers). RepairFlow AI automates:
1. Outbound confirmation calls with bilingual (Hindi/English) IVR and opt-out enforcement.
2. Free-text repair detail collection in Hindi, English, and Hinglish.
3. Grounded FAQ and pricing Q&A with strict anti-hallucination escalation.
4. Automated FIFO waiting-list backfill when an existing customer declines or does not answer.
5. Deterministic technician scheduling with skill matching, working hours, Haversine distance ranking, travel buffers, and double-booking prevention.
6. Human-in-the-loop interruption and resumption for safety-critical or unresolved cases.

## Documentation & Deliverables

- **System Architecture Diagram:** [assets/architecture_diagram.png](assets/architecture_diagram.png)
- **Verified Test Results:** [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md)
- **LangSmith Trace Guide:** [docs/LANGSMITH_TRACE_GUIDE.md](docs/LANGSMITH_TRACE_GUIDE.md)
- **Training Examples (JSONL):** [data/training_examples.jsonl](data/training_examples.jsonl)

## System Architecture & Agent Responsibilities

The LangGraph workflow (`app/orchestration/workflow.py`) coordinates five specialized components over a shared `RepairGraphState`:

- **Calling Agent (`app/agents/calling_agent.py`):** Checks `voice_call_opt_out` and `preferred_call_window` (including overnight windows), runs the bilingual IVR (`1` Hindi / `2` English; `1` Confirm / `2` Cancel / `3` Reschedule), detects natural-language opt-out phrases deterministically, and logs chronological `CallLogEntry` events.
- **Detail Agent (`app/agents/detail_agent.py`):** Extracts structured `RepairDetails` (`appliance_problem`, `address_landmark`, `preferred_time_slot`, `appliance_type`) from Hindi, English, and Hinglish messages without inventing missing fields, handles ambiguity/corrections, and detects post-confirmation intent revisions.
- **RAG Knowledge Agent (`app/agents/knowledge_agent.py`):** Retrieves relevant chunks from `knowledge_base/faq.md` and `knowledge_base/price_list.md` via ChromaDB (`app/services/rag_service.py`). Questions lacking grounded evidence or exceeding the similarity distance threshold are escalated to human review (`requires_human=True`).
- **Waiting-List Backfill Coordinator (`app/orchestration/backfill.py`):** When an appointment is declined or eligible no-answer, acquires an exclusive vacancy lock (`pg_try_advisory_lock` on PostgreSQL), contacts waiting-list customers in FIFO `queue_position` order with bounded IVR retries (`invalid_input` on 3 invalid keys), collects repair details, schedules an eligible replacement via `DecisionAgent`, and persists a new visit linked via `replaces_visit_id`.
- **Decision Agent (`app/agents/decision_agent.py`):** Deterministically assigns confirmed/rescheduled visits across technicians using skill matching, working hours, travel buffers, and Haversine straight-line distance ranking (`app/services/distance.py`). Validates the complete schedule against overlaps and escalates safety-critical reports (e.g., burning smell, smoke, sparks) or unresolvable conflicts.
- **Human-in-the-Loop (`human_escalation_node`):** Pauses graph execution using LangGraph `interrupt()` and resumes via `Command(resume=...)` across five actions (`approve_schedule`, `reject_schedule`, `request_more_info`, `manual_reschedule`, `needs_follow_up`).

## Storage Responsibilities

- **PostgreSQL (`app/db/postgres_models.py`, `app/repositories/postgres_repos.py`):** Source of truth for structured business records across 7 tables (`customers`, `technicians`, `visits`, `waiting_list`, `waiting_list_outreach_attempts`, `call_responses`, `final_schedule`). Enforces technician non-overlap via a `btree_gist` exclusion constraint (`excl_no_tech_overlap`), duplicate-replacement prevention (`visits.replaces_visit_id` unique constraint + `SELECT ... FOR UPDATE`), and `pg_try_advisory_lock` concurrency control. Also hosts `PostgresSaver` LangGraph checkpoint tables separately from business tables.
- **MongoDB (`app/db/mongo.py`, `app/repositories/mongo_repos.py`):** Stores flexible interaction and audit records across 4 indexed collections (`call_transcripts`, `extracted_details`, `agent_decision_logs`, `human_escalations`).
- **ChromaDB (`app/services/rag_service.py`):** Local vector index built from `knowledge_base/faq.md` and `knowledge_base/price_list.md` using Gemini embeddings.

## Repository Structure

```text
repairflow-ai/
  .streamlit/
    config.toml
  alembic/
    env.py
    versions/
      0001_initial_schema.py
      0002_waiting_list_backfill.py
  app/
    __init__.py
    config.py
    main.py
    agents/
      __init__.py
      calling_agent.py
      decision_agent.py
      detail_agent.py
      knowledge_agent.py
    db/
      __init__.py
      mongo.py
      postgres.py
      postgres_models.py
      queries.py
      seed.py
      seed_demo_data.py
    frontend/
      __init__.py
      db_viewer.py
      simulator_service.py
      streamlit_app.py
    orchestration/
      __init__.py
      backfill.py
      checkpointer.py
      cli_demo.py
      demo_doubles.py
      workflow.py
    prompts/
      __init__.py
      detail_prompts.py
      knowledge_prompts.py
    repositories/
      __init__.py
      mongo_repos.py
      postgres_repos.py
    schemas/
      __init__.py
      backfill.py
      call.py
      customer.py
      decision.py
      details.py
      graph_state.py
      knowledge.py
      state.py
      technician.py
      visit.py
    services/
      __init__.py
      call_logger.py
      distance.py
      langsmith_diagnostics.py
      llm_client.py
      persistence_service.py
      rag_service.py
      telephony_simulator.py
    utils/
      __init__.py
      data_loader.py
  assets/
    architecture_diagram.png
  data/
    customers.json
    technicians.json
    training_examples.jsonl
    visits.json
    waiting_list.json
  docs/
    LANGSMITH_TRACE_GUIDE.md
    TEST_RESULTS.md
  knowledge_base/
    faq.md
    price_list.md
  tests/
    test_calling_agent.py
    test_data_models.py
    test_database.py
    test_decision_agent.py
    test_detail_agent.py
    test_e2e_integration.py
    test_frontend_service.py
    test_knowledge_agent.py
    test_langgraph_workflow.py
    test_live_mongodb.py
    test_live_postgres.py
    test_waiting_list_backfill.py
  .env.example
  .gitignore
  alembic.ini
  constraints.txt
  pytest.ini
  README.md
  requirements.txt
```

## Setup & Installation

1. Create and activate a virtual environment:
   ```bash
   cd repairflow-ai
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   # source .venv/bin/activate
   ```
2. Install dependencies reproducibly using the tested constraints file:
   ```bash
   pip install -r requirements.txt -c constraints.txt
   ```
3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Set `GEMINI_API_KEY`, `POSTGRES_URL`, `MONGODB_URI`, `MONGODB_DB_NAME=repairflow`, and optionally `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT=repairflow-ai`. Never commit `.env`.

## Database Migrations & Seeding

1. Apply PostgreSQL migrations:
   ```bash
   alembic upgrade head
   ```
2. Seed the initial dataset (idempotent; loads 14 customers, 3 technicians, 10 visits, 4 waiting-list entries):
   ```bash
   python -m app.db.seed
   ```
3. Seed interconnected PostgreSQL + MongoDB demo records across all scenarios (idempotent):
   ```bash
   python -m app.db.seed_demo_data
   ```

## Running the Application & CLI Demos

- **Deterministic simulation** (offline test doubles in `app/orchestration/demo_doubles.py`, `MemorySaver`, no external APIs or DBs required):
  ```bash
  python -m app.orchestration.cli_demo --scenario success --mode deterministic
  python -m app.orchestration.cli_demo --scenario backfill --mode deterministic
  python -m app.orchestration.cli_demo --scenario escalate --mode deterministic --human-action reject_schedule
  ```
- **Live LLM simulation** (calls live Gemini & ChromaDB with in-memory workflow state; does not imply live PostgreSQL/MongoDB persistence):
  ```bash
  python -m app.orchestration.cli_demo --scenario success --mode live-llm
  ```
- **Integrated application run** (`RepairFlowApplication(startup_mode="strict")`; requires reachable PostgreSQL, MongoDB, and Gemini):
  ```bash
  python -m app.orchestration.cli_demo --scenario success --mode integrated
  ```
- **Interactive terminal prompts:** Add `--interactive` to enter IVR responses, customer messages, and human operator actions interactively.

## Running the Call Simulator Frontend (Streamlit)

Start the browser-based call simulation interface:

```bash
streamlit run app/frontend/streamlit_app.py
```

The interface supports deterministic offline simulation (mocked LLM doubles) and live Gemini execution across confirmation, waiting-list backfill, and safety escalation scenarios.

## Running Tests

- **Unit & mocked integration tests** (SQLite + in-memory doubles, no live DBs required):
  ```bash
  python -m pytest -v
  ```
- **Full suite including live PostgreSQL & live MongoDB integration tests**:
  Set `REPAIRFLOW_TEST_POSTGRES_URL` to an **isolated test database** (name must contain `test`, e.g. `repairflow_test`) and `REPAIRFLOW_TEST_MONGODB_URI` in your shell, then run:
  ```bash
  python -m pytest -v
  ```
  See [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md) for the exact verified test breakdown.

## Known Limitations & Future Improvements

- **Simulated Telephony:** Outbound calls use `SimulatedTelephonyProvider` (`app/services/telephony_simulator.py`) rather than live Twilio telephony.
- **Distance & Travel Time:** Technician ranking uses Haversine straight-line distance and a fixed configurable travel buffer rather than live road-traffic routing APIs.
- **No Production REST API or Webhook Server:** The project includes a Streamlit-based frontend for simulating and monitoring repair-call workflows. However, a production-ready REST API and external platform webhook integration have not been implemented. These remain proposed integration points for deployment with an external service platform.
