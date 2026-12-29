# RepairFlow AI — Levels 1–6: Foundation, Agents & Database Integration

## Project Overview

RepairFlow AI is an AI-powered appliance repair coordination system. This repository implements:
- **Level 1:** Project foundation, Pydantic v2 schemas, centralized environment configuration, validated JSON mock datasets, and Haversine distance/ranking preparation.
- **Level 2:** Modular outbound IVR **Calling Agent** with terminal-based telephony simulation, opt-out & calling-window enforcement, Hindi/English IVR prompts, structured call logging, and JSON `CallSession` persistence.
- **Level 3:** LangChain + Gemini **Detail Agent** that collects structured `RepairDetails` (`appliance_problem`, `address_landmark`, `preferred_time_slot`) from Hindi, English, and Hinglish free-text responses, handles ambiguities/corrections, and detects intent revisions.
- **Level 4:** LangChain + ChromaDB **RAG Knowledge Agent** that answers English and Hindi customer questions strictly from local `faq.md` and `price_list.md` documents, with similarity-threshold gating and automatic human escalation for unsupported queries.
- **Level 5:** Deterministic **Decision Agent** (`app/agents/decision_agent.py`) that consumes upstream agent outcomes and generates a validated technician-wise schedule, allocates freed slots to FIFO waiting-list customers, enforces double-booking/travel-buffer rules, and escalates urgent or unclear cases.
- **Level 6:** Persistent **PostgreSQL (SQLAlchemy 2.x + Alembic)** and **MongoDB (PyMongo)** integration with repository layers, `btree_gist` double-booking exclusion constraints, idempotent JSON seeding, and `PersistenceService` partial-failure tracking.

> **Scope Note:** Level 7 (full LangGraph end-to-end orchestration), real Twilio telephony, REST APIs, and frontend components are intentionally excluded.

## Technology Stack

- **Language:** Python 3.11+
- **Data Validation:** Pydantic v2
- **Configuration:** `python-dotenv` + `zoneinfo`
- **Testing:** `pytest`
- **Mock Storage:** JSON files (`data/*.json`)

## Project Structure

```text
repairflow-ai/
  app/
    __init__.py
    config.py
    agents/
      __init__.py
      calling_agent.py
      decision_agent.py
      detail_agent.py
      knowledge_agent.py
    prompts/
      __init__.py
      detail_prompts.py
      knowledge_prompts.py
    schemas/
      __init__.py
      call.py
      customer.py
      decision.py
      details.py
      knowledge.py
      visit.py
      technician.py
      state.py
    services/
      __init__.py
      call_logger.py
      distance.py
      llm_client.py
      rag_service.py
      telephony_simulator.py
    utils/
      __init__.py
      data_loader.py
  data/
    customers.json
    visits.json
    technicians.json
    waiting_list.json
  knowledge_base/
    faq.md
    price_list.md
  tests/
    test_calling_agent.py
    test_data_models.py
    test_decision_agent.py
    test_detail_agent.py
    test_knowledge_agent.py
  .env.example
  .gitignore
  requirements.txt
  README.md
```

## Environment Setup

1. Copy `.env.example` to `.env` (never commit `.env` to Git):
   ```bash
   cp .env.example .env
   ```
2. Update `.env` as needed:
   - `APP_NAME`: Application display name (default: `"RepairFlow AI"`)
   - `REPAIR_SERVICE_COMPANY_NAME`: Configurable repair service business name (default: `"Home Appliance Repair Services"`)
   - `APP_ENV`: Runtime environment (default: `development`)
   - `TIMEZONE`: Service timezone (default: `Asia/Kolkata`)
   - `SERVICE_DATE`: Optional `YYYY-MM-DD` override; when blank, defaults to today's date in `TIMEZONE`
   - `GEMINI_API_KEY` / `LANGSMITH_API_KEY`: API key placeholders for later levels
   - `LANGSMITH_PROJECT`: LangSmith project name (default: `repairflow-ai`)

## Installation Commands

```bash
cd repairflow-ai
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## How to Load Mock Data

`visits.json` uses the dynamic `"TOMORROW"` token for `appointment_date`. When loaded via `app.utils.data_loader`, `"TOMORROW"` is resolved to `settings.service_date + 1 day`, ensuring mock appointments never become outdated.

```python
from app.utils import load_all_datasets

datasets = load_all_datasets()
print(f"Customers: {len(datasets.customers)}")
print(f"Visits: {len(datasets.visits)} (date: {datasets.visits[0].appointment_date})")
print(f"Technicians: {len(datasets.technicians)}")
print(f"Waiting List: {len(datasets.waiting_list)}")
```

## Calling Agent (Level 2)

The `CallingAgent` (`app/agents/calling_agent.py`) coordinates outbound IVR confirmation calls for tomorrow's scheduled visits:

1. **Pre-call checks (voice-only):**
   - Verifies `voice_call_opt_out` is `False` (skips with `skipped_opt_out` if `True`).
   - Verifies the current local time is within `preferred_call_window` (supports both ordinary `09:00-11:00` and overnight `22:00-02:00` windows).
2. **Telephony abstraction:** Uses the `TelephonyProvider` protocol (`app/services/telephony_simulator.py`), allowing `SimulatedTelephonyProvider` to be swapped for Twilio later without changing agent logic.
3. **IVR flow:**
   - Logs system prompts (`greeting_played`, `appointment_prompted`) chronologically when played, before collecting customer responses.
   - Plays the configurable company greeting and prompts for language (`1` = Hindi, `2` = English; max 3 consecutive invalid attempts). Language is stored only on `CallSession.selected_language`.
   - Prompts in the selected language to confirm (`1`), cancel (`2`), or reschedule (`3`).
   - Supports explicit tokens (`opt_out`, `stop`, `dnd`) and deterministic natural-language opt-out phrases (e.g., `"Do not call me again."`, `"Please stop calling."`) during both language and appointment selection, setting `voice_call_opt_out = True` without treating it as an appointment cancellation.
4. **Structured Call Logging:** `CallLogger` (`app/services/call_logger.py`) emits structured JSON logs and persists each `CallSession` (including `conversation_history`) to JSON.
5. **Mock Data Conventions:** Initial `visits.json` records start with `technician_id: null` (unassigned), and `waiting_list.json` tracks FIFO queue entries via `queue_position`.

### Example Simulated Call Output

```text
[SIMULATOR] Dialing +919811234501... Ringing...
[SIMULATOR] Call answered.
[AGENT]: Hello! This is an automated call from Home Appliance Repair Services regarding your appliance repair appointment scheduled for tomorrow. For Hindi, press 1. For English, press 2.
[CUSTOMER]: 1
[AGENT]: Kal ki visit confirm karne ke liye 1 dabayein, cancel karne ke liye 2 dabayein, aur reschedule karne ke liye 3 dabayein.
[CUSTOMER]: 1
[AGENT]: Dhanyavaad. Kal ke liye aapki repair visit confirm ho gayi hai. Namaste.
STATUS: completed LANG: Hindi CHOICE: confirm
```

## Detail Agent (Level 3)

The `DetailAgent` (`app/agents/detail_agent.py`) collects structured repair details from customers who confirmed or requested rescheduling through the Calling Agent:

- **Architecture:**
  - `app/prompts/detail_prompts.py` separates LangChain `ChatPromptTemplate` prompts from agent business logic.
  - `app/services/llm_client.py` wraps `ChatGoogleGenerativeAI` (`GEMINI_API_KEY`, `GEMINI_MODEL`) with `.with_structured_output(RepairDetails)` behind the `DetailExtractor` protocol for deterministic testing.
  - `app/schemas/details.py` defines `RepairDetails` and `DetailAgentResult`.
- **Capabilities:**
  - Preserves `CallSession.selected_language` (Hindi/English) and supports Hinglish input.
  - Merges multi-turn answers and supports customer corrections without fabricating missing fields.
  - Flags ambiguous time expressions (e.g., `"sometime after lunch, maybe"`) for clarification.
  - Detects intent revisions (e.g., `"Actually, I will not be home."` after an initial confirmation) and updates `customer_choice` to `reschedule`.

### Example Input / Output

**Customer (English):** `"My washing machine is making a loud noise. My house is near Hanuman temple. Afternoon would be better."`

```json
{
  "appliance_problem": "Washing machine making a loud noise",
  "address_landmark": "Near Hanuman temple",
  "preferred_time_slot": "Afternoon",
  "needs_clarification": false,
  "missing_fields": [],
  "clarification_reason": null,
  "intent_revision": null,
  "revision_reason": null
}
```

## Knowledge Agent & RAG Pipeline (Level 4)

The `KnowledgeAgent` (`app/agents/knowledge_agent.py`) answers customer questions in English and Hindi strictly from the local `knowledge_base/` documents:

- **Knowledge Base (`knowledge_base/`):**
  - `faq.md`: Mock company policies for appointment confirmation, cancellation, rescheduling, inspection, 30-day service warranty, Bengaluru coverage, technician visit hours, payment methods, and repair timelines.
  - `price_list.md`: Clearly labeled mock pricing in INR for washing machine, refrigerator, AC, microwave, and common component repairs.
- **RAG Pipeline (`app/services/rag_service.py`):**
  - `load_knowledge_documents()` loads `.md` files as LangChain `Document` objects with `source` metadata.
  - `split_knowledge_documents()` splits documents into overlapping chunks (`chunk_size=500`, `chunk_overlap=80`) with `chunk_index` metadata.
  - `ChromaRAGService` embeds chunks with `GoogleGenerativeAIEmbeddings` (`GEMINI_EMBEDDING_MODEL`, default `models/text-embedding-004`) and stores them in a persistent ChromaDB collection (`data/chroma_db/`) configured with `hnsw:space = cosine`.
- **Similarity Threshold Interpretation:**
  - ChromaDB returns cosine distance `d` in `[0, 2]`. `ChromaRAGService` converts this to normalized similarity `score = max(0.0, min(1.0, 1.0 - d))`.
  - `RAG_SIMILARITY_THRESHOLD` (default `0.65`) filters out weak or irrelevant chunks before calling the LLM. Because score distributions vary by embedding model, this threshold is configurable via `.env`.
- **Hallucination Prevention:**
  - If retrieval returns zero chunks above `RAG_SIMILARITY_THRESHOLD`, the LLM is not called and the query is immediately escalated (`answered=False`, `requires_human=True`).
  - Even when chunks pass the threshold, `LangChainKnowledgeGenerator` uses `.with_structured_output(KnowledgeAgentAnswer)` and `KNOWLEDGE_SYSTEM_PROMPT` (`app/prompts/knowledge_prompts.py`), requiring `is_grounded=True` strictly from the retrieved context; otherwise, the agent escalates to a human.

### Building / Rebuilding the Vector Store

```python
from app.services import ChromaRAGService

rag = ChromaRAGService()
chunk_count = rag.build_vector_store(rebuild=True)
print(f"Indexed {chunk_count} chunks.")
```

### Running the Knowledge Agent

```python
from app.agents import KnowledgeAgent

agent = KnowledgeAgent()
result = agent.answer_question("What payment methods do you accept?")
print(result.model_dump_json(indent=2))
```

### Example Answered Query

```json
{
  "question": "How much is washing machine inspection?",
  "answer": "Washing machine inspection & diagnosis is ₹299 (mock company data, adjusted against repair charges if approved).",
  "answered": true,
  "requires_human": false,
  "escalation_reason": null,
  "sources": ["price_list.md"],
  "retrieved_chunks": [...]
}
```

### Example Human-Escalation Query

```json
{
  "question": "Do you offer a 5-year extended warranty plan?",
  "answer": "Our policy only covers a 30-day service warranty; I will escalate your request for extended warranty options.",
  "answered": false,
  "requires_human": true,
  "escalation_reason": "Extended 5-year warranty is not defined in faq.md.",
  "sources": [],
  "retrieved_chunks": [...]
}
```

## Decision Agent (Level 5)

The `DecisionAgent` (`app/agents/decision_agent.py`) deterministically generates tomorrow's technician-wise schedule (`ScheduleDecision` in `app/schemas/decision.py`) using zero LLM calls for allocation, distance calculation, or conflict detection.

- **Scheduling Algorithm:**
  1. **Input Validation & Date Filtering:** Validates unique customer, technician, visit, and waiting-list IDs/positions, technician shift bounds (`start_time < end_time`), and positive duration / non-negative travel buffer. Filters visits strictly to the target `appointment_date` without modifying original visit dates.
  2. **Status Classification & Cancellation:** Evaluates each visit alongside `CustomerInteractionInput`. Cancellations release slot capacity only when the previously assigned `technician_id` is known and valid; otherwise the cancellation is recorded without guessing capacity.
  3. **Confirmed & Rescheduled Allocation:** Allocates confirmed visits first. Reschedule requests are scheduled only when the customer specifies a compatible new slot; if no alternative slot is specified, the visit is marked `pending_details`, and if the requested slot is unavailable, it is escalated for human follow-up rather than picking an unapproved time.
  4. **Technician Eligibility Rules:** A technician is eligible only if they have the required `ApplianceType` skill, the slot is in `remaining_available_slots`, the slot fits `working_hours` (times + weekday) and `APPOINTMENT_DURATION_MINUTES` (default `90`), and it does not overlap existing assignments or violate `TRAVEL_BUFFER_MINUTES` (default `30`).
  5. **Location-Based Ranking:** Eligible technicians are ranked by Haversine straight-line distance from their **preceding appointment's customer location** (if an earlier slot is already assigned) or their `base_location` otherwise.
  6. **FIFO Waiting-List Allocation:** Processes waiting-list entries strictly by `queue_position`. Entries missing repair details are routed to `pending_details` rather than guessed.
  7. **Human Escalation Conditions:** Safety keywords (e.g., `"burning smell"`, `"smoke"`, `"spark"`), Knowledge Agent `requires_human=True`, missing/ambiguous details, unresolved visit status, or no eligible technician/slot.
  8. **Double-Booking Prevention:** `validate_schedule()` verifies the complete `ScheduleDecision` before returning—checking `technician_id` key consistency, `appointment_date` consistency, declared/freed slot availability, overlapping slots, travel buffer, duplicate visit/customer assignments, skill mismatches, and working-hour violations.

### Example Decision Output

```json
{
  "appointment_date": "2026-12-31",
  "technician_schedules": {
    "TECH-001": {
      "technician_id": "TECH-001",
      "technician_name": "Rajesh Kumar",
      "assignments": [
        {
          "visit_id": "VIS-001",
          "customer_id": "CUST-001",
          "technician_id": "TECH-001",
          "appointment_date": "2026-12-31",
          "time_slot": "11:00-13:00",
          "appliance_type": "air_conditioner",
          "allocation_status": "scheduled",
          "decision_reason": "Confirmed air_conditioner visit assigned to nearest eligible technician TECH-001 (0.76 km).",
          "distance_km": 0.757
        }
      ],
      "remaining_available_slots": ["18:00-20:00"]
    }
  },
  "validation_passed": true,
  "validation_errors": []
}
```

### Known Limitations

- Straight-line Haversine distance is used as a proximity heuristic rather than real-time road distance or traffic travel time; `TRAVEL_BUFFER_MINUTES` (default `30`) is a simplified fixed buffer between consecutive appointments rather than guaranteed real-world travel feasibility.
- `DetailAgent` and `KnowledgeAgent` tests use mocked LLM/retriever responses; live Gemini/ChromaDB calls require a valid `GEMINI_API_KEY` and `chromadb>=0.6.0` (or `numpy<2.0`).

## Database Integration (Level 6)

### Architecture

- **PostgreSQL (`app/db/postgres_models.py`, `app/repositories/postgres_repos.py`):** Stores structured business entities (`customers`, `technicians`, `visits`, `waiting_list`, `call_responses`, `final_schedule`) using SQLAlchemy 2.x and Alembic (`alembic/versions/0001_initial_schema.py`).
- **Double-Booking Prevention:** `final_schedule` enforces a `UniqueConstraint` on `(technician_id, appointment_date, start_time, end_time)`, a PostgreSQL `btree_gist` `EXCLUDE USING gist` constraint preventing overlapping minute ranges, and `SELECT ... FOR UPDATE` transactional locking in `FinalScheduleRepository.save_schedule_decision()`.
- **MongoDB (`app/db/mongo.py`, `app/repositories/mongo_repos.py`):** Stores flexible interaction documents (`call_transcripts`, `extracted_details`, `agent_decision_logs`, `human_escalations`) with UTC timestamps and indexes on `call_id`, `customer_id`, `visit_id`, and `escalation_status`.
- **Partial-Failure Handling (`app/services/persistence_service.py`):** `PersistenceService` reports `PersistenceOutcome(postgres_ok, mongo_ok, errors)` so a MongoDB logging failure after a PostgreSQL commit is explicitly surfaced.

### Setup, Migrations & Seeding

1. **PostgreSQL:** Install PostgreSQL 15+ and create the database:
   ```sql
   CREATE DATABASE repairflow;
   ```
2. **MongoDB:** Start MongoDB locally (default `mongodb://localhost:27017`).
3. **Environment Variables (`.env`):**
   ```env
   POSTGRES_URL=postgresql+psycopg://postgres:postgres@localhost:5432/repairflow
   MONGODB_URI=mongodb://localhost:27017
   MONGODB_DB_NAME=repairflow_ai
   ```
4. **Run Alembic Migrations:**
   ```bash
   alembic upgrade head
   ```
5. **Seed Initial Mock Data (Idempotent):**
   ```bash
   python -m app.db.seed
   ```

## How to Run Tests

From inside `repairflow-ai/`:

```bash
# Run all unit & repository tests (Levels 1 through 6)
python -m pytest -v

# Run only Level 6 database & persistence tests (uses in-memory SQLite + Mongo double)
python -m pytest tests/test_database.py -v
```
