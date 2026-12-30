# RepairFlow AI — Test & Verification Results

This document records the verified test execution results for **RepairFlow AI**.

## Execution Metadata

- **Base Git Commit SHA:** `9ddd018` (with final quality-review updates verified locally)
- **Execution Date:** `2026-12-30`
- **Python Version:** `3.12.7`
- **Command:** `python -m pytest -v` (with `REPAIRFLOW_TEST_POSTGRES_URL` and `REPAIRFLOW_TEST_MONGODB_URI` set)
- **Result:** **140 passed, 0 failed, 0 skipped** (`46.08s`)

## Test Breakdown: Live Databases vs. Unit / Mocked Tests

### Live Database Integration Tests (4 tests)

| Test | Target Service | Status |
| :--- | :--- | :--- |
| `tests/test_live_postgres.py::test_live_postgres_migrations_seed_and_exclusion_constraint` | Live PostgreSQL (`localhost:5432`) | Passed |
| `tests/test_live_postgres.py::test_live_postgres_concurrent_backfill_advisory_lock` | Live PostgreSQL (`localhost:5432`, 2 independent engines) | Passed |
| `tests/test_live_postgres.py::test_live_postgres_durable_checkpoint_recovery_across_restart` | Live PostgreSQL (`localhost:5432`, `PostgresSaver`) | Passed |
| `tests/test_live_mongodb.py::test_live_mongodb_indexes_and_repositories` | Live MongoDB Atlas | Passed |

### Unit, SQLite, & Mocked Integration Tests (136 tests)

- **Calling Agent (`tests/test_calling_agent.py`):** 22 passed (simulated telephony, bilingual IVR, opt-out phrase detection, overnight windows, chronological logs).
- **Data Models & Distance (`tests/test_data_models.py`):** 18 passed (Pydantic v2 schemas, mock JSON datasets, Haversine distance & ranking).
- **Database Repositories (`tests/test_database.py`):** 6 passed (SQLite FK integrity, rollbacks, SQL/MongoDB query helpers with in-memory MongoDB double).
- **Decision Agent (`tests/test_decision_agent.py`):** 20 passed (deterministic scheduling, travel buffer, double-booking prevention, escalations).
- **Detail Agent (`tests/test_detail_agent.py`):** 10 passed (Hindi/English/Hinglish extraction, ambiguity, intent revision, mocked LLM error handling).
- **E2E Integration (`tests/test_e2e_integration.py`):** 5 passed (application lifecycle, checkpoint recovery, `strict` vs `development` startup modes).
- **Knowledge Agent (`tests/test_knowledge_agent.py`):** 10 passed (FAQ & price-list RAG, unknown price escalation, threshold gating with mocked LLM/retriever).
- **LangGraph Workflow (`tests/test_langgraph_workflow.py`):** 21 passed (conditional routing, all 5 human actions, 10-visit daily schedule, LangSmith config).
- **Waiting-List Backfill (`tests/test_waiting_list_backfill.py`):** 14 passed (FIFO outreach, IVR `invalid_input` bounded retries, SQLite concurrency test).

## Warnings Observed

- `DeprecationWarning` (x2 in `tests/test_database.py::test_required_sql_queries_execute_cleanly`): Python 3.12 default `sqlite3` date adapter deprecation in SQLAlchemy.
- `DeprecationWarning` (x1 in `tests/test_live_postgres.py::test_live_postgres_migrations_seed_and_exclusion_constraint`): Alembic `path_separator` configuration deprecation for `prepend_sys_path`.

## CLI & Live-LLM Verification

- `python -m app.orchestration.cli_demo --scenario success --mode deterministic`: Passed (`Workflow status: completed`).
- `python -m app.orchestration.cli_demo --scenario backfill --mode deterministic`: Passed (`Workflow status: completed`, `VIS-BF-VIS-001-CUST-101` scheduled).
- `python -m app.orchestration.cli_demo --scenario escalate --mode deterministic --human-action reject_schedule`: Passed (`Resumed status: human_rejected`).
- `python -m app.orchestration.cli_demo --scenario success --mode integrated`: Passed (`Mode: integrated | Checkpointer: postgres`).
- See [LANGSMITH_TRACE_GUIDE.md](LANGSMITH_TRACE_GUIDE.md) for verified LangSmith trace URLs.
