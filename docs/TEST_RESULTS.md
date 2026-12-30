# RepairFlow AI — Test & Verification Results

This document records the verified test execution results for **RepairFlow AI**.

## Execution Metadata

- **Execution Date:** `2026-12-31`
- **Python Version:** `3.12.7`
- **Command:** `python -m pytest -v` (with `REPAIRFLOW_TEST_POSTGRES_URL` pointing to the isolated `repairflow_test` database)
- **Result:** **152 passed, 0 failed, 1 skipped** (`153` collected, `51.49s`)

## Test Breakdown: Live Databases vs. Unit / Mocked Tests

### Live Database Integration Tests (4 tests collected: 3 passed, 1 skipped)

| Test | Target Service | Status |
| :--- | :--- | :--- |
| `tests/test_live_postgres.py::test_live_postgres_migrations_seed_and_exclusion_constraint` | Live PostgreSQL (`repairflow_test`) | Passed |
| `tests/test_live_postgres.py::test_live_postgres_concurrent_backfill_advisory_lock` | Live PostgreSQL (`repairflow_test`, 2 independent engines) | Passed |
| `tests/test_live_postgres.py::test_live_postgres_durable_checkpoint_recovery_across_restart` | Live PostgreSQL (`repairflow_test`, `PostgresSaver`) | Passed |
| `tests/test_live_mongodb.py::test_live_mongodb_indexes_and_repositories` | Live MongoDB Atlas (`repairflow_ai_test`) | Skipped (`REPAIRFLOW_TEST_MONGODB_URI` omitted; Atlas TLS blocked on current IP) |

### Unit, SQLite, & Mocked Integration Tests (149 passed)

| Test File | Passed | Scope |
| :--- | :---: | :--- |
| [tests/test_calling_agent.py](../tests/test_calling_agent.py) | 22 | Simulated telephony, bilingual IVR, opt-out phrase detection, overnight windows, chronological logs |
| [tests/test_data_models.py](../tests/test_data_models.py) | 18 | Pydantic v2 schemas, mock JSON datasets, Haversine distance & ranking |
| [tests/test_database.py](../tests/test_database.py) | 10 | SQLite FK integrity, rollbacks, SQL/MongoDB query helpers, idempotent demo seeding & DB viewer |
| [tests/test_decision_agent.py](../tests/test_decision_agent.py) | 23 | Deterministic scheduling, travel buffer, double-booking prevention, escalations |
| [tests/test_detail_agent.py](../tests/test_detail_agent.py) | 11 | Hindi/English/Hinglish extraction, ambiguity, intent revision, mocked LLM error handling |
| [tests/test_e2e_integration.py](../tests/test_e2e_integration.py) | 5 | Application lifecycle, checkpoint recovery, `strict` vs `development` startup modes |
| [tests/test_frontend_service.py](../tests/test_frontend_service.py) | 10 | Streamlit phone keypad IVR, No Answer -> waitlist, not-at-home cancel, booked/vague slot prompts, customer selection |
| [tests/test_knowledge_agent.py](../tests/test_knowledge_agent.py) | 13 | FAQ & price-list RAG, unrelated product decline, related missing price escalation, threshold gating |
| [tests/test_langgraph_workflow.py](../tests/test_langgraph_workflow.py) | 23 | Conditional routing, all 5 human actions, 10-visit daily schedule, LangSmith config |
| [tests/test_waiting_list_backfill.py](../tests/test_waiting_list_backfill.py) | 14 | FIFO outreach, IVR `invalid_input` bounded retries, SQLite concurrency test |
| **Unit / SQLite / Mocked Total** | **149** | `22 + 18 + 10 + 23 + 11 + 5 + 10 + 13 + 23 + 14 = 149` |

## Warnings Observed

- `DeprecationWarning` (x2 in `tests/test_database.py::test_required_sql_queries_execute_cleanly`): Python 3.12 default `sqlite3` date adapter deprecation in SQLAlchemy.
- `DeprecationWarning` (x1 in `tests/test_live_postgres.py::test_live_postgres_migrations_seed_and_exclusion_constraint`): Alembic `path_separator` configuration deprecation for `prepend_sys_path`.

## Known Limitations

- **Live MongoDB Atlas:** `test_live_mongodb.py` was skipped in this run because MongoDB Atlas rejected TLS from the current IP (`SSL: TLSV1_ALERT_INTERNAL_ERROR`). It passed previously when the IP was allowlisted.
- **Simulated Telephony & Travel Buffer:** Outbound calls use `SimulatedTelephonyProvider`; technician distance ranking uses Haversine straight-line distance and a fixed travel buffer.
