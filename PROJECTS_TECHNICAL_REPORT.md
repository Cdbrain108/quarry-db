# Master Technical Deep-Dive Report — 7 AI & ML Projects

> Every architectural detail, model ID, embedding/reranker configuration, threshold, FastAPI route, LangGraph/CrewAI state machine, and sandbox rule below is grounded directly in each project's source code.

---

# Project 1: Argus (`ARGUS_EDA_TOOL`)

## 1. End-to-End Architecture & Initialization Flow
1. **Boot (`backend/main.py`):**
   - Instantiates `app = FastAPI(title="ARGUS Agentic Backend", version="0.1.0")` with `CORSMiddleware` (`allow_origins=["*"]`, `allow_methods=["*"]`, `allow_headers=["*"]`).
   - Registers 8 API routers: `auth.router`, `datasets.router`, `chat.router`, `analysis.router`, `cleaning.router`, `features.router`, `reports.router`, `sessions.router`.
   - Mounts `frontend/dist/assets` at `/assets` and serves `frontend/dist/index.html` via `_spa()` / `spa_catch_all()` (explicitly returning HTTP `404` for unknown `/api/*` paths so missing API routes never return HTML).
   - `@app.on_event("startup") -> startup_warmup()` pre-compiles the LangGraph singleton (`backend/agents/graph.py -> get_analyst_graph()`).
   - **Deployment (`argus.service`, `Dockerfile`):** Runs as systemd `argus.service` (`ubuntu` user, `/home/ubuntu/argus_app/run_server.sh`) on Ubuntu VM or via multi-stage `Dockerfile` (Node 20 frontend build + Python 3.12 FastAPI runner on port `8001`), with Firebase Hosting (`https://argus-eda.web.app`).
2. **Runtime Execution Flow:**
   - Dataset upload (`POST /api/datasets/upload`) or demo load (`POST /api/datasets/demo`) parses CSV/Excel/Parquet into a Pandas DataFrame, computes `compute_dataset_overview()` (`backend/analysis/overview.py`) + 0–100 `health_score` (`backend/analysis/adapters.py`), and stores the session in `dataset_service`.
   - Chat (`POST /api/chat`) invokes the 6-node LangGraph `StateGraph(AnalystState)` (`planner -> conversational | canned_tool | sandbox_code -> [self_correct] -> explainer`).

## 2. Data Preparation & Data Pipeline
- **File Ingestion (`backend/services/dataset_service.py`):** Reads `.csv`, `.xlsx`/`.xlsm` (`openpyxl`), `.xls` (`xlrd`), and `.parquet` (`pyarrow`).
- **Logical Type Inference (`backend/analysis/column_types.py -> logical_type()`):** Classifies every column into `boolean`, `numeric`, `categorical`, `datetime`, `text`, `identifier`, `constant`, or `empty`.
- **0–100 Dataset Health Score (`backend/analysis/adapters.py`):**
  - `missing_penalty = min(40, round(missing_pct * 2))`
  - `dup_penalty = min(20, round(dup_pct * 2))`
  - `outlier_penalty = min(40, round(mean_outlier_pct * 2))` using `1.5 * IQR` fences across numeric columns with `len >= 4`
  - `constant_penalty = min(10, round(len(constant_cols) / len(df.columns) * 20))`
  - `health_score = max(0, 100 - missing_penalty - dup_penalty - outlier_penalty - constant_penalty)`
- **Overview Metrics (`backend/analysis/overview.py -> compute_dataset_overview()`):** Missingness map (`clean` 0%, `low` <10%, `medium` <50%, `high` >=50%), skewness, IQR outlier counts, and top pairwise correlations.

## 3. LLM, Model Initialization & Connections
- **Key & Provider Registry (`backend/config.py`):**
  - Reads `NVIDIA_API_KEYS`, `GROQ_API_KEYS`/`GROQ_API_KEY`, `VYCEAI_API_KEYS`/`VYCE_API_KEY`, `INCEPTION_API_KEYS`/`INCEPTION_API_KEY`, `NARA_API_KEYS`/`NARA_API_KEY`, plus `ARGUS_API_KEYS_FILE` (default `api_keys.txt`) matched by prefix (`nvapi-`, `gsk_`, `sk-484b`, `sk_`, `sk-nry-`).
  - Preferred provider: `ARGUS_LLM_PROVIDER` (default `"groq"`). Candidate keys per provider are shuffled (`random.shuffle`).
  - **Models & Endpoints:**
    - `groq`: `https://api.groq.com/openai/v1` -> `GROQ_MODEL` (default `"qwen/qwen3.8-27b"`)
    - `inception`: `https://api.inceptionlabs.ai/v1` -> `INCEPTION_MODEL` (default `"mercury-2"`)
    - `vyce`: `https://vyceai.com/v1` -> `VYCE_MODEL` (default `"deepseek-v4-flash"`)
    - `nara`: `https://router.bynara.id/v1` -> `NARA_MODEL` (default `"agnes-2.5-flash"`)
    - `nvidia`: `https://integrate.api.nvidia.com/v1` -> `NVIDIA_MODEL` (default `"nvidia/nemotron-3-super-120b-a12b"`)
- **Client & Failover (`backend/services/llm.py`):**
  - Uses `openai.OpenAI` / `openai.AsyncOpenAI` with `max_retries=0`, `ARGUS_LLM_TIMEOUT` (default `10.0`s), and `ARGUS_LLM_CODEGEN_TIMEOUT` (default `25.0`s).
  - `chat_completion()` walks `llm_candidates()` and fails over automatically on errors classified by `_classify_error()` (`llm_payment_required`, `llm_timeout`, `llm_auth`, `llm_model_not_found`, `llm_rate_limited`, `llm_error`), raising `LLMUnavailable` if all fail.
  - `explainer_node` uses `max_tokens=180, temperature=0.2, timeout=6.0`.

## 4. FastAPI & Routing Mechanisms
- **Root (`backend/main.py`):** `GET /health`, `GET /api/health`, `GET /`, `GET /workflow`, `GET /{asset_path:path}`.
- **Auth (`/api/auth`):** `POST /login`, `POST /signup`, `GET /me`, `POST /logout`, `GET /rating`, `POST /rating`.
- **Datasets (`/api/datasets`):** `POST /upload`, `POST /demo`, `GET ""`, `GET /{dataset_id}`, `GET /{dataset_id}/preview`, `GET /{dataset_id}/health`, `GET /{dataset_id}/narrative`, `GET /{dataset_id}/columns`, `GET /{dataset_id}/export`.
- **Chat & Analysis:** `POST /api/chat`, `POST /api/analysis/run`, `GET /api/analysis/{analysis_id}`, `POST /api/feature-discovery/run`.
- **Cleaning & Reports & Sessions:** `POST /api/cleaning/scan`, `POST /api/cleaning/apply`, `GET /api/cleaning/{dataset_id}/download`, `POST /api/reports/generate`, `GET /api/reports`, `GET /api/reports/{report_id}`, `GET /api/reports/{report_id}/download`, `POST /api/sessions`, `GET /api/sessions`, `GET /api/sessions/{session_id}`, `GET /api/sessions/{session_id}/history`.
- **Intent Routing (`backend/agents/planner.py -> Planner.classify_intent()`):** Runs `_heuristic_intent()` first; if `confidence >= 0.8` or `not is_configured()`, skips LLM. Otherwise classifies into 13 intents in `INTENT_TO_TOOL`.

## 5. Module-by-Module Code Breakdown
- `backend/main.py`: FastAPI app, CORS, SPA catch-all, startup graph warmup.
- `backend/config.py` & `backend/services/llm.py`: Multi-provider key vault, `LLMConfig`, failover `chat_completion()`.
- `backend/agents/graph.py`: 6-node `StateGraph(AnalystState)` (`build_analyst_graph()`, `get_analyst_graph()`).
- `backend/agents/planner.py` & `tool_router.py`: `Planner(profile)` column resolution & intent routing.
- `backend/agents/orchestrator.py`: `AgentOrchestrator.handle_query()` for session history & `"explain"` follow-ups.
- `backend/tools/registry.py`: Deterministic tools (`analyze_dataset_health`, `clean_dataset_tool`, `run_univariate_tool`, `run_bivariate_tool`, `run_correlation_tool`, `run_multivariate_tool`, `run_feature_discovery_tool`, `run_feature_importance_tool`, `generate_dataset_summary`, `execute_tool`).
- `backend/sandbox/policies.py` & `runner.py`: AST validator + multiprocessing child sandbox.
- `backend/reports/`: `charts.py`, `generator.py`, `templates.py`.

## 6. Agentic / LangGraph Architecture
- **State Schema (`AnalystState` in `backend/agents/graph.py`):** `dataset_id`, `message`, `history`, `session_id`, `profile`, `df`, `intent`, `confidence`, `columns`, `status_steps`, `code`, `analysis`, `reply`, `error`, `retry_count`, `requires_custom_code`.
- **6 Nodes (`build_analyst_graph()`):**
  1. `planner` (`planner_node`): Calls `Planner(profile).resolve_columns()` and `classify_intent()`, resets `retry_count = 0`.
  2. `conversational` (`conversational_node`): Handles `meta_identity`, `dataset_suggestions`, `out_of_domain`.
  3. `canned_tool` (`canned_tool_node`): Runs deterministic Pandas/SciPy/scikit-learn tools via `route_tool()`.
  4. `sandbox_code` (`sandbox_code_node`): Generates custom Pandas code, validates via `validate_code()`, runs in `run_sandboxed_analysis()`.
  5. `self_correct` (`self_correction_node`): Repairs failed sandbox code once (`retry_count < 1`).
  6. `explainer` (`explainer_node`): Summarizes `compact_summary` with `chat_completion(max_tokens=180, temperature=0.2, timeout=6.0)`.
- **Edges:** `START -> planner`, `planner -> route_after_planner` (`conversational` | `canned_tool` | `sandbox_code`), `conversational -> END`, `canned_tool -> explainer`, `sandbox_code -> route_after_sandbox` (`self_correct` if `error and retry_count < 1` else `explainer`), `self_correct -> explainer`, `explainer -> END`.

## 7. Sandbox Environment (`backend/sandbox/policies.py`, `runner.py`)
- **Static AST Gate (`validate_code()`):** Max `30_000` chars; `ast.parse` + `ast.walk` blocks `BLOCKED_MODULES` (`os`, `sys`, `subprocess`, `socket`, `requests`, `shutil`, `pathlib`, `ctypes`, `pickle`, `sqlite3`, `pymongo`, `threading`, `multiprocessing`), non-`ALLOWED_MODULES`, `BLOCKED_BUILTINS` (`open`, `eval`, `exec`, `compile`, `globals`, `locals`, `vars`, `getattr`, `setattr`, `delattr`, `breakpoint`, `__import__`, `memoryview`, `exit`, `quit`, `help`), and `__` dunder names/attributes.
- **Process Isolation (`run_sandboxed_analysis()`):** `mp.get_context("spawn")` child process with `df.copy()`, restricted `_safe_globals()`, `MAX_TIMEOUT_SECONDS = 30` (clamped `1..60`s), `MAX_MEMORY_MB = 256`, `MAX_OUTPUT_CHARS = 20000`, and 5,000-row IPC cap.

## 8. Python Libraries & Tech Stack Reference
| Library | Where Used | Role |
| :--- | :--- | :--- |
| `fastapi` / `uvicorn` | `backend/main.py`, `backend/api/*.py` | REST API, CORS, static SPA serving |
| `langgraph` | `backend/agents/graph.py` | 6-node `StateGraph(AnalystState)` |
| `openai` | `backend/services/llm.py` | `OpenAI`/`AsyncOpenAI` multi-provider client |
| `pandas` / `numpy` | `backend/analysis/*.py`, `sandbox/runner.py` | DataFrames, health score, sandboxed transforms |
| `scipy` / `scikit-learn` | `backend/tools/registry.py`, `analysis/` | Chi-Square, correlation, RF importance, PCA, K-Means |
| `matplotlib` | `backend/reports/charts.py`, `generator.py` | Report charts and PDF export |
| `openpyxl` / `xlrd` / `pyarrow` | `backend/services/dataset_service.py` | Excel & Parquet ingestion |
| `PyJWT` / `pymongo` | `backend/api/auth.py` | JWT auth & MongoDB persistence |

---

# Project 2: Quarry DB (`Text_to_SQL`)

## 1. End-to-End Architecture & Initialization Flow
1. **Entry Points (`web/api.py`, `agent/cli.py`):**
   - Web (`web/api.py`): FastAPI app factory with `lifespan` running `cleanup_stale_sandboxes()` and building `build_graph(InMemorySaver())` per `Workspaces` manager.
   - CLI (`agent/cli.py`): Interactive terminal loop over the same `build_graph(InMemorySaver())`.
2. **Configuration (`config.py -> get_setting()`):** Reads `os.getenv()` (values loaded from `.env` via `python-dotenv`) and returns the default otherwise. Constants: `MAX_SQL_ATTEMPTS = 3`, `MAX_CLARIFY_ROUNDS = 3`, `MAX_REVISION_ROUNDS = 2`, `MAX_STEPS = 10`, `MAX_MODEL_CALLS = 30`, `MAX_RESULT_ROWS = 500`, `SANDBOX_TIMEOUT_SEC = 5.0`, `REAL_EXEC_TIMEOUT_SEC = 10.0`, `MAX_BACKUPS = 20`, `CONFIRM_ON = {"destructive"}`.

## 2. Data Preparation & Data Pipeline
- **SQLite (`db/demo.py`, `db/manager.py`, `db/inspector.py`):** Stores DBs in `workspace/`, snapshots in `workspace/.sandbox/`, backups in `workspace/.backups/` (pruned to 20 via `prune_backups()`), and dropped DBs in `workspace/.trash/`. `db/demo.py` seeds `retail_demo` (`products`, `customers`, `orders`).
- **Supabase PostgreSQL (`db/supabase.py`, `db/backends/postgres_backend.py`):** Connects via `DATABASE_URL` (`sslmode=require`), validates `DB_SCHEMA` (default `public` / `agent_data`, rejecting `pg_catalog`, `information_schema`, `pg_toast`), and queries `pg_catalog` tables/columns/primary keys filtered by user privileges.

## 3. LLM, Model Initialization & Connections
- **Providers (`config.py`, `agent/llm.py`):** `agentrouter` (`deepseek-v4.1-flash`, default), `gemini` (`gemini-3.1-flash-lite`), `groq` (`openai/gpt-oss-20b`), `mistral` (`mistral-small-latest` + `MISTRAL_ALTERNATE_API_KEY`), `openai` (`gpt-4o-mini`), `openai-compatible` (`LLM_BASE_URL` + `LLM_MODEL`).
- **Structured Output (`agent/llm.py -> invoke_structured()`, `invoke_on_route()`):** Instantiates `langchain_openai.ChatOpenAI(..., timeout=35, max_retries=0)`, binds `.with_structured_output(schema, method=LLM_STRUCTURED_METHOD)` (`"json_mode"` default), validates with Pydantic (`IntentResult`, `PlanResult`, `SqlResult`, `ResponseResult` with `extra="forbid"`), retries format once, and fails over down `LLM_FALLBACK_PROVIDERS` (`gemini`, `groq`, `mistral`).

## 4. FastAPI & Routing Mechanisms
- **FastAPI + React + CLI (`web/api.py`, `frontend/`, `agent/cli.py`):** Primary web workspace (React SPA served by FastAPI) and terminal CLI, with conditional LangGraph routing in `agent/routing.py` (`after_intent`, `after_inspect`, `after_clarify`, `after_planner`, `next_step`, `after_prepare_sandbox`, `after_generate_sql`, `after_static_check`, `after_sandbox`, `after_risk_gate`, `after_confirm`).
- **Web session layer (`web/api.py`, `web/session.py`, `db/import_files.py`):** `TrustedHostMiddleware`, `Workspaces` session manager, `run_in_threadpool` graph execution, dataset file import (`MAX_FILES`, `MAX_BYTES`), and HITL `Turn(text, decision: "approve" | "reject" | "cancel", interrupt_id)` endpoints.

## 5. Module-by-Module Code Breakdown
- `agent/graph.py`, `state.py`, `routing.py`, `schemas.py`, `prompts.py`, `llm.py`, `cli.py`, `agent/nodes/*.py` (12 nodes).
- `safety/sql_guard.py` & `postgres_guard.py`: SQLGlot AST parsing, risk classification, dialect validation.
- `db/`: `sandbox.py`, `executor.py`, `inspector.py`, `manager.py`, `demo.py`, `supabase.py`, `import_files.py`, `backends/sqlite_backend.py`, `backends/postgres_backend.py`.
- `frontend/`: React + Vite SPA (`Landing`, `Workspace`, `Conversation`, `Explorer`, `Upload`, `Intro`, `ThemeToggle`).
- `web/`: `api.py` (FastAPI routes), `session.py` (workspace session manager).

## 6. Agentic / LangGraph Architecture
- **State Schema (`AgentState` in `agent/state.py`):** 38 fields including `user_request`, `active_db`, `backend`, `intent`, `db_action`, `target_db`, `schema`, `live_schema`, `plan`, `step_index`, `current_sql`, `step_sql`, `sql_batches`, `sandbox_effects`, `warnings`, `attempts`, `last_error`, `sandbox_path`, `source_fingerprint`, `risk`, `approval`, `revision_rounds`, `model_calls`, `model_route`, `results`, `read_preview`, `changed_tables`, `final_message`, `status`, `revision_requires_approval`.
- **12 Nodes (`build_graph()`):** `intent_check` -> `inspect_env` -> `clarify` (`interrupt()`) -> `planner` -> `prepare_sandbox` -> `generate_sql` -> `static_check` -> `sandbox_run` -> `risk_gate` -> `confirm` (`interrupt()`) -> `execute_real` -> `respond`.
- **Control Flow:** Static `START -> intent_check`, `execute_real -> respond -> END`; conditional retries (`static_check` & `sandbox_run` -> `generate_sql` up to `MAX_SQL_ATTEMPTS=3`), HITL `confirm` -> `execute_real` (approved) or `planner`/`inspect_env`/`clarify` (rejected with feedback, up to `MAX_REVISION_ROUNDS=2`). `recursion_limit = 116`.

## 7. Sandbox Environment
- **Static AST Guard (`safety/sql_guard.py`, `postgres_guard.py`):** SQLGlot single-statement check (`<=100,000` chars), blocks `load_extension`/`readfile`/`writefile`/`eval`/`fts3_tokenizer`, verifies `statement_writes()` == `step["write_actions"]`, enforces `SAFE_FUNCTIONS` & `SAFE_TYPES` on PostgreSQL.
- **Execution Isolation:** SQLite clones DB via `sqlite3.Connection.backup(pages=128)` into `workspace/.sandbox/<uuid>.db` (`SANDBOX_TIMEOUT_SEC=5.0`), checks SHA-256 `source_fingerprint` for drift before `execute_real`, and saves a backup before writes. PostgreSQL executes reads in `readonly=True` transactions and rolls back write previews (`conn.rollback()`).

## 8. Python Libraries & Tech Stack Reference
| Library | Where Used | Role |
| :--- | :--- | :--- |
| `langgraph` | `agent/graph.py`, `nodes/clarify.py`, `confirm.py` | 12-node `StateGraph`, `InMemorySaver`, `interrupt()` HITL |
| `langchain-core` / `langchain-openai` / `openai` | `agent/llm.py` | `ChatOpenAI`, `.with_structured_output()`, error handling |
| `sqlglot` | `safety/sql_guard.py`, `postgres_guard.py` | SQL AST parsing, risk classification, target matching |
| `psycopg[binary]` | `db/supabase.py`, `postgres_backend.py` | PostgreSQL/Supabase connection & rollback previews |
| `fastapi` / `uvicorn` / `python-multipart` | `web/api.py`, `web/session.py` | REST API, workspace sessions, file uploads |
| `react` / `vite` / `lucide-react` | `frontend/src/*` | SPA UI, dual theme, explorer and chat |
| `pydantic` / `python-dotenv` | `agent/schemas.py`, `config.py` | Strict JSON schemas (`extra="forbid"`), `.env` loading |

---

# Project 3: Aaroh (`Job_MCP`)

## 1. End-to-End Architecture & Initialization Flow
1. **Entry Points:**
   - **Aaroh V2 (`aaroh/app.py -> create_app()`):** Initializes `AarohLedger`, `SqliteCheckpointSaver`, `AutoRunSupervisor`, attaches `CORSMiddleware` + `GZipMiddleware`, mounts legacy routes, and launches `autorun_background_loop()` in `lifespan()`.
   - **Legacy/Worker (`main.py`, `run_on_vm.sh`, `deploy/job-scout.service`):** SQLAlchemy SQLite init (`init_db()`), Jinja2 templates, `/static`, and background worker routes running via `uvicorn main:app --host 127.0.0.1 --port 8080` behind `nginx_job_mcp.conf` HTTPS reverse proxy.
   - **MCP Servers:** `mcp_server.py` (`FastMCP("AutoApply-MCP")`, 9 tools), `aaroh/mcp_servers/ats_mcp.py` (`aaroh-ats`), `shortlist_mcp.py` (`aaroh-shortlist`), `aaroh/mail_mcp.py` (Mail MCP).
2. **Execution Flow:** `execute_run()` (`aaroh/graph.py`) runs the 7-stage LangGraph `StateGraph(AarohState)` with `SqliteCheckpointSaver`. `autorun_background_loop()` (`aaroh/autorun.py`) ticks every 25s for scheduled discovery, `post_verifier.py` live URL checks, 6h walk-in crawls, and 6h (`interval_minutes = 360`) mail digests.

## 2. Data Preparation & Data Pipeline
- **ATS & Portal Discovery:** `aaroh/ats_adapters.py` (`Greenhouse`, `Lever`, `Lever EU`, `Ashby`), `python-jobspy`, DuckDuckGo/Tavily dorks.
- **Matching & Scoring (`aaroh/matching.py`, `modules/selection_scorer.py`):** Deterministic eligibility gating (`POLICY_VERSION = "aaroh-policy-v1"`, `MATCHER_VERSION = "aaroh-matcher-v2"`) with `_SIM_SYNONYMS` (GenAI/LLM/RAG/Agentic/LoRA/Fresher) and 4-factor scoring: Tech Stack Overlap (40%), Experience Fit (30%), Posting Freshness (15%), ATS Friction (15%).
- **Live URL Verification (`aaroh/post_verifier.py`):** Checks `200 <= status < 300` (rejects login redirects, marks `401`/`403`/`429`/`999`/`>=500` as `BLOCKED_OR_INVALID` + `active=0`, `404`/`410` and `CLOSED_PATTERNS` as `CLOSED`).

## 3. LLM, Model Initialization & Connections
- **Privacy-Gated Router (`aaroh/llm_router.py -> TaskModelRouter`):** Reads `config/llm-routing-plan.json`, strips `EXCLUDED_PAYLOAD_KEYS` (`raw_resume`, `resume_text`, `contacts`, `account_credentials`, `candidate_private_notes`, `application_history`) + `EMAIL_OR_PHONE_RE` (`PolicyViolationError`), validates Pydantic `QueryPlanOutput`, `ExtractedJobFields`, `ExplanationOutput`, and falls back to `local_query_templates()`, `local_extract_job_fields()`, and `local_explanation_template()`.
- **MCP Clients (`aaroh/mcp_clients/`):** `TavilyClient`, `FirecrawlFallbackClient`, `HunterReadOnlyClient`, `call_stdio_mcp_batch()`.

## 4. FastAPI & Routing Mechanisms
- **Aaroh V2 (`aaroh/app.py`):** `/healthz`, `/api/state`, `/profiles*`, `/runs*` (including SSE `/runs/{run_id}/events`), `/jobs*`, `/companies`, `/sources`, `/contacts`, `/telemetry`, `/aliases/review`, `/exports/shortlist.{xlsx,csv}`, `/migrations/workbook/{preview,commit}`.
- **Worker (`main.py`):** `/api/stats`, `/api/jobs*`, `/api/walkins*`, `/api/sessions*` (SSE), `/api/hr_outreach`, `/api/dom_logs/{job_id}`, `/api/apply_*`, `/api/send_hr_email/{outreach_id}`, `/api/upload_resume`.

## 5. Module-by-Module Code Breakdown
- `mcp_server.py`: 9 `@mcp.tool()` FastMCP endpoints.
- `aaroh/graph.py`: 7-stage `StateGraph(AarohState)` + `SqliteCheckpointSaver`.
- `aaroh/autorun.py` & `mail_mcp.py`: `AutoRunSupervisor`, 6h (`360`m) Gmail SMTP digest MCP.
- `aaroh/matching.py`, `ats_adapters.py`, `post_verifier.py`, `safety.py`, `storage.py`.
- `aaroh/agentic_applier.py` & `modules/live_dom_applier.py`: Playwright Chromium DOM prefill + Human Review Gate (`ALLOW_AUTO_SUBMIT=False`, `DRY_RUN=true`).

## 6. Agentic / LangGraph Architecture
- **State (`AarohState`):** `run_id`, `mode`, `cancelled`, `error`, `spec`, `profile`, `profile_version`, `queries`, `company_leads`, `raw_postings`, `normalized_postings`, `ranked_summary`, `contacts_found`, `providers_used`, `mcp_traces`, `degraded`, `notes`.
- **7 Nodes:** `scope` -> `research` -> `crawl_verify` -> `normalize` -> `rank` -> `contacts` -> `publish`.
- **Edges:** Conditional `_route_after_node(next_node)` jumps to `publish` if `cancelled` else advances sequentially `START -> scope -> ... -> publish -> END`.

## 7. Sandbox & Safety Environment
- **Apply Gate:** Playwright stamps `data-agent-id` attributes, fills fields, and pauses at Human Review Gate (`ALLOW_AUTO_SUBMIT=False`, `DRY_RUN=true`).
- **SSRF Guard (`aaroh/safety.py`):** `is_public_http_url()` + `safe_public_get(..., max_bytes=350_000)`.

## 8. Python Libraries & Tech Stack Reference
| Library | Where Used | Role |
| :--- | :--- | :--- |
| `langgraph` / `langchain-core` | `aaroh/graph.py` | 7-stage `StateGraph(AarohState)` + SQLite checkpoints |
| `fastmcp` / `mcp` | `mcp_server.py`, `aaroh/mcp_servers/*.py` | `AutoApply-MCP`, `aaroh-ats`, `aaroh-shortlist`, Mail MCP |
| `fastapi` / `uvicorn` / `sse-starlette` | `aaroh/app.py`, `main.py` | REST + SSE endpoints |
| `playwright` | `modules/live_dom_applier.py` | Chromium DOM automation & form prefill |
| `httpx` / `requests` / `python-jobspy` / `ddgs` | `aaroh/post_verifier.py`, `modules/job_scout.py` | HTTP verification & multi-portal discovery |
| `pydantic` / `sqlalchemy` / `pypdf` / `openpyxl` | `aaroh/models.py`, `db/database.py`, `resume.py` | Schemas, ORM, PDF/Excel parsing |

---

# Project 4: ArthaLens (`Stock_Researcher`)

## 1. End-to-End Architecture & Initialization Flow
1. **Boot (`artha-ai/backend/app/main.py`):** Sets `socket.setdefaulttimeout(15.0)`, configures `CORSMiddleware` (auto-allows `^https?://.*$` on Cloud Run `K_SERVICE`), mounts `/api` routers (`research_routes`, `document_routes`, `agent_routes`), and in `lifespan()` initializes `app.state.agent_health`, compiles `get_graph()`, and fails stale jobs (`jobs.fail_stale_jobs(...)`).

## 2. Data Preparation & Data Pipeline
- **FAISS Document RAG (`app/rag/chunker.py`, `retriever.py`, `embeddings.py`):**
  - `chunk_pages()` chunks PDFs (`pymupdf`) by `settings.chunk_size` / `chunk_overlap`, detects section headings via `_detect_section()`, generates `sha1[:16]` `chunk_id`s, and enforces `REQUIRED_METADATA = ("document_id", "page", "source")`.
  - `Retriever` builds `faiss.IndexFlatIP(384)` using `all-MiniLM-L6-v2` (`sentence-transformers`) saved to `index.faiss` + `meta.jsonl` under `threading.RLock()`, with `_keyword_search()` fallback.
- **Deterministic Financial Math (`app/tools/financial_tools.py`):** 11 `RATIO_FORMULAS` (`margin_pct`, `pe`, `pb`, `ps`, `debt_equity`, `roe`, `fcf_yield`, `ev_ebitda`, `ev_sales`, `dividend_yield`, `peg`) + `compute_growth()` + 900s TTL `_FT_CACHE`.

## 3. LLM, Model Initialization & Connections
- **Gateway (`app/config.py`, `app/llm.py`):** Single factory (ADR-2) with `FAST_ROLES = {"analyzer", "planner", "validator"}`. Default `model_provider = "groq"` (`openai/gpt-oss-120b`, fast `openai/gpt-oss-20b`), plus `vyce` (`deepseek-v4-flash`, synthesis `claude-sonnet-4-6`), `nvidia` (`nvidia/nemotron-3-super-120b-a12b`), `inception` (`mercury-3` / `mercury-2.5`), `mistral` (`open-mistral-nemo`), `gemini` (`gemini-flash-lite-latest` with `gemini_slot()` RPM pacing), `openrouter` (`nvidia/nemotron-3-super-120b-a12b:free`), and `cloudflare` (`@cf/meta/llama-3.1-8b-instruct-fast`).

## 4. FastAPI & Routing Mechanisms
- `GET /api/health`, `GET /api/agents`, `POST /api/documents`, `GET /api/documents`, `POST /api/research/chat`, `POST /api/research` (202), `GET /api/research/history`, `GET /api/research/{job_id}`, `GET /api/research/{job_id}/status`, `GET /api/research/{job_id}/report`, `POST /api/research/{job_id}/ask`, `GET /api/research/{job_id}/pdf-data`, `GET|HEAD /api/research/{job_id}/pdf`, `GET /api/research/{job_id}/charts/{chart_name}`.

## 5. Module-by-Module Code Breakdown
- `app/main.py`, `config.py`, `llm.py`, `agents/specialists.py` (`AGENT_REGISTRY`), `graph/workflow.py`, `graph/state.py`, `graph/nodes.py`, `rag/{chunker,retriever,embeddings}.py`, `tools/{financial,market,news,web,document,jobs}_tools.py`.

## 6. Agentic / LangGraph Architecture
- **State (`ResearchState`):** `claim_coverage`, `query`, `job_id`, `document_ids`, `mode`, `intent`, `entities`, `time_horizon`, `compare_mode`, `research_plan`, `selected_agents`, `agent_results`, `evidence`, `evidence_gaps`, `completed_agents`, `failed_agents`, `agent_statuses`, `errors`, `validation_results`, `conflicts`, `rejected_evidence`, `bull_case`, `bear_case`, `risks`, `what_could_change_view`, `synthesis`, `report`, `pdf_path`, `current_node`, `timestamps`.
- **10 Sequential Nodes (`STAGES`):** `analyze_query -> create_plan -> apply_routing_policy -> run_specialists -> collect_results -> validate_evidence -> challenge_thesis -> synthesize_report -> build_report -> generate_pdf -> END`.
- **11 Specialists (`AGENT_REGISTRY`):** `FinancialAgent`, `ValuationAgent`, `MarketAgent`, `NewsAgent`, `GrowthAgent`, `RiskAgent`, `WorkforceAgent`, `SocialAgent`, `DocumentAgent`, `IndustryAgent`, `ManagementAgent`.

## 7. Sandbox Environment
- No arbitrary code execution; LLMs only call deterministic Python math tools (`calculate_ratio`, `compute_growth`) and read-only retrieval tools.

## 8. Python Libraries & Tech Stack Reference
| Library | Where Used | Role |
| :--- | :--- | :--- |
| `langgraph` / `langchain*` | `app/graph/workflow.py`, `app/llm.py` | 10-stage `StateGraph` & multi-provider LLM abstractions |
| `faiss-cpu` / `sentence-transformers` / `pymupdf` | `app/rag/*.py`, `document_routes.py` | PDF parsing, `all-MiniLM-L6-v2` 384-d embeddings, `IndexFlatIP` |
| `yfinance` / `ddgs` / `httpx` | `app/tools/*.py` | Market data & web search |
| `weasyprint` / `fpdf2` / `jinja2` / `matplotlib` | `app/graph/nodes.py` | Charts & vector PDF generation |
| `fastapi` / `uvicorn` / `pydantic-settings` | `app/main.py`, `app/config.py` | Async API & env config |

---

# Project 5: Samvaad AI (`Samvaad_AI`)

## 1. End-to-End Architecture & Initialization Flow
1. **Backend Boot (`backend/main.py`):** Loads `.env`, creates `FastAPI(title="AI Guru Backend", version="1.0.0")`, attaches `CORSMiddleware`, mounts `memory_chat.router`, `generate.router`, and `tts.router`, and runs via `uvicorn` (`port=8000`, `timeout_keep_alive=65`, `limit_concurrency=250`).
2. **Runtime Request Flow (`backend/routers/generate.py`):**
   - `resolve_conversation_context(user_query, request.messages)` resolves multi-turn pronouns/follow-ups.
   - `detect_query_language()` + `evaluate_cognitive_query_intent(effective_query, groq_client)` classify `intent_category` (`greeting`, `harmful_dangerous`/`malicious_violence`, `chat_memory`, `secular_worldly`, `rag_scripture`, `live_web_search`, `spiritual_dilemma`, `scriptural_proof_request`).
   - Fast paths handle `greeting`, `harmful_declination` (`is_harmful_query()`), and `chat_memory`.
   - Spiritual queries run `rag_engine/query_perfection.py -> perfect_query()` (Groq `Qwen 3.8-27b` + deterministic `rag_engine/query_intent.py` + `concept_taxonomy.json`) -> `retrieve_scripture_candidates()` (`backend/services/scripture_context.py`) -> Cloud Run/AWS Qdrant RAG + reranker (with local 3-tier hybrid fallback) -> `LiveSatsangCrew` or Oracle/Groq SSE stream.

## 2. Data Preparation, Embedding, Reranking & RAG Pipeline
- **YouTube ASR-to-Q&A Pipeline:**
  1. `Youtube_Data_Generation/youtube_channel_agent.py` & `extract_vtt_fast.py` fetch channel videos and download Hindi `.vtt` captions (`["hi", "hi-IN", "en"]`) concurrently via `ThreadPoolExecutor` + `YouTubeTranscriptApi` (`0.8..1.8`s pacing).
  2. `backend/agents/crewai_qa_curator.py -> CrewAIDatasetCurationSystem` runs 4 sequential CrewAI agents (`segmenter` -> `question_refiner` -> `discourse_extractor` -> `critic`) to produce 50,000+ SFT pairs exported to `export_gcp_finetuning/` (`vertex_ai_gemma_train.jsonl`).
- **Dual Vector RAG + Cross-Encoder Reranking:**
  - **Cloud Run RAG Microservice (`gcp_rag_service/app.py`):**
    - Vector DB: Embedded local `QdrantClient(path=QDRANT_PATH)`.
    - **Embedding Model:** `fastembed.TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")` (`EMBED_MODEL`).
    - **Reranker Model:** `flashrank.Ranker()` (FlashRank Cross-Encoder).
    - **Thresholds:** `RERANK_FLOOR = 0.20`, `VECTOR_FLOOR = 0.45`.
  - **AWS SOTA RAG Gateway (`rag_scriptures/aws_rag_gateway.py`):**
    - Vector DB: `QdrantClient(url="http://127.0.0.1:6333")` on NVMe SSD.
    - **Embedding Model:** `fastembed.TextEmbedding("intfloat/multilingual-e5-large")` (`1024-d`).
    - **Reranker Model:** `fastembed.rerank.cross_encoder.TextCrossEncoder` (`RERANKER_MODEL`, default `"BAAI/bge-reranker-base"`, with `flashrank.Ranker` fallback).
    - **Thresholds:** `RERANK_FLOOR = 0.25`, `VECTOR_FLOOR = 0.55`.
  - **Local 3-Tier Hybrid Fallback (`rag_scriptures/code/retrieve_hybrid.py`):**
    - **Tier 1 (Exact Citation):** `parse_verse_citation_v4()` O(1) lookup with out-of-range gating and Ramcharitmanas `(kand, verse_start, verse_end)` disambiguation.
    - **Tier 1.5 (Alias):** O(1) lookup over `exact_reference_keys`.
    - **Tier 2 (Semantic IDF Scorer):** Weighted multi-field scorer (`FIELD_WEIGHTS`: `exact_keys=6.0`, `original_text=5.0`, `reference=4.0`, `explicit_topics=3.5`, `interpretive_themes=3.0`, `user_situations=3.0`, `hindi=2.5`, `english=2.0`; `THRESHOLD = 2.5`).
  - **Grounding Cache (`backend/services/scripture_context.py`):** `_GROUNDING_CACHE` (TTL `3600`s, max `500` entries, `rerank_floor = 0.25`).

## 3. LLM, Model Initialization & Connections
- **Fine-Tuned Model (`llm/finetune/train_gemma4.py`, `MODEL_CARD.md`):**
  - Base: `unsloth/gemma-4-e4b-it-bnb-4bit` (**Google Gemma 4 E4B-IT**, `load_in_4bit=True`, `max_seq_length=4096`).
  - LoRA: `r=16`, `lora_alpha=16`, `lora_dropout=0`, `bias="none"`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`, `use_gradient_checkpointing="unsloth"`, `random_state=3407`.
  - SFT: `trl.SFTTrainer` (`per_device_train_batch_size=2`, `gradient_accumulation_steps=4`, `warmup_ratio=0.05`, `num_train_epochs=2`, `learning_rate=2e-4`, `optim="adamw_8bit"`, `lr_scheduler_type="cosine"`).
  - Export: Merged `bfloat16` safetensors -> `llama.cpp` `Q8_0` GGUF (`ai-guru-v10-4-Q8_0.gguf`, 7.48 GB; `AnujKeshari108/ai-guru-samvaad-v10-4-GGUF`).
  - Serving hyperparameters: `temperature=0.32`, `repeat_penalty=1.15`, `repeat_last_n=256`, `top_p=0.92`, `top_k=40`, `max_tokens=400`.
- **CrewAI LLM Factory (`backend/agents/llm_factory.py -> get_crewai_llm()`):**
  - Priority: Groq (`openai/qwen/qwen3.8-27b` at `https://api.groq.com/openai/v1` with rotating `GROQ_API_KEY`s via `key_index`), Gemini (`gemini/gemini-1.5-flash`), Anthropic, OpenAI. Default `temperature=0.3`, `max_tokens=500`.
- **Oracle / GCP VM Serving & Proxy Failover (`oracle_vm/setup_gcp_server.sh`, `oracle_vm/apply_oracle_speedup.sh`, `gcp_oracle_proxy/server.mjs`):**
  - **Cloud Run HTTPS Proxy (`gcp_oracle_proxy/server.mjs` -> `samvaad-oracle-proxy-923160450523.us-central1.run.app`):** Node.js HTTP reverse proxy with sticky health tracking (`HEALTH_PROBE_TIMEOUT_MS=2000`, `HEALTH_TTL_MS=25000`, `DEAD_COOLDOWN_MS=30000`, `UPSTREAM_TIMEOUT_MS=90000`).
  - **Primary VM (`UPSTREAM_URL = http://104.155.173.248:8080` — GCP Compute Engine Intel Xeon CPU VM, `setup_gcp_server.sh`):** Compiles `llama.cpp` with `-DGGML_NATIVE=ON` (AVX2/FMA) and runs `ai-guru.service` on port `8080` serving **`ai-guru-v10-4-Q8_0.gguf`** with `--ctx-size 2048 --parallel 1 --threads-http 2 -fa on -ctk q8_0 -ctv q8_0 -t 4 -tb 4 -b 512 -ub 512 --load-mode mmap+mlock` (also supports 4-bit `ai-guru-v10-4-Q4_K_M.gguf` for lower-RAM CPU deployments).
  - **Fallback VM (`UPSTREAM_FALLBACK_URLS = http://80.225.230.194:7860,http://80.225.230.194:8080` — Oracle Cloud ARM Ampere A1, 4 OCPU / 24 GB RAM Neoverse-N1, `apply_oracle_speedup.sh`):** Runs `ai-guru.service` on port `7860` serving **`ai-guru-v10-4-Q8_0.gguf`** with `--ctx-size 2048 --flash-attn --ctk q8_0 --ctv q8_0 --mlock -t 4 -b 512 -ub 512`.
  - **Backend Fallback Client (`llm/memory/hf_client.py`):** `ORACLE_GURU_URL_FALLBACK = "https://samvaad-oracle-proxy-923160450523.us-central1.run.app"`.

## 4. FastAPI & Routing Mechanisms
- **Backend (`backend/main.py` & `routers/*.py`):** `GET /`, `POST /api/generate`, `POST /api/generate/stream` (SSE), `POST /api/crew/generate`, `POST /api/chat/session/{start,end}`, `POST /api/chat/message`, `GET /api/chat/sessions`, `GET /api/chat/session/{session_id}`, `GET /api/chat/memory/profile`, `POST /api/tts/generate`, `GET /api/tts/status`.
- **RAG Microservices:** `GET /health`, `POST /rag/search`, `POST /rerank` (`gcp_rag_service/app.py`, `rag_scriptures/aws_rag_gateway.py`).

## 5. Module-by-Module Code Breakdown
- `backend/routers/generate.py`: Cognitive intent classification, fast paths, RAG + CrewAI/LLM streaming.
- `backend/agents/live_satsang_crew.py` & `crewai_qa_curator.py`: Both 4-agent CrewAI pipelines.
- `backend/agents/tools/scripture_tool.py` & `web_search_tool.py`: `ScriptureSearchTool` & `DharmicWebSearchTool`.
- `backend/services/scripture_context.py` & `dharmic_search.py`: Cloud/AWS RAG client, `_GROUNDING_CACHE`, `EKADASHI_CALENDAR_DATA` (2025–2027) + DuckDuckGo search.
- `rag_engine/query_perfection.py` & `query_intent.py`: Hinglish-to-Devanagari distillation & deterministic `VerseIntent` / `ScriptureRoute`.
- `gcp_rag_service/app.py` & `rag_scriptures/aws_rag_gateway.py`: FastEmbed + Qdrant + FlashRank/BGE reranker services.
- `llm/finetune/train_gemma4.py` & `Youtube_Data_Generation/extract_vtt_fast.py`: Fine-tuning & transcript extraction.

## 6. Agentic / CrewAI Architecture
- **`LiveSatsangCrew` (`backend/agents/live_satsang_crew.py`):** `Process.sequential`, `allow_delegation=False`, rotating `_crew_call_offset` (`+4 % 100`), pre-retrieves top-2 verses via `ScriptureSearchTool._run()`:
  1. `intent_analyst` (`max_tokens=220`, `max_iter=1`)
  2. `scripture_scholar` (`max_tokens=320`, `max_iter=1`)
  3. `guru_agent` (`max_tokens=500`, `max_iter=1`)
  4. `auditor_agent` (`max_tokens=480`, `max_iter=1`)
- **`CrewAIDatasetCurationSystem` (`backend/agents/crewai_qa_curator.py`):** `segmenter` -> `question_refiner` -> `discourse_extractor` -> `critic`.

## 7. Sandbox & Guardrails Environment
- `is_harmful_query()` blocks violence/weapons queries.
- `DharmicWebSearchTool` (`backend/agents/tools/web_search_tool.py`) blocks `WORLDLY_PATTERNS` (sports, stocks, politics, coding) and permits only `LIVE_DHARMIC_PATTERNS` (Ekadashi, Grahan/Sutak, Panchang, festival dates, Vrindavan temple darshan).

## 8. Python Libraries & Tech Stack Reference
| Library | Where Used | Role |
| :--- | :--- | :--- |
| `crewai` | `backend/agents/*.py` | `Agent`, `Task`, `Crew`, `Process.sequential`, `BaseTool` |
| `qdrant-client` / `fastembed` / `flashrank` | `gcp_rag_service/app.py`, `aws_rag_gateway.py` | Qdrant vector search, `paraphrase-multilingual-MiniLM-L12-v2` / `intfloat/multilingual-e5-large`, FlashRank & `BAAI/bge-reranker-base` |
| `unsloth` / `trl` / `transformers` / `peft` | `llm/finetune/train_gemma4.py` | 4-bit QLoRA SFT on `unsloth/gemma-4-e4b-it-bnb-4bit` |
| `fastapi` / `uvicorn` | `backend/main.py`, `gcp_rag_service/app.py` | APIs & SSE streaming |
| `youtube-transcript-api` / `yt-dlp` / `openai-whisper` | `Youtube_Data_Generation/*.py` | Caption & audio extraction |
| `sqlalchemy` / `aiosqlite` / `requests` | `backend/routers/memory_chat.py`, `scripture_context.py` | Session memory & RAG HTTP calls |

---

# Project 6: Patra Drishti AI (`Plant_Disease`)

## 1. End-to-End Architecture & Initialization Flow
1. **Boot (`app.py`, `packages.txt`):** Configures Streamlit wide layout, installs `libgl1` and `libglib2.0-0` for OpenCV on Streamlit Cloud, and caches `YOLO("weights/best.pt")` via `@st.cache_resource -> load_yolo_model()`.
2. **Execution Flow:** Leaf upload or sample selection (`assets/samples/`, 20 images) -> `YOLO.predict(conf=0.25, iou=0.45)` across 27 PlantDoc classes (`CLASS_MAPPING` `0..26`) -> Pillow bounding-box overlay -> NVIDIA NIM `meta/llama-3.2-11b-vision-instruct` (`openai.OpenAI`, 2.0s timeout, with deterministic clinical pathology fallback).

## 2. Data Preparation & Data Pipeline
- Trained on PlantDoc 27-class dataset (`args.yaml`: `model: yolo11s.pt`, `epochs: 60`, `patience: 15`, `batch: 16`, `imgsz: 640`, `optimizer: AdamW`, `cos_lr: true`, `close_mosaic: 10`, `amp: true`).

## 3. LLM, Model Initialization & Connections
- **Detector:** `ultralytics.YOLO("weights/best.pt")` (CPU-only PyTorch wheels).
- **VLM:** `NVIDIA_MODEL = "meta/llama-3.2-11b-vision-instruct"` via `openai.OpenAI` (`NVIDIA_API_KEY` env var) with 2.0s timeout and built-in clinical fallback dictionary.

## 4. FastAPI & Routing Mechanisms
- Single-process Streamlit app (`app.py`), no FastAPI server.

## 5. Module-by-Module Code Breakdown
- `app.py` (UI, YOLO inference, Pillow annotation, NVIDIA NIM streaming, evaluation curves), `weights/best.pt`, `args.yaml`, `results.csv`, `assets/`.

## 6. Agentic / LangGraph Architecture
- Not applicable (two-stage CV + VLM pipeline).

## 7. Sandbox Environment
- Not applicable (bounded image inference + VLM API).

## 8. Python Libraries & Tech Stack Reference
| Library | Where Used | Role |
| :--- | :--- | :--- |
| `ultralytics` / `torch` / `torchvision` | `app.py` | YOLOv11s 27-class leaf lesion detection (CPU) |
| `openai` | `app.py` | NVIDIA NIM `meta/llama-3.2-11b-vision-instruct` |
| `streamlit` / `pillow` / `opencv-python-headless` | `app.py` | Web UI, image decoding, bounding boxes |
| `pandas` / `requests` | `app.py` | Epoch metrics & HTTP calls |

---

# Project 7: Credit Card Default Prediction (`Machine learning Project`)

## 1. End-to-End Architecture & Initialization Flow
1. **Offline Training (`train.py`):** Loads `data/UCI_Credit_Card.csv` (30,000 rows), applies `src/preprocess.py` (`clean()`, `build_features()`), runs stratified 80/20 split (`RANDOM_STATE=42`), fits `StandardScaler` on `X_train` for `Logistic Regression` & `KNN`, tunes 7 classifiers via `GridSearchCV` (3-fold `StratifiedKFold`), and serializes `.joblib` artifacts + `metrics.json` + `eval_data.joblib` to `models/`.
2. **Streamlit UI (`app.py`, `runtime.txt`):** Pins `python-3.12` on Streamlit Community Cloud and loads saved `.joblib` models (zero runtime training) for **Dataset Overview** and **Make a Prediction** (23-field form + 7-model probability gauge).

## 2. Data Preparation & Data Pipeline (`src/preprocess.py`)
- **23 Raw Features (`RAW_FEATURES`):** `DEMO_COLS` (`LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`), `PAY_COLS` (`PAY_0`, `PAY_2..6`), `BILL_COLS` (`BILL_AMT1..6`), `PAYAMT_COLS` (`PAY_AMT1..6`). Target: `default.payment.next.month`.
- **6 Engineered Features (`ENGINEERED_FEATURES`, 29 total inputs):** `credit_utilization` (`BILL_AMT1 / LIMIT_BAL`), `avg_utilization_6m`, `late_months`, `max_delay_months`, `payment_to_bill_ratio` (`PAY_AMT1 / BILL_AMT1`), `bill_trend_6m` (`BILL_AMT1 - BILL_AMT6`).

## 3. LLM, Model Initialization & Connections
- No LLM; 7 `scikit-learn` / `xgboost` models in `train.py -> MODEL_SPECS`: `LogisticRegression` (`C: [0.1, 1.0, 10.0]`), `KNeighborsClassifier` (`n_neighbors: [15, 25, 35]`), `DecisionTreeClassifier` (`max_depth: [4, 6, 8]`), `RandomForestClassifier` (`n_estimators=100, max_depth: [8, 12]`), `GradientBoostingClassifier` (`n_estimators=100, learning_rate: [0.05, 0.1]`), `XGBClassifier` (`n_estimators=200, tree_method="hist", max_depth: [4, 6], learning_rate: [0.05, 0.1]`), `AdaBoostClassifier` (`n_estimators: [100, 200]`).

## 4. FastAPI & Routing Mechanisms
- Single-process Streamlit app (`app.py`), no FastAPI server.

## 5. Module-by-Module Code Breakdown
- `src/preprocess.py` (shared cleaning/feature engineering), `train.py` (GridSearchCV training), `app.py` (Streamlit UI + Plotly charts), `tests/test_app_ui.py`.

## 6. Agentic / LangGraph Architecture
- Not applicable (tabular supervised ML pipeline).

## 7. Sandbox Environment
- Not applicable.

## 8. Python Libraries & Tech Stack Reference
| Library | Where Used | Role |
| :--- | :--- | :--- |
| `scikit-learn` / `xgboost` | `train.py` | 7 classifiers, `StandardScaler`, `GridSearchCV`, `StratifiedKFold` |
| `pandas` / `numpy` / `joblib` | `src/preprocess.py`, `train.py`, `app.py` | Feature engineering & `.joblib` serialization |
| `streamlit` / `plotly` / `matplotlib` | `app.py` | Dark UI, gauges, interactive distributions |
