# Quarry DB setup

## Run the React workspace locally

Use Python 3.12 and Node.js 20.19+ or 22.12+ (LTS recommended). From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn web.api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Choose **Try sample data** to load `retail_demo` and run the sales report without a model key. Use **Open workspace** to start with your own databases or files. FastAPI serves the built React app and its API from the same port.

### Development with Vite

Leave FastAPI running on port `8000`, then run `npm.cmd --prefix frontend run dev` in a second terminal. Open [http://127.0.0.1:5173](http://127.0.0.1:5173). Vite hot-reloads UI changes and proxies `/api` requests to FastAPI. Start Uvicorn with `--reload` if you also want backend reloads. On macOS/Linux, use `npm` instead of `npm.cmd` and `.venv/bin/python` instead of the Windows Python path.

### Local databases and file imports

- SQLite needs no configuration. Put an existing SQLite `.db` file with a lowercase name such as `sales_2026.db` in `workspace/`, or set `WORKSPACE_DIR` and restart. Chat and approval state are held in memory per browser session; SQLite files survive backend restarts.
- Use **Import files** or the paperclip to import up to eight files, 15 MiB combined. CSV and TSV must use UTF-8 and a header row. Each nonempty Excel `.xlsx` sheet uses its first populated row as headers and imports cached cell values. JSON must be a nonempty array of objects with scalar values; flatten nested objects and arrays first.
- Each batch creates and selects a separate SQLite database, even if the current source is Supabase. File or sheet names become table names, and headers become column names. Names are normalized and duplicates are numbered. The batch can contain up to 30 tables and 100,000 rows, with up to 150 columns per table. If a file fails validation, no database is created.
- The app keeps up to 20 pre-write SQLite backups in `workspace/.backups/`. To restore a backup manually, close database connections and copy a verified backup into the workspace under a distinct `.db` name.

### Connect Supabase

Set `DATABASE_URL` to the IPv4 Session pooler connection string (port `5432` with `sslmode=require`), `DB_SCHEMA=agent_data`, and `DB_MODE=readwrite` in the backend `.env`. Use `DB_MODE=read` for browsing and queries only. Restart FastAPI and choose **Supabase (cloud)** under **Data source**. See [Supabase setup](SUPABASE_SETUP.md) for role requirements and write previews.

### Connect a chat model

If `.env` does not exist, copy `.env.example` to `.env`. Add `GEMINI_API_KEY` and optionally `GROQ_API_KEY`, then restart FastAPI. The example uses Gemini first and Groq as the fallback. Keep model keys and database credentials in `.env` on the backend. Existing environment variables take precedence over `.env`.

| Provider | Settings |
| --- | --- |
| Gemini | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`. Default model `gemini-3.5-flash-lite` |
| Groq | `LLM_PROVIDER=groq`, `GROQ_API_KEY`. Default model `qwen/qwen3.8-27b` |
| Inception | `LLM_PROVIDER=inception`, `INCEPTION_API_KEY`. Default model `mercury-3` |
| AgentRouter | `LLM_PROVIDER=agentrouter`, `AGENTROUTER_API_KEY`. Default model `deepseek-v4.1-flash` |
| Mistral | `LLM_PROVIDER=mistral`, `MISTRAL_API_KEY`. Default model `mistral-small-latest` |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`. Default model `gpt-4o-mini` |
| OpenAI-compatible endpoint | `LLM_PROVIDER=openai-compatible`, `LLM_MODEL`, `LLM_BASE_URL`, `OPENAI_API_KEY` (the endpoint’s token) |

Leave `LLM_MODEL` blank to use the provider’s default. `LLM_FALLBACK_PROVIDERS=groq,mistral` tries those providers in order if the primary fails. Each fallback receives the same input as the primary: the request, relevant schema, generated SQL, and execution summaries. **Last run activity** shows the route that succeeded. `LLM_STRUCTURED_METHOD` defaults to `json_mode`; other supported modes are `json_schema` and `function_calling`. Set `LLM_USE_RESPONSES=true` if the endpoint requires the Responses API.

Planning and multi-step SQL use a reasoning model when a configured route has credentials and a supported model. The automatic choices are Mercury 3 on Inception, GPT-OSS 120B on Groq, Gemini 4 Hydrogen on Gemini, and GPT-5 mini on OpenAI. Quarry requests low effort for ordinary plans and multi-step SQL generation. It requests medium effort for federated or contextual planning, planning after value inspection, and SQL repairs. Straightforward row counts run directly. Mercury 3 uses instant mode on the standard route.

Set `LLM_REASONING_PROVIDER` and `LLM_REASONING_MODEL` to prefer a particular compatible model. The selected provider receives the request and schema used by that stage. Set `LLM_REASONING_PROVIDER=off` to disable the reasoning route. `LLM_REASONING_TIMEOUT_SEC` defaults to five seconds and is shortened when the turn is low on time. A failed reasoning call can fall back to the standard route within the call and time budgets. **Last run activity** shows the model and requested effort for reasoning attempts.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The tests use a scripted model and do not require an API key or a live Supabase connection.

### Live query accuracy

Run the configured model against six questions on synthetic shipment data. Each trial starts with a fresh temporary SQLite workspace. The evaluator compares returned rows with independently executed reference SQL, checks row order for rankings, and verifies that an ambiguous business metric prompts for its two documented definitions.

```powershell
.\.venv\Scripts\python.exe -m evals.query_accuracy
```

Each line reports one trial. The summary counts incorrect answers marked complete under `wrong_done` and includes failures and unexpected interruptions in the accuracy denominator. The command exits with a nonzero status if any case misses its expected outcome. Use `--case heaviest` to rerun one question or `--runs 3` to measure repeatability. This command sends synthetic questions and database context to your configured providers and uses their normal API quotas.
