# DB Agent

DB Agent is a Streamlit chat app for SQLite and Supabase PostgreSQL. Describe a task in plain English, explore tables and query results, and review destructive changes before they run.

## Deploy on Streamlit Community Cloud

1. From [share.streamlit.io](https://share.streamlit.io), create an app with repository `Cdbrain108/quarry-db`, branch `main`, and main file path `app.py`. The branch on GitHub must contain `app.py` and `requirements.txt`.
2. In **Advanced settings**, select **Python 3.12** and deploy. With no secrets, the SQLite sample database and sales report work immediately.
3. To connect a model and Supabase, set **App settings → Sharing** to **Only specific people can view this app** before adding live credentials. Viewers share the configured database access and model quota. In **App settings → Secrets**, paste the following as top-level TOML keys, substituting your own values:

   ```toml
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "your-gemini-api-key"

   # Optional Groq fallback (enable both lines together).
   # LLM_FALLBACK_PROVIDERS = "groq"
   # GROQ_API_KEY = "your-groq-api-key"

   # Optional Supabase connection (enable all three lines together).
   # DATABASE_URL = "postgresql://<role>.<project-ref>:<encoded-password>@<session-pooler-host>:5432/postgres?sslmode=require"
   # DB_SCHEMA = "agent_data"
   # DB_MODE = "readwrite"
   ```

4. Reboot the app from its menu. Verify **Load sample database → Run sample sales report**, then send a chat request. If you enabled Supabase, select **Supabase (cloud)** and check the access badge and tables. See [Supabase setup](SUPABASE_SETUP.md) for the correct pooler and grants.

Streamlit's local filesystem is ephemeral. SQLite files, backups, and chat history can disappear when the app restarts or redeploys. Use Supabase for persistent data. Keep `.env` and `.streamlit/secrets.toml` out of Git.

## Run locally

Python 3.12 is recommended. In PowerShell, from this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://localhost:8501). **Load sample database** creates `retail_demo` with products, customers, and orders. **Run sample sales report** runs a built-in query without a model key. Open **Tables**, **Data**, and **Last SQL** to inspect the schema, preview rows, and see the exact query.

For the terminal interface, run `.\.venv\Scripts\python.exe -m agent.cli`.

### Connect Supabase

SQLite is selected by default. Add `DATABASE_URL`, `DB_SCHEMA=agent_data`, and `DB_MODE=readwrite` to your local `.env` or Streamlit deployment secrets. Use `DB_MODE=read` for browsing and queries. Restart Streamlit and choose **Supabase (cloud)** under **Data source**. See [Supabase setup](SUPABASE_SETUP.md) for connection details and role requirements.

Supabase exposes the `agent_data` schema as `supabase:agent_data`. Run queries and manage supported tables, views, and indexes there. Creating and dropping database files remains a SQLite operation. The source stays locked while the agent runs or waits for input. Switching sources starts a fresh chat.

### Connect a chat model

For a new setup, copy `.env.example` to `.env`. Fill in the credentials for the provider and restart the server. Existing environment variables take precedence over `.env`.

| Provider | Settings |
| --- | --- |
| AgentRouter (default) | `LLM_PROVIDER=agentrouter`, `LLM_MODEL=deepseek-v4.1-flash`, `AGENTROUTER_API_KEY` |
| Gemini | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`. Default model `gemini-3.1-flash-lite` |
| Groq | `LLM_PROVIDER=groq`, `GROQ_API_KEY`. Default model `openai/gpt-oss-20b` |
| Mistral | `LLM_PROVIDER=mistral`, `MISTRAL_API_KEY`. Default model `mistral-small-latest` |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`. Default model `gpt-4o-mini` |
| OpenAI-compatible endpoint | `LLM_PROVIDER=openai-compatible`, `LLM_MODEL`, `LLM_BASE_URL`, `OPENAI_API_KEY` (the endpoint's token) |

`LLM_MODEL` can be left blank to use the selected provider's default. Gemini, Groq, and Mistral use their built-in endpoints. To switch providers, update `LLM_PROVIDER`, clear any previous model override, and restart Streamlit.

`LLM_FALLBACK_PROVIDERS=groq,mistral` tries those providers in order if the primary fails. A configured `MISTRAL_ALTERNATE_API_KEY` follows the primary Mistral key. Each fallback uses its own provider's model and key. A turn continues on the first working route, and the next turn starts with `LLM_PROVIDER` again. Fallbacks receive the same model input as the primary. The **Last run activity** shows which route succeeded.

`LLM_STRUCTURED_METHOD` defaults to `json_mode`. Use `json_schema` or `function_calling` if your endpoint supports that method. Set `LLM_USE_RESPONSES=true` for models that require the Responses API. The provider must accept requests from this application; a credential working in another client does not guarantee the same access here.

### Try a conversation

1. Say “Create a database named school,” then “Create a table with a name and roll number.” The agent can ask for the table name.
2. Say “Add five realistic students with roll numbers from 101 through 105,” then “Show students sorted by name.”
3. Say “Delete students whose roll number is above 102.” Review the exact SQL and sandbox row count. Try **Reject** with “Only above 104,” then inspect the revised preview before approving.

## How execution works

- LangGraph resolves a single target database and plans the work in steps. Missing details and approvals pause the conversation until you respond.
- Generated SQL must pass an allowlist for the active dialect. SQLite runs it against a disposable copy. Supabase runs read previews in read-only transactions and write previews in transactions that roll back. Later steps see earlier verified changes. A failed draft can be repaired up to three attempts per step.
- If a write preview is still current, the app saves a pre-write backup and applies the SQL in one transaction. Destructive operations require approval. The approval card identifies the target database and shows the sandbox effects, including rows removed by `DROP TABLE` and any cascading changes. If you ask to remove several databases, the agent lists the available databases and asks you to choose one. It then asks for approval before backing up that database and moving it to `.trash`.
- Managed SQLite files are in `workspace/` by default. To use an existing database, put a closed `.db` file with a lowercase name such as `sales_2026.db` in that folder, or change `WORKSPACE_DIR`. Backups are in `workspace/.backups/` (latest 20). To recover manually, close connections to the live database and copy a verified backup to the workspace under a distinct `.db` name.

- For Supabase, the approval card shows the exact SQL and measured effects. Execution rolls back if the schema or measured write effects diverge from the preview. Supabase recovery relies on the project's backup plan. Rollback previews can advance sequences, and another writer can change which rows match without changing the count.

The sandbox checks syntax, schema compatibility, constraints, execution time, and measured effects. It cannot prove the SQL answers the request you intended. A configured remote model receives the chat request, relevant schema, generated SQL, and execution summaries. Chat checkpoints are in memory, and connected browser sessions share the configured sources. Close external connections before moving a SQLite database file to trash.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The suite runs without an API key or a live Supabase connection. It covers both backends, statement guards, rollbacks, backups, approval, and Streamlit reruns.
