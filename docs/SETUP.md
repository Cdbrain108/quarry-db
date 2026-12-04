# Quarry DB setup

## Deploy on Streamlit Community Cloud

1. From [share.streamlit.io](https://share.streamlit.io), create an app with repository `Cdbrain108/quarry-db`, branch `main`, and main file path `app.py`.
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

4. Reboot the app from its menu. Verify **Load sample database → Run sample sales report**, then send a chat request. If you enabled Supabase, select **Supabase (cloud)** and check the access badge and tables. See [Supabase setup](SUPABASE_SETUP.md) for the pooler and grants.

Streamlit Community Cloud’s local filesystem is ephemeral. SQLite files, backups, and chat history can disappear when the app restarts or redeploys. Use Supabase for persistent data. Keep `.env` and `.streamlit/secrets.toml` out of Git.

## Run locally

With Python 3.12, run the following in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://localhost:8501). **Load sample database** creates `retail_demo` with products, customers, and orders. **Run sample sales report** runs a built-in query without a model key. For the terminal interface, run `.\.venv\Scripts\python.exe -m agent.cli`.

SQLite files are in `workspace/` by default. To use an existing database, place a closed `.db` file with a lowercase name such as `sales_2026.db` there, or set `WORKSPACE_DIR`. The app keeps up to 20 backups in `workspace/.backups/`. To restore a backup manually, close database connections and copy a verified backup into the workspace under a distinct `.db` name.

### Connect Supabase

Add `DATABASE_URL`, `DB_SCHEMA=agent_data`, and `DB_MODE=readwrite` to `.env` locally or Streamlit Secrets when hosted. Use `DB_MODE=read` for browsing and queries. Restart the app and choose **Supabase (cloud)** under **Data source**. See [Supabase setup](SUPABASE_SETUP.md) for connection details, role requirements, and how write previews work.

### Connect a chat model

For local use, copy `.env.example` to `.env`. Fill in the credentials for the provider and restart the server. Existing environment variables take precedence over `.env`.

| Provider | Settings |
| --- | --- |
| AgentRouter (default) | `LLM_PROVIDER=agentrouter`, `AGENTROUTER_API_KEY`. Default model `deepseek-v4.1-flash` |
| Gemini | `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`. Default model `gemini-3.1-flash-lite` |
| Groq | `LLM_PROVIDER=groq`, `GROQ_API_KEY`. Default model `openai/gpt-oss-20b` |
| Mistral | `LLM_PROVIDER=mistral`, `MISTRAL_API_KEY`. Default model `mistral-small-latest` |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY`. Default model `gpt-4o-mini` |
| OpenAI-compatible endpoint | `LLM_PROVIDER=openai-compatible`, `LLM_MODEL`, `LLM_BASE_URL`, `OPENAI_API_KEY` (the endpoint’s token) |

Leave `LLM_MODEL` blank to use the provider’s default. When switching providers, update `LLM_PROVIDER`, clear any previous model override, and restart the app.

`LLM_FALLBACK_PROVIDERS=groq,mistral` tries those providers in order if the primary fails. A configured `MISTRAL_ALTERNATE_API_KEY` follows the primary Mistral key. Each fallback uses its own model and key. It receives the same input as the primary: the chat request, relevant schema, generated SQL, and execution summaries. **Last run activity** shows which route succeeded.

`LLM_STRUCTURED_METHOD` defaults to `json_mode`. Use `json_schema` or `function_calling` if your endpoint supports it. Set `LLM_USE_RESPONSES=true` for models that require the Responses API.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The tests use a scripted model and do not require an API key or a live Supabase connection.
