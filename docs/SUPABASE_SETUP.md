# Supabase connection details

Quarry DB can use this Supabase PostgreSQL source alongside its default SQLite workspace.

## Set up the database connection

1. Create the schema in Supabase's SQL Editor: `CREATE SCHEMA IF NOT EXISTS agent_data;`.
2. Use a dedicated login scoped to `agent_data`. Grant `USAGE` and the table privileges the app needs. For full read/write mode, also grant `CREATE` on the schema. The role must own tables it needs to alter or drop.
3. In your Supabase project, open **Connect** and copy the **Session pooler** URI. It uses IPv4 and port `5432`, which works on Streamlit Community Cloud without access to the direct IPv6 endpoint. Keep `sslmode=require` in the URI.
4. Set `DATABASE_URL` to the URI, `DB_SCHEMA=agent_data`, and `DB_MODE=readwrite`. Use `.env` locally and top-level [Streamlit Secrets](SETUP.md#deploy-on-streamlit-community-cloud) when hosted. Set `DB_MODE=read` to restrict the app to browsing and queries.

The URI has this form:

```
postgresql://<role>.<project-ref>:<encoded-password>@<session-pooler-host>:5432/postgres?sslmode=require
```

Keep the `.<project-ref>` suffix on the login so the pooler can identify your project. Percent-encode special characters in the password once: for example, `@` → `%40`, `%` → `%25`, and space → `%20`.

## Verifying the connection

`db/supabase.py` checks the URL format, opens a short-lived transaction, confirms
SSL, restricts `search_path` to `agent_data`, counts tables, and tests the
`USAGE`, `CREATE`, and `INSERT/UPDATE/DELETE` privileges for the current role.
Passwords are masked as `***` in every message it prints.

```powershell
# Check using DATABASE_URL / DB_SCHEMA / DB_MODE from .env
.\.venv\Scripts\python.exe -m db.supabase

# Override for a single check
.\.venv\Scripts\python.exe -m db.supabase --mode read --schema agent_data
```

Exit code `0` means connected; `1` means the check failed.

## Using Supabase in Quarry DB

1. Start Streamlit and choose **Supabase (cloud)** under **Data source**.
2. Open **Tables** or **Data** to inspect `agent_data`. In chat, ask for a query or a change to a table in that schema.
3. For destructive changes, review the exact SQL and the measured row count. **Approve** applies the verified plan in one PostgreSQL transaction. **Reject** lets you revise or cancel it.

The app uses a short-lived connection with a five-second statement timeout and a two-second lock timeout. Each write preview replays verified steps inside a PostgreSQL transaction and rolls back. This runs on the connected database. Sequence values can advance, and a concurrent writer can change which rows match between preview and approval. Execution compares the live schema and measured write effects with the preview before commit. Equal counts can still conceal a change in row identity.

The explorer caches Supabase schema and connection status for up to 15 seconds and clears that cache after writes in the app. Chat reads a fresh schema for each new request and displays successful read-only preview rows directly.

Write previews support ordinary managed tables. Custom triggers, rewrite rules, partitioned or foreign tables, inheritance, and foreign keys with cross-schema references or automatic update/delete actions require a different preview strategy. The app restricts generated SQL to `agent_data` and supports `DB_MODE=read` for a query-only deployment.

Recovery depends on your Supabase plan's backups or point-in-time recovery. Quarry DB saves local backups for SQLite only.
