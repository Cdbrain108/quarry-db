# Supabase connection details

DB Agent can use this Supabase PostgreSQL source alongside its default SQLite workspace.

The password is deliberately not stored in this repository. It lives only in
`.env` (git-ignored) or in Streamlit Cloud **Secrets**.

## Connection values

| Field | Value |
| --- | --- |
| Provider | Supabase (managed PostgreSQL) |
| Host | `aws-0-ap-southeast-1.pooler.supabase.com` |
| Port | `5432` |
| Database | `postgres` |
| User | `postgres.rampmmsdcaszwdiwrzgu` |
| Project ref | `rampmmsdcaszwdiwrzgu` |
| Region | `ap-southeast-1` (Southeast Asia) |
| Pooling | Shared pooler, **session mode** (IPv4 proxied for free) |
| Schema | `agent_data` |
| Mode | `readwrite` |
| SSL | required (`sslmode=require`) |

Session mode is used because the direct connection (`db.<ref>.supabase.co`) is
IPv6-only on the free plan. The transaction pooler (port 6543) is not used
because it does not support prepared statements.

## Connection string

```
postgresql://postgres.rampmmsdcaszwdiwrzgu:<PASSWORD>@aws-0-ap-southeast-1.pooler.supabase.com:5432/postgres?sslmode=require
```

The username must keep the `.<project-ref>` suffix. Without it the pooler cannot
identify the project and returns `FATAL: (ENOIDENTIFIER) no tenant identifier provided`.

If the password contains `@`, `#`, `&`, `?` or a space, percent-encode them:
`@` → `%40`, `#` → `%23`, `&` → `%26`, `?` → `%3F`, space → `%20`.

## Setup steps completed

1. ✅ Supabase project created.
2. ✅ Working schema created in the SQL Editor:

   ```sql
   create schema if not exists agent_data;
   ```

3. ✅ **Connect → Direct Connection string → Session pooler → URI** copied.
4. ✅ Password written to `.env`, percent-encoded (`%` → `%25`, `@` → `%40`).
5. ✅ Checker run — result on 2026-12-03:

   ```
   Connected as: postgres
   Database:      postgres
   PostgreSQL:    17.12
   SSL:           yes
   Tables:        0
   Read access:   yes
   Write access:  yes
   Warning:       Schema `agent_data` exists but has no tables yet.
   ```

   The schema is empty because no tables have been created yet. That is expected
   at this stage and is reported as a warning, not an error.

### Last check output

```
URL: postgres.rampmmsdcaszwdiwrzgu:***@aws-0-ap-southeast-1.pooler.supabase.com:5432/postgres?sslmode=require
```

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

## Using Supabase in DB Agent

1. Start Streamlit and choose **Supabase (cloud)** under **Data source**.
2. Open **Tables** or **Data** to inspect `agent_data`. In chat, ask for a query or a change to a table in that schema.
3. For destructive changes, review the exact SQL and the measured row count. **Approve** applies the verified plan in one PostgreSQL transaction. **Reject** lets you revise or cancel it.

The app uses a short-lived connection with a five-second statement timeout and a two-second lock timeout. Each write preview replays verified steps inside a PostgreSQL transaction and rolls back. This runs on the connected database. Sequence values can advance, and a concurrent writer can change which rows match between preview and approval. Execution compares the live schema and measured write effects with the preview before commit. Equal counts can still conceal a change in row identity.

The explorer caches Supabase schema and connection status for up to 15 seconds and clears that cache after writes in the app. Chat reads a fresh schema for each new request and displays successful read-only preview rows directly.

Write previews support ordinary managed tables. Custom triggers, rewrite rules, partitioned or foreign tables, inheritance, and foreign keys with cross-schema references or automatic update/delete actions require a different preview strategy. The app restricts generated SQL to `agent_data` and supports `DB_MODE=read` for a query-only deployment.

Recovery depends on your Supabase plan's backups or point-in-time recovery. DB Agent saves local backups for SQLite only.

## Deploying

For a shared deployment, use a dedicated login scoped to `agent_data`. Grant `USAGE` and the table privileges the app needs. Grant `CREATE` on that schema if the agent should create tables or indexes. Use that role as the owner of tables it needs to alter or drop.

Local `.env` is for development. On Streamlit Community Cloud, add the same keys
under **App settings → Secrets**:

```toml
DATABASE_URL = "postgresql://postgres.rampmmsdcaszwdiwrzgu:<PASSWORD>@aws-0-ap-southeast-1.pooler.supabase.com:5432/postgres?sslmode=require"
DB_SCHEMA = "agent_data"
DB_MODE = "readwrite"
```

`.streamlit/secrets.toml` is already listed in `.gitignore`.
