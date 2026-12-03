# Quarry DB

Quarry DB is a chat-based SQL assistant for local SQLite databases and Supabase PostgreSQL. You describe what you want in plain English, and the agent turns that request into SQL. The Streamlit workspace lets you chat on the left and browse tables, preview rows, and inspect query results on the right.

For example, ask **“Show total sales by product category.”** On the sample database, the agent can join orders with products, group sales by category, and show the totals alongside the SQL it used.

## How it processes a request

LangGraph coordinates the steps from chat to database execution:

1. **Understand the request.** The agent identifies what you want to read or change and asks a follow-up question if it needs more information.
2. **Inspect and plan.** It reads the selected database’s schema and uses the actual tables and columns to plan the steps and draft SQL for SQLite or PostgreSQL.
3. **Check and preview.** The app parses the draft with SQLGlot and rejects unsupported statements. SQLite previews run on a disposable copy. Supabase reads run in a read-only transaction, and write previews run in a transaction that rolls back. If a draft fails validation or preview, the agent can revise it and try again.
4. **Review and apply.** For destructive changes, such as dropping a table, the agent shows the SQL and its previewed effects and waits for approval. You can approve the plan or reject it with feedback. SQLite backs up the existing database before applying changes.
5. **Show the result.** The chat summarizes what happened. The explorer shows returned rows, and **Last SQL** lets you inspect the statements from the run.

[Local setup and Streamlit deployment](SETUP.md)
