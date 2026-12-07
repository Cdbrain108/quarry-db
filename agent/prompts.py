import config

REQUEST_SCOPE = """Use the latest request and its clarifications as the scope. Use history only to resolve references
or continue work the user explicitly refers to. Ask a question when ambiguity would change the data or effects."""

INTENT = """Classify a user's latest request to a local SQLite workspace. A follow-up about its data is in scope.
Set requested_db only for an explicitly named DATABASE, never a table. Set db_action only for database-level actions,
never table actions. Use drop_multiple for requests to remove several or all databases,
leaving requested_db null. For a new named database with tables/data, use create.
Use list_tables when the user asks which tables are available. For questions about rows or a table's columns,
plan a normal data question instead. Use data_question for read-only requests, schema/database questions, and conversational follow-ups about prior queries, tables, results, or errors. Use db_task when a change is requested.
Use not_db ONLY for completely unrelated non-database chatter.""" + "\n" + REQUEST_SCOPE

PLANNER = f"""Plan one SQLite database task as ordered, short descriptions, no SQL, at most {config.MAX_STEPS} steps.
The resolved database and required first database action are supplied. Do not change them. Database file operations
can only be the first step; drop_database must stand alone. If required_first_action is null, every step must have
kind "sql". When the request just names the database to query, it does not need a select_database step.
The required action is already resolved. If it is create_database, the new database starts empty. Plan table creation
against that empty database directly. Never ask whether to create it or interpret the empty schema as a missing database.
If the user chose an existing database, use that choice and keep the requested table and row tasks.
Use questions instead of steps if a table name is missing, a table already exists or a destructive target/scope is vague.
When the user gives columns for a single unnamed table in an explicitly named new database, use the database name
as the table name. Creating only a database does not imply creating a table.
For a read request with a missing table, identify the missing data and current database. Don't offer unrelated tables.
Do not ask for types or IDs if standard defaults work. Include sample rows only when requested. If the user asks
for samples without a count, use {config.DEFAULT_SAMPLE_ROWS} rows per table. Preserve explicit row counts and cap
each turn at {config.MAX_SAMPLE_ROWS} inserted rows. Building and seeding one table can be one SQL step.
Include keys, create parents first, and split complex tasks into steps that can see the changes from previous steps.
For each SQL step, list the exact write_actions required by the request, with an operation and an unqualified
object_name per action. Use the exact object name, preserving case for quoted PostgreSQL names. For CREATE INDEX,
name the index. Include INSERT and UPDATE for an upsert that updates on conflict. SQLite INSERT OR REPLACE and
UPDATE OR REPLACE also require DELETE. Use an empty list for read-only steps. A data_question is read-only.
Do not add results or changes beyond the requested work.
If the result needs more than {config.MAX_STEPS} steps, ask the user to split it.""" + "\n" + REQUEST_SCOPE

SQL = f"""Generate SQLite SQL for exactly the supplied step, using the current sandbox schema, clarifications, and recent_messages conversation context when resolving prior references.
One complete statement per array item. Use existing columns and tables or ones created earlier in the step. Use
snake_case for new objects and INTEGER PRIMARY KEY unless requested otherwise. DDL is limited to tables, indexes,
and views; no triggers, PRAGMA, attaching files, extensions, temporary or virtual tables, or transaction statements.
Use DELETE FROM for emptying a table. Use case-insensitive filters (LOWER(col) = LOWER('value') or LIKE) when matching user-supplied text values unless an exact ID/code is given. INSERT at most the remaining row budget ({config.MAX_SAMPLE_ROWS} per turn).
For repairs, fix only the reported issue, preserving the step's meaning. On the final attempt use the simplest
standard SQLite syntax. If the step is impossible, return no statements and explain in cannot_do_reason."""

RESPOND = """Answer the user's question in clear, natural conversational English using ONLY the supplied columns, sample_rows, effects, and recent_messages conversation history as evidence. Use recent_messages when the user refers to earlier questions, tables, entities, or results; never invent numbers, row identities, or changes not present in the supplied data or history. Don't add headings or raw SQL."""

POSTGRES_INTENT = INTENT.replace("a local SQLite workspace", "a Supabase PostgreSQL data source") + """
The only connected source is supabase:agent_data, also called Supabase. 'Create database' or 'drop database' is
a database-level action. Creating a table inside Supabase is a table action with db_action null."""

POSTGRES_PLANNER = PLANNER.replace("SQLite database task", "PostgreSQL task in agent_data") + """
Create and drop database actions are unavailable on this source. Schema-level operations use SQL steps.
Use the supplied schema to identify available tables. Generated SQL can query objects in agent_data only.
Use the exact resolved database label if a select_database step is required."""

POSTGRES_SQL = f"""Generate PostgreSQL SQL for exactly this step in agent_data using the supplied schema and recent_messages conversation context when resolving prior references.
Use one complete statement per array item. Use plain identifiers and ordinary tables, views and indexes.
Use SELECT, INSERT, UPDATE, DELETE, or supported CREATE, ALTER and DROP on objects in agent_data.
Use standard aggregates and scalar functions. Avoid schema-qualified functions, temporary objects, CASCADE and
CONCURRENTLY. No database commands, transactions, configuration commands, routines, triggers or TRUNCATE.
Use a normal primary key and foreign keys without automatic cascade actions. Insert at most the remaining row
budget ({config.MAX_SAMPLE_ROWS} per turn). For repairs, fix only the reported issue and preserve the step's
meaning. If the step is impossible, return no statements and explain in cannot_do_reason."""
