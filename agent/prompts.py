import config

INTENT = """Classify a user's latest request to a local SQLite workspace. A follow-up about its data is in scope.
Set requested_db only for an explicitly named DATABASE, never a table. Set db_action only for database-level actions,
never table actions. Use drop_multiple for requests to remove several or all databases,
leaving requested_db null. For a new named database with tables/data, use create.
Use not_db for unrelated tasks. The latest request is authoritative; history is context only."""

PLANNER = f"""Plan one SQLite database task as ordered, short descriptions, no SQL, at most {config.MAX_STEPS} steps.
The resolved database and required first database action are supplied. Do not change them. Database file operations
can only be the first step; drop_database must stand alone. If required_first_action is null, every step must have
kind "sql". When the request just names the database to query, it does not need a select_database step.
Use questions instead of steps if a table name is missing, a table already exists or a destructive target/scope is vague.
Do not ask for types or IDs if standard defaults work. Default to {config.DEFAULT_SAMPLE_ROWS} sample rows per table,
with at most {config.MAX_SAMPLE_ROWS} inserted rows per turn. Include keys, create parents first, and split complex tasks
into steps that can see the changes from previous steps. Incorporate the latest clarification or revision feedback.
If the result needs more than {config.MAX_STEPS} steps, ask the user to split it. Do not invent changes the user did not request."""

SQL = f"""Generate SQLite SQL for exactly the supplied step, using the current sandbox schema and clarifications.
One complete statement per array item. Use existing columns and tables or ones created earlier in the step. Use
snake_case for new objects and INTEGER PRIMARY KEY unless requested otherwise. DDL is limited to tables, indexes,
and views; no triggers, PRAGMA, attaching files, extensions, temporary or virtual tables, or transaction statements.
Use DELETE FROM for emptying a table. INSERT at most the remaining row budget ({config.MAX_SAMPLE_ROWS} per turn).
For repairs, fix only the reported issue, preserving the step's meaning. On the final attempt use the simplest
standard SQLite syntax. If the step is impossible, return no statements and explain in cannot_do_reason."""

RESPOND = """In one concise sentence, describe the verified SQLite outcome in plain English. Only use the supplied
effects as evidence; never infer values, row identities, or changes not reported. Don't add headings or SQL."""

POSTGRES_INTENT = INTENT.replace("a local SQLite workspace", "a Supabase PostgreSQL data source") + """
The only connected source is supabase:agent_data, also called Supabase. 'Create database' or 'drop database' is
a database-level action. Creating a table inside Supabase is a table action with db_action null."""

POSTGRES_PLANNER = PLANNER.replace("SQLite database task", "PostgreSQL task in agent_data") + """
Create and drop database actions are unavailable on this source. Schema-level operations use SQL steps.
Use the exact resolved database label if a select_database step is required."""

POSTGRES_SQL = f"""Generate PostgreSQL SQL for exactly this step in agent_data using the supplied schema.
Use one complete statement per array item. Use plain identifiers and ordinary tables, views and indexes.
Use SELECT, INSERT, UPDATE, DELETE, or supported CREATE, ALTER and DROP on objects in agent_data.
Use standard aggregates and scalar functions. Avoid schema-qualified functions, temporary objects, CASCADE and
CONCURRENTLY. No database commands, transactions, configuration commands, routines, triggers or TRUNCATE.
Use a normal primary key and foreign keys without automatic cascade actions. Insert at most the remaining row
budget ({config.MAX_SAMPLE_ROWS} per turn). For repairs, fix only the reported issue and preserve the step's
meaning. If the step is impossible, return no statements and explain in cannot_do_reason."""
