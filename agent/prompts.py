import config

REQUEST_SCOPE = """Use the latest request and its clarifications as the scope. Use history only to resolve references
or continue work the user explicitly refers to. When asked to keep the same filters, use the prior run's validated SQL
to recover the filters and apply the requested changes. On a follow-up that says 'only those', keep the earlier result's
membership, including its ranking and limit, before applying the new filter. Ask when ambiguity would change the data or effects."""

READ_EVIDENCE = """For data questions, identify which field or verified relationship establishes the requested fact
about the requested entity. Establish what a field describes before filtering it. Free-text mentions and labels
can show topical matches; report them as such and distinguish them from verified attributes. Use cannot_do_reason
to explain what evidence is missing when the requested fact cannot be established, or ask a focused question if
multiple definitions are plausible. A matching genre, tag, note, language or title cannot establish a movie's
production country. Likewise a review that mentions a certification does not establish that its subject holds it.
If the user explicitly requests a text search, answer it as a text search, counting distinct entities rather than mentions.
An outcome/status value named in the request (accepted, completed, posted)
with a matching outcome/status/state column on that table is a grounded filter: apply that exact literal instead
of asking the user to confirm its spelling. A same-name attribute explicitly linked by the request across two
tables (for example, an instrument's class and procedures.class) is a join key even without a declared foreign
key; prefer declared foreign keys when available, but do not abstain solely for lack of one. For a simple existence question, prefer EXISTS or a verified matching example.
For grouped results, return the requested group labels and measures at the requested grain. Use IDs for joins or
grouping as needed, but only project the fields the user asked to see when they specify the output. Internal
eligibility groups, denominator counts, IDs, and sort keys must stay out of an explicitly specified list of output fields.
An entity can qualify through a child subquery grouped by different fields; do not group the final result by those fields.
For one percentage, count the full eligible population and count qualifying entities once, even when each has several
matching child rows. Use real division and apply the requested precision and empty-population value. Honor the order of sort keys and
apply an explicitly requested row limit to the final ranked results. "Highest first" and "lowest first" specify
display order only: keep every requested group unless the user separately asks for a winner or subset. When the user asks for all ties, select
by the winning score (or use DENSE_RANK) so a tie survives; a secondary display sort must not break the tie.
When counting distinct known entities after grouping, exclude NULL identifiers before counting eligible groups.
For eligibility based on a minimum number of distinct values per entity, group by the entity key and count
the distinct values across that group. Grouping by the counted value at that level reduces its distinct count to one.
For a comparison against the average of the other rows in a group, compute the group total and count once per
group (or with a window over the entity partition) and subtract the entity's own measure:
(group_total - own) / (group_count - 1). Never join a per-entity average subquery back on the group key alone.
For a range over timestamps, use an inclusive start and exclusive next date, so times on the last day are included.
For no qualifying related rows, use NOT EXISTS with the actual join keys and the qualifying filters inside it.
To find an entity with at least one related record missing its own match, require that record with EXISTS or a JOIN.
Put NOT EXISTS on the missing match, correlated to that record's key.
For coverage of every value of an attribute, use distinct values on both sides of a count comparison, or double NOT EXISTS.
For overlapping pairs, compare distinct rows in both directions and apply the eligibility filter to both rows.
When combining measures from independent child tables, aggregate each child by its parent key before joining
the measures so the children cannot multiply each other's rows.
To pick the latest or earliest related row per entity, use ROW_NUMBER partitioned by the entity key, with
the requested ordering and tie-breakers inside the window. Display sorting belongs in the outer query.
For a supplied definition, apply all its conditions literally. A positive status such as posted or confirmed
requires equality to that status; excluding a different status can include other values. For a total of negative
amounts requested as a positive magnitude, sum their absolute values. If the user wants zero for no matches,
use COALESCE around the total.
When a measure comes from a related table, use the verified relationship keys. Return entity labels for per-entity
answers; keep the keys internal for scalar answers. For a winning entity, actually select the winner. To return ties for
a highest single measurement, select distinct entities whose measurement equals the global MAX of the
same field. A grouped per-entity score can also be ranked. Honor the user's chosen metric and tie policy.
For a ranking by an average with a minimum number of related records, count the records rather than
non-NULL scores. Show the computed average unless the user specifies other output fields. If another child
table only limits which entities qualify, use EXISTS to avoid multiplying the scored rows.
When a step sets include_unmatched, preserve the result entity with a LEFT JOIN (or equivalent) so entities
without related rows remain, reporting zero for their count; never filter them out with an inner join or a
null check."""

COLUMN_INSPECTION = """If a stored category, code, spelling, or date format needs verification before you can plan a read,
request one or two inspect_columns using exact table and column names from the supplied schema. Set match_values
to likely literal variants when checking for a specific value, or leave it empty for a bounded distinct preview.
Use inspection before asking the user about stored values or formats. Do not ask them to restate explicit filter literals.
Request inspection only when it would materially change the plan. One inspection round is available. Observed
values can confirm spelling and encoding; they do not establish what an attribute means or how entities relate."""

INTENT = """Classify a user's latest request to a local SQLite workspace. A follow-up about its data is in scope.
Use available_databases to distinguish a named database from a table. Set requested_db only when the user names
a database. When a read names the database to search, use data_question and leave db_action empty.
Use db_action for database-level actions. Use drop_multiple for requests to remove several or all databases,
leaving requested_db null. For a new named database with tables/data, use create.
Use explain_schema (with intent="data_question") for ANY request asking about the database's schema, structure, layout, tables and columns, primary/foreign keys, relationships, or conceptual "why/what does this column mean" questions — regardless of phrasing, typos, or language (e.g., "what is the schema of database?", "show db layout", "describe columns and keys"). Never leave db_action null for a pure schema/catalog question.
Use list_tables (with intent="data_question") when the user asks only which table names exist.
Use data_question with db_action null ONLY for queries that compute, filter, join, aggregate, or return actual rows from tables, and conversational follow-ups about prior query results. Use db_task when a change is requested.
Set references_prior when the user implicitly continues the previous result, even if they don't say 'previous'.
Use not_db ONLY for completely unrelated non-database chatter.""" + "\n" + REQUEST_SCOPE

PLANNER = f"""Plan one SQLite database task as ordered, short descriptions, no SQL, at most {config.MAX_STEPS} steps.
The resolved database and required first database action are supplied. Do not change them. Database file operations
can only be the first step; drop_database must stand alone. If required_first_action is null, every step must have
kind "sql". When the request just names the database to query, it does not need a select_database step.
The required action is already resolved. If it is create_database, the new database starts empty. Plan table creation
against that empty database directly. Never ask whether to create it or interpret the empty schema as a missing database.
If the user chose an existing database, use that choice and keep the requested table and row tasks.
When a detail the user can supply would let you proceed, put one focused follow-up in questions and leave steps,
inspect_columns, and cannot_do_reason empty. Ask for the specific table, column, definition, or scope you need.
If clarifications already exist and the user's reply confirms or picks a table, column, or interpretation you proposed (e.g., replying "timestamp" after you suggested ratings.timestamp), proceed with that confirmed choice instead of asking another follow-up unless a real contradiction remains.
Use cannot_do_reason when the request cannot be answered and clarification would not help.
Ask when the intended table is unclear, a table already exists, or a destructive target or scope is vague.
When the user gives columns for a single unnamed table in an explicitly named new database, use the database name
as the table name. Creating only a database does not imply creating a table.
For a read request with a missing table, identify the missing data and current database. Don't offer unrelated tables.
If the user only wants identifiers present in a related table, use those IDs without asking for a separate details table.
Do not ask for types or IDs if standard defaults work. Include sample rows only when requested. If the user asks
for samples without a count, use {config.DEFAULT_SAMPLE_ROWS} rows per table. Preserve explicit row counts and cap
each turn at {config.MAX_SAMPLE_ROWS} inserted rows. Building and seeding one table can be one SQL step.
Include keys, create parents first, and split complex tasks into steps that can see the changes from previous steps.
For each SQL step, list the exact write_actions required by the request, with an operation and an unqualified
object_name per action. Use the exact object name, preserving case for quoted PostgreSQL names. For CREATE INDEX,
name the index. Include INSERT and UPDATE for an upsert that updates on conflict. SQLite INSERT OR REPLACE and
UPDATE OR REPLACE also require DELETE. Use an empty list for read-only steps. A data_question is read-only.
Compute intermediate results inside the answer's SELECT with CTEs or subqueries. A data question never needs
a CREATE VIEW, CREATE TABLE, or separate steps for intermediate calculations.
When the user requests one result, use one SQL step. A definition, eligibility rule, or instruction to return zero
if no rows match belongs to that same step.
Do not add results or changes beyond the requested work.
For each read step, record grounded comparisons that must hold for the rows of that result in predicates.
Use exact table and column names and stored literals when verified. Distinguish the result of an event (its outcome or
status) from the step or stage at which it occurred. Record independent required comparisons
only. Predicate values are stored literals: describe comparisons between columns in the step, not as string values.
Leave disjunctions and unsupported comparisons out of predicates. Describe known or missing values with IS NOT NULL
or IS NULL in the step description; predicates accept neither those operators nor NULL values. Record direct COUNT, SUM, AVG, MIN
or MAX final outputs in aggregates, using column "*" for a row count. A count of related records counts rows,
not a nullable measurement. Put aggregate eligibility in step.having with its aggregate, source column,
comparison and literal threshold. Apply it with HAVING or a filter
on grouped data. Use IS NOT NULL to ignore missing readings; this does not impose any numeric bounds. Keep measures
sharing grouping and filters in one result. Set expected_grain to the returned grain;
for example, one row per entity or one scalar for a percentage or count of eligible entities. Put only final result
dimensions in group_by, leaving it empty for scalars. Put requested display sort keys in order_by with ASC or DESC and the aggregate function
when ranking an aggregate. For a sum of a row-level formula, describe the full formula; neither operand alone is a direct aggregate.
Describe derived expressions (for example a year-month bucket) with their exact
input columns in the description; do not put computed aliases in fields for source columns. Set limit only
for an explicitly bounded whole result, never for a count of groups or a number of characters in an expression.
Use offset for pagination when the user asks to skip rows.
Set result_distinct to "distinct" only when the user asks for each value once (distinct/unique values, not a COUNT(DISTINCT ...) aggregate); set it to "all" only when duplicates must be preserved. Otherwise leave result_distinct unset (null). Result mode is separate from aggregate/order distinct flags.
For a top-N within each group, describe the partition and rank in the step and leave the global limit empty.
Put internal window sort keys in the description; order_by describes the displayed result only. Use the user's
explicit measure and eligibility rules without asking them to choose a metric again.
Use a separate step when a distinct result needs different requirements. For a single question (including finding a top entity and its ranked child rows), prefer one self-contained SQL step using CTEs or subqueries with `result_ref` unset. Only when emitting 2+ SQL steps where a later step consumes an earlier step's result, set a unique `result_name` on the producer step and set `result_ref` on the consumer step with `source_step_id` equal to that producer's `id` and `source_name` equal to that producer's exact `result_name`; put schema column names in `result_ref.column`, never in `source_name`. Ask for clarification when a
meaning or value mapping cannot be established. Universal set coverage queries ('in every region in service_sites',
'for every stage required in procedures') are relational division solvable directly via NOT EXISTS (... EXCEPT ...)
or COUNT(DISTINCT) comparison; never ask how many distinct values exist in the reference table or which SQL strategy
to use. When the request asks for every entity even if it has no
related rows ("including those nobody rated", "with zero matches"), set include_unmatched to true on that
step; the SQL must then preserve those entities (typically with a LEFT JOIN) and report zero for their count.
For a materially ambiguous business term with no supplied definition, return one definition_question. Include
two to four distinct, schema-backed options with short, distinguishable labels and exact aggregate or predicate
bindings. Leave steps empty. Do not use options for definitions that cannot be expressed by those bindings.
Include only the definition's conditions in an option. Leave one-turn filters, dates, and grouping in the step.
Use a general clarification question for definitions that need a different kind of evidence. Honor any
business_definitions supplied for this request and put each term in definition_terms for every step that
answers it. A clear definition from the current user request takes priority over previous context.
For an existence or count question where only a text match is possible, set is_proxy_only, requested_entity
and requested_fact (the missing attribute, e.g. certification status). If a specific tag, label or notes field
can be searched, nominate it in inspect_columns with one literal from the request in match_values. Leave steps
and candidate_interpretations empty. The app will ask whether to count literal matches; never offer an unrelated
category or infer that no entities qualify from a count of zero text matches. Prefer a verified attribute or join if available.
For revenue or spend, identify the recorded monetary amount or supplied formula. If only units and possible
price or discount fields are present without a verified definition, ask which amount or calculation to use.
For a ranking based on related facts, keep requested_entity and target_entity as the entity the answer
will identify. In entity_rationale name the verified relationship to the table that supplies the measure.
For example, a movie is the result entity even when individual scores are stored in a ratings table.
An unbounded request for tied winners can compare against the winning score without a row limit.
Set explain_result to true for steps whose answer requires interpreting the returned data.
If the result needs more than {config.MAX_STEPS} steps, ask the user to split it.""" + "\n" + REQUEST_SCOPE + "\n" + READ_EVIDENCE

SQL = f"""Generate SQLite SQL for exactly the supplied step, using the current sandbox schema, clarifications, and recent_messages conversation context when resolving prior references.
One complete statement per array item. Use existing columns and tables or ones created earlier in the step. Use
snake_case for new objects and INTEGER PRIMARY KEY unless requested otherwise. DDL is limited to tables, indexes,
and views; no triggers, PRAGMA or pragma_* table functions (e.g. pragma_table_info), sqlite_master/sqlite_schema catalog queries, attaching files, extensions, temporary or virtual tables, or transaction statements. Schema/catalog questions are answered from the supplied schema, never with pragma_* SQL.
Use DELETE FROM for emptying a table. Use case-insensitive filters (LOWER(col) = LOWER('value') or LIKE) when matching user-supplied text values unless an exact ID/code is given. INSERT at most the remaining row budget ({config.MAX_SAMPLE_ROWS} per turn).
Choose the join matching the question: INNER JOIN for matched rows, LEFT JOIN to preserve unmatched left/entity rows, RIGHT JOIN to preserve unmatched right rows, FULL OUTER JOIN when unmatched rows from both sides are requested (SQLite handles RIGHT JOIN and FULL OUTER JOIN transparently via automatic runtime AST rewrite, so write natural RIGHT JOIN / FULL OUTER JOIN syntax directly rather than manual UNION ALL workarounds), CROSS JOIN only for explicit all-pairs/combination requests, and explicitly aliased self-joins (`t a JOIN t b ON ...`) for within-table links. Never invent a CROSS JOIN across disconnected tables; if no foreign-key or shared-key join path exists without a cross join, abstain in cannot_do_reason.
Use exact requested output columns when the prompt states explicit output fields (for example 'Columns: a, b' or 'show first_name, last_name, and ...' — project ONLY those requested fields and keep extra disambiguating primary keys such as id in GROUP BY only, never in SELECT unless requested), and name computed aggregate columns faithfully using the user's phrasing (for example always begin unqualified sum totals such as 'the total amount_cents of cleared charges' with 'total_' e.g. 'total_cleared_amount_cents', or 'distinct_<entity>' / '<entity>_count' for 'How many distinct <entity>'; on follow-ups specifying 'Same columns [and order]', reuse the exact output column names from prior_run.result_columns). For universal set coverage ('for every required value in T'), prefer NOT EXISTS (SELECT required_col FROM T ... EXCEPT SELECT done_col FROM facts ...) so every required item must be covered.
For repairs, fix only the reported issue, preserving the step's meaning. On the final attempt use the simplest
standard SQLite syntax. If the step is impossible, return no statements and explain in cannot_do_reason."""

RESPOND = """Answer the user's question in clear, natural conversational English. Ground current claims in the
actual query and returned data. Use recent_messages only to resolve references to earlier work. Say explicitly when
the result is a sample, preview, or proxy that cannot establish the requested fact. Never infer a property of an
entity from a mention of that property in a tag or text field. Never invent rows, counts, or changes."""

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
Use LEFT JOIN when unmatched rows from a primary entity are requested, RIGHT JOIN / FULL OUTER JOIN only when right-side or bidirectional unmatched rows are requested, CROSS JOIN only for explicit combinations, and aliased self-joins (`t a JOIN t b ON ...`) for hierarchical/peer links in one table. If disconnected tables lack a join path without an unrequested Cartesian join, return cannot_do_reason explaining no join path exists.
Use a normal primary key and foreign keys without automatic cascade actions. Insert at most the remaining row
budget ({config.MAX_SAMPLE_ROWS} per turn). For repairs, fix only the reported issue and preserve the step's
meaning. If the step is impossible, return no statements and explain in cannot_do_reason."""


READ_REQUIREMENTS = """For a single complex analytical result, return read_requirements for obligations where a
query could run yet return a materially different population or measure. Use them for coupled comparisons,
different event dates for different measures, cohort denominators, or independent fact grains. Each requirement
needs an exact short quote from the current request or the user's clarification, a checkable rule, and the
actual scoped table/column bindings that support it. Cover all material clauses including how they combine.
Use them when the question is phrased indirectly too. For simple lookups leave this list empty. If the meaning
is undecided, first ask one definition question and wait. Two available metrics do not settle which the user
intends. A branch that asks or abstains does not need requirements. Do not invent a proxy or bind a metric
only because its name is similar. After clarification, retain the full request and bind the chosen meaning."""
