/**
 * Metadata and ordering helpers for Database Schema Cards / Model Cards.
 * Keeps IMDb and MovieLens paired together at the top whenever present,
 * while supporting every other attached/uploaded/tunnel database dynamically.
 */

const PAIR_ORDER = ['imdb', 'movielens_32m', 'tpch_sf1', 'retail_demo', 'mstep_db'];

export const SCHEMA_CARD_META = {
  imdb: {
    displayName: 'IMDb Relational',
    category: 'Cinema Pair',
    hasPoster: true,
    engine: 'SQLite + DuckDB OLAP',
    sizeHint: '391 MB',
    keyPolicy: 'Declared PK & FK (6 verified edges)',
    summary:
      'Classic relational movie graph with actors, directors, roles, genres, and rank scores. Every table carries declared primary and foreign keys.',
    pairNote: 'Paired with movielens_32m — covers cast/director graph alongside MovieLens user ratings & tags.',
    prompts: [
      'Which director directed the most movies and what are their top 5 by rankscore?',
      'Show the top 10 actors with the most distinct roles after year 2000.',
      'What is the average rankscore and movie count per genre?',
    ],
  },
  movielens_32m: {
    displayName: 'MovieLens 32M',
    category: 'Cinema Pair',
    hasPoster: true,
    engine: 'DuckDB OLAP Mirror',
    sizeHint: '2.72 GB',
    keyPolicy: 'FK-less logical hub on movieId',
    summary:
      '34.3M-row user interaction warehouse: 32M ratings, 2M free-text tags, movie genres, and external IMDb/TMDb links.',
    pairNote: 'Paired with imdb — links externally via links.imdbId. No declared FKs; joins logically on shared movieId.',
    prompts: [
      'Top 10 most-rated movies with average rating at least 4.2.',
      'How has yearly rating volume changed across the dataset?',
      'Which genres have the highest average rating and rating count?',
    ],
  },
  tpch_sf1: {
    displayName: 'TPC-H SF1',
    category: 'Enterprise Benchmark',
    hasPoster: true,
    engine: 'DuckDB OLAP Mirror',
    sizeHint: '1.99 GB',
    keyPolicy: 'Declared PK & FK (9 verified edges)',
    summary:
      'Industry-standard 8.66M-row decision-support snowflake schema covering regions, nations, customers, orders, suppliers, parts, and line items.',
    pairNote: 'Built for multi-hop aggregations, discount-adjusted revenue, and supply-chain analytics.',
    prompts: [
      'Total revenue by region and customer market segment.',
      'Top 5 suppliers by shipped quantity and average discount.',
      'Show year-over-year order volume and total order value.',
    ],
  },
  retail_demo: {
    displayName: 'Retail Demo',
    category: 'Starter Sample',
    hasPoster: false,
    engine: 'SQLite',
    sizeHint: '16 KB',
    keyPolicy: 'Declared PK & FK',
    summary: 'Compact 3-table sales sample (customers, orders, products) for instant demos and quick verification.',
    pairNote: 'Great first database for trying natural-language joins and sales reports.',
    prompts: [
      'Show total quantity ordered by customer city.',
      'Which products generated the highest total revenue?',
      'List customers and their order counts including zero-order customers.',
    ],
  },
  mstep_db: {
    displayName: 'Multi-Step Join Demo',
    category: 'Sandbox Sample',
    hasPoster: false,
    engine: 'SQLite',
    sizeHint: '20 KB',
    keyPolicy: 'Declared PK & FK',
    summary: 'Tiny 4-table movie sandbox for testing multi-hop reasoning and join verification.',
    pairNote: 'Compact mirror of IMDb-style movie/actor/role joins.',
    prompts: [
      'List every movie along with its actors and genres.',
      'How many roles does each actor have?',
    ],
  },
};

export function sortCatalogDatabases(databases = []) {
  return [...databases].sort((a, b) => {
    const ai = PAIR_ORDER.indexOf(a.name);
    const bi = PAIR_ORDER.indexOf(b.name);
    if (ai !== -1 && bi !== -1) return ai - bi;
    if (ai !== -1) return -1;
    if (bi !== -1) return 1;
    return a.name.localeCompare(b.name);
  });
}

export function getDbCardMeta(db) {
  const name = typeof db === 'string' ? db : db?.name || '';
  const known = SCHEMA_CARD_META[name];
  if (known) return { name, ...known };
  const relations = typeof db === 'object' ? (db?.relations ?? []) : [];
  const fkCount = relations.reduce((s, r) => s + (r.foreign_keys?.length ?? 0), 0);
  const firstTable = relations[0]?.name;
  return {
    name,
    displayName: name,
    category: db?.access === 'read-only' ? 'Connected Source' : 'Workspace Database',
    hasPoster: false,
    engine: db?.backend === 'postgres' ? 'PostgreSQL' : 'SQLite',
    sizeHint: `${relations.length} tables`,
    keyPolicy: fkCount > 0 ? `Declared PK & FK (${fkCount} edges)` : 'Logical join discovery',
    summary: `Live schema with ${relations.length} ${relations.length === 1 ? 'table' : 'tables'} available for natural-language analysis.`,
    pairNote: fkCount > 0
      ? 'Quarry uses declared foreign keys and SQLGlot verification to guarantee join safety.'
      : 'No foreign keys declared yet — Quarry inspects shared key names and multiplicity safely.',
    prompts: firstTable
      ? [
          `What is the schema and relationship layout of ${name}?`,
          `Show the first 10 rows from ${firstTable}.`,
          `How many rows are in each table of ${name}?`,
        ]
      : [`Explain the tables and structure of ${name}.`],
  };
}

export function schemaCardImageUrl(dbName, theme = 'night') {
  const meta = SCHEMA_CARD_META[dbName];
  if (!meta?.hasPoster) return null;
  const t = theme === 'day' ? 'day' : 'night';
  return `/schema-cards/${dbName}-${t}.png`;
}

export function isCinemaPair(dbName) {
  return dbName === 'imdb' || dbName === 'movielens_32m';
}

export function formatRowsShort(n) {
  if (n == null || !Number.isFinite(n)) return '—';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n >= 10_000_000 ? 1 : 2).replace(/\.0+$/, '')}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(n >= 100_000 ? 0 : 1).replace(/\.0$/, '')}K`;
  return n.toLocaleString();
}
