// What frds's Rust side (src-tauri/src/remote.rs, commands/remote.rs) gives the page, and the
// commands it answers. Shared by every part of the page; change it only with all of them.

export interface Server {
  id: string;
  name: string;
  kind: "postgres";
  host: string;
  port: number;
  database: string;
  user: string;
  tls: "verify" | "unverified" | "off";
}

export interface Summary {
  schemas: number;
  tables: number;
  columns: number;
  /** Seconds since 1970 when the list of tables was read; null before it ever was. */
  readAt: number | null;
}

/** pro_db_servers → Listed[] */
export interface Listed {
  server: Server;
  summary: Summary;
  /** A password is kept for it. */
  signed: boolean;
}

/** pro_db_schemas { id } → Schema[] */
export interface Schema {
  name: string;
  tables: number;
  /** How many of its tables the user may read. */
  readable: number;
}

/** pro_db_tables { id, schema } → Table[] */
export interface Table {
  schema: string;
  name: string;
  kind: string; // "table" | "view"
  rows: number | null;
  comment: string | null;
  readable: boolean;
  columns: number;
}

/** pro_db_columns { id, schema, table } → [Table | null, Column[]] */
export interface Column {
  name: string;
  dtype: string;
  comment: string | null;
}

export interface Hit {
  schema: string;
  table: string;
  column: string | null;
  dtype: string | null;
  comment: string | null;
  readable: boolean;
}

/** pro_db_search { id, words } → Found: tables and columns apart, each capped, with how many there are. */
export interface Found {
  tables: Hit[];
  columns: Hit[];
  tablesTotal: number;
  columnsTotal: number;
}

/** pro_db_run { token, id, sql } → Ran */
export interface Ran {
  id: number;
  columns: Column[];
  rows: number;
  first: (string | null)[][];
  path: string;
}

/*
 * The other commands:
 * pro_db_save { server, password: string | null } → Server     (password null keeps the one kept)
 * pro_db_remove { id }, pro_db_test { server, password } → string (the server's version)
 * pro_db_connect { token, id } → Summary   connects the tab; reads the list of tables when it never was
 * pro_db_refresh { token, id } → Summary   reads the list of tables again
 * pro_db_disconnect { token }              closes the tab's connection, keeping its results
 * pro_db_rows { result, from, to } → (string | null)[][], pro_db_open { result } → path
 * pro_db_export { result, name, csv } → path | null, pro_db_progress { token } → bytes
 * pro_db_stop { token }, pro_db_close { token }, pro_db_forget { result }
 */
