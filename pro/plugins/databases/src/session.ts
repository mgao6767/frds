// A Databases tab's connection, as every part of the page sees it: which server, whether it is
// connected, and what it is doing. The parts change it through `set` and draw from `on`.

import type { ProCommands } from "../../../../src/plugins/types.ts";

export type State = "disconnected" | "connecting" | "connected";

/** What the server is doing for this tab, shown and stoppable; null when nothing. */
export type Busy = "connecting" | "reading" | "running" | null;

export class Session {
  readonly token = `dbs-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  server: string | null = null;
  state: State = "disconnected";
  busy: Busy = null;
  /** The last thing that went wrong, said calmly; null when nothing did. */
  error: string | null = null;
  private listeners = new Set<() => void>();

  constructor(readonly pro: ProCommands) {}

  on(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  set(change: Partial<Pick<Session, "server" | "state" | "busy" | "error">>) {
    Object.assign(this, change);
    this.listeners.forEach((l) => l());
  }

  /** Stop what the server is doing for this tab. */
  stop() {
    void this.pro.invoke("pro_db_stop", { token: this.token }).catch(() => {});
  }
}

/** An error as the person reads it. */
export function message(e: unknown): string {
  return String((e as Error)?.message ?? e);
}

// Connections added, changed or removed (in Settings, or beside a tab): every open page follows.
const CHANGED = "frds-databases-servers";
export function serversChanged() {
  window.dispatchEvent(new Event(CHANGED));
}
export function onServersChanged(listener: () => void): () => void {
  window.addEventListener(CHANGED, listener);
  return () => window.removeEventListener(CHANGED, listener);
}

export function esc(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
}

/** PostgreSQL's reserved words a column is at times named: unquoted, `user` is who is signed in and the rest errors. */
const RESERVED = new Set("all analyse analyze and any array as asc both case cast check collate column constraint create current_date current_role current_time current_timestamp current_user default desc distinct do else end except false fetch for foreign from grant group having in initially intersect into lateral leading limit localtime localtimestamp not null offset on only or order placing primary references returning select session_user some symmetric table then to trailing true union unique user using variadic when where window with".split(" "));

/** A name quoted for SQL. */
export function quoted(name: string): string {
  return /^[a-z_][a-z0-9_]*$/.test(name) && !RESERVED.has(name) ? name : `"${name.replace(/"/g, '""')}"`;
}

/** A count as people say it: 12K, 3.4M. */
export function roughly(n: number): string {
  return n >= 1e9 ? `${(n / 1e9).toFixed(1)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}K` : String(Math.round(n));
}
