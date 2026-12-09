// Blueprint's engine for agents, in a Web Worker: the MCP server of
// engine/tools.mjs over a host that asks the window (agents.ts) for DuckDB and
// the open project's files.

import { blueprintServer } from "../engine/tools.mjs";

type Pending = { resolve: (v: unknown) => void; reject: (e: Error) => void };
const pending = new Map<number, Pending>();
let seq = 0;

function call<T>(request: Record<string, unknown>): Promise<T> {
  return new Promise((resolve, reject) => {
    seq += 1;
    pending.set(seq, { resolve: resolve as (v: unknown) => void, reject });
    postMessage({ kind: "db", seq, request });
  });
}

const db = {
  root: "",
  cache: undefined as unknown,
  lastKeys: undefined as unknown,
  load: (name: string, file: string) => call({ op: "load", name, file }),
  exec: (sql: string) => call({ op: "exec", sql }),
  rows: (sql: string) => call<unknown[][]>({ op: "rows", sql }),
  one: async (sql: string) => (await call<unknown[][]>({ op: "rows", sql }))[0]?.[0],
  describe: async (name: string) => new Map(await call<[string, string][]>({ op: "describe", name })),
  reset: () => call({ op: "reset" }),
  stat: (file: string) => call({ op: "stat", file }),
  read: (file: string) => call<string | null>({ op: "read", file }),
  datasets: () => call<string[]>({ op: "datasets" }),
  close() {},
};

let server: ReturnType<typeof blueprintServer> | null = null;
// One request at a time, as frds sends them.
let queue: Promise<unknown> = Promise.resolve();

onmessage = (e: MessageEvent) => {
  const m = e.data;
  if (m.kind === "db") {
    const p = pending.get(m.seq);
    pending.delete(m.seq);
    if (m.error !== undefined) p?.reject(new Error(String(m.error).replace(/^Error: /, "")));
    else p?.resolve(m.value);
    return;
  }
  if (m.kind !== "mcp") return;
  queue = queue.then(async () => {
    let answer: unknown;
    try {
      // The project open in frds now: another one starts afresh, its data and drafts its own.
      const root = await call<string>({ op: "root" });
      if (root !== db.root || !server) {
        if (db.root) await call({ op: "clear" });
        db.root = root;
        db.cache = undefined;
        db.lastKeys = undefined;
        server = blueprintServer(db, { name: "frds", version: m.version });
      }
      answer = await server.handle(m.message);
    } catch (err) {
      answer = { jsonrpc: "2.0", id: m.message?.id ?? null, error: { code: -32603, message: err instanceof Error ? err.message : String(err) } };
    }
    postMessage({ kind: "reply", n: m.n, answer });
  });
};
