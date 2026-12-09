// Agents' requests, which frds hands over as events, answered by the engine in
// a Web Worker (worker.ts). The worker is started on the first request, so
// frds starts as fast with Blueprint as without it; the engine's work is off
// the window's thread. The worker reaches DuckDB and the project's files
// through this side, which asks frds (pro_blueprint_db).

import type { ProCommands } from "../../../../src/plugins/types.ts";

type FromWorker = { kind: "db"; seq: number; request: unknown } | { kind: "reply"; n: number; answer: unknown };

export function answerAgents(pro: ProCommands, assetUrl: (relative: string) => string, appVersion: string) {
  let worker: Promise<Worker> | null = null;
  const open = new Set<number>();
  const reply = (n: number, answer: unknown) => {
    open.delete(n);
    void pro.invoke("pro_blueprint_reply", { n, answer }).catch(() => {});
  };
  const start = async () => {
    // Workers must start from the app's own origin: the script fetched, then run from a Blob URL.
    const code = await (await fetch(assetUrl("worker.js"))).text();
    const w = new Worker(URL.createObjectURL(new Blob([code], { type: "text/javascript" })));
    w.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      if (m.kind === "reply") reply(m.n, m.answer);
      else
        pro.invoke("pro_blueprint_db", { request: m.request }).then(
          (value) => w.postMessage({ kind: "db", seq: m.seq, value }),
          (error) => w.postMessage({ kind: "db", seq: m.seq, error: String(error) }),
        );
    };
    w.onerror = (e) => {
      // The worker failed: every request waiting is answered so, and the next starts a new one.
      for (const n of [...open]) reply(n, { jsonrpc: "2.0", id: null, error: { code: -32603, message: `Blueprint stopped: ${e.message}` } });
      worker = null;
    };
    return w;
  };
  pro.on("pro-blueprint-mcp", (payload) => {
    const { n, message } = payload as { n: number; message: { id?: unknown } };
    open.add(n);
    // At once: frds then knows the plugin is here, however long the answer takes.
    void pro.invoke("pro_blueprint_ack", { n }).catch(() => {});
    worker ??= start();
    worker.then(
      (w) => w.postMessage({ kind: "mcp", n, message, version: appVersion }),
      (e) => reply(n, { jsonrpc: "2.0", id: message.id ?? null, error: { code: -32603, message: `Blueprint could not start: ${e}` } }),
    );
  });
  void pro.invoke("pro_blueprint_ready", {}).catch(() => {});
}
