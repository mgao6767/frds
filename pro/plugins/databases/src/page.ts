// The Databases page: the Sidebar (connections, schemas, tables and their columns) beside frds's
// SQL editor and the rows a query gave. Connections are added and changed in Settings ▸ Databases
// (or ⚙ beside the tab); with none yet, the page itself asks for the first. The server is reached
// only when asked: Connect, a preview or a query.

import type { PageContext } from "../../../../src/plugins/types.ts";
import { mountQuery, type QueryHandle } from "./query.ts";
import { esc, onServersChanged, Session } from "./session.ts";
import { mountSettings } from "./settings.ts";
import { mountSidebar, type SidebarHandle } from "./sidebar.ts";
import { STYLES } from "./styles.ts";
import type { Listed } from "./types.ts";
import { words, type Words } from "./words.ts";

/** What the tab keeps between sessions: the connection (and its name, for the tab), the table and the query; never a connection itself. */
interface Arg {
  server?: string;
  name?: string;
  schema?: string;
  table?: string;
  sql?: string;
}

function parse(arg: string | null): Arg {
  try {
    return arg ? (JSON.parse(arg) as Arg) : {};
  } catch {
    return {};
  }
}

export function tabTitle(arg: string | null, w: Words): string {
  const a = parse(arg);
  return a.name ? `${w.title}: ${a.name}` : w.title;
}

export function mountDatabases(element: HTMLElement, ctx: PageContext) {
  const w = words(ctx.locale);
  const pro = ctx.pro!;
  const arg: Arg = parse(ctx.arg);
  const session = new Session(pro);
  session.server = arg.server ?? null;
  /** The connections as last listed; null before they are. */
  let servers: Listed[] | null = null;
  const keep = () => {
    arg.server = session.server ?? undefined;
    // Until the connections are listed, the name kept with the tab stays.
    if (servers) arg.name = servers.find((s) => s.server.id === session.server)?.server.name;
    ctx.setArg(JSON.stringify(arg));
    ctx.setTitle(tabTitle(JSON.stringify(arg), w));
  };

  const root = document.createElement("div");
  root.className = "dbs";
  element.appendChild(root);
  let live = true;
  let sidebar: SidebarHandle | null = null;
  let query: QueryHandle | null = null;
  let first: { dispose(): void } | null = null;

  /** The parts taken away; it resolves once frds has let go of the rows shown. */
  const unmount = (): Promise<void> => {
    sidebar?.dispose();
    first?.dispose();
    const gone = query?.dispose() ?? Promise.resolve();
    sidebar = query = first = null;
    return gone;
  };

  // With connections, the Sidebar beside the editor; with none, the form for the first, in the page
  // (once it is saved, the page is drawn again).
  const draw = () => {
    void unmount();
    if (!servers?.length) {
      root.className = "dbs dbs-empty";
      root.innerHTML = `<style>${STYLES}</style><div class="dbs-empty-box"><h2>${esc(w.emptyTitle)}</h2><p>${esc(w.emptyText)}</p>
        <div class="dbs-empty-form"></div></div>`;
      first = mountSettings(root.querySelector<HTMLElement>(".dbs-empty-form")!, ctx, { add: true });
      keep();
      return;
    }
    if (!servers.some((s) => s.server.id === session.server)) session.set({ server: servers[0].server.id, state: "disconnected" });
    root.className = "dbs";
    root.innerHTML = `<style>${STYLES}</style><div class="dbs-side-host"></div><div class="dbs-main-host"></div>`;
    keep();
    sidebar = mountSidebar(root.querySelector(".dbs-side-host")!, {
      ctx,
      session,
      selected: { schema: arg.schema, table: arg.table },
      onPick(schema, table) {
        arg.schema = schema;
        arg.table = table;
        keep();
      },
      onPreview(schema, table) {
        arg.schema = schema;
        arg.table = table;
        keep();
        // The table's first rows, beside the query written, which stays as it is.
        query?.preview(schema, table);
      },
      onInsert: (text) => query?.insert(text),
    });
    query = mountQuery(root.querySelector(".dbs-main-host")!, {
      ctx,
      session,
      sql: arg.sql ?? "",
      onSql(sql) {
        arg.sql = sql;
        keep();
      },
      tableName: () => arg.table ?? null,
      names: () => sidebar?.names() ?? [],
    });
  };

  const load = async () => {
    const listed = await pro.invoke<Listed[]>("pro_db_servers", {});
    if (!live) return;
    servers = listed;
    draw();
  };
  // A connection added, changed or removed in Settings: drawn again, disconnected (frds closes a changed
  // connection's links; the next Connect, preview or query makes it again as it now is).
  const stopWatching = onServersChanged(() => {
    void pro.invoke("pro_db_disconnect", { token: session.token }).catch(() => {});
    session.set({ state: "disconnected", busy: null });
    void load();
  });
  // Another connection picked: the table picked on the last one goes.
  const stopSession = session.on(() => {
    if (arg.server !== (session.server ?? undefined)) {
      arg.schema = arg.table = undefined;
      keep();
    }
  });
  keep();
  void load();

  return {
    // ⚙ beside the tab: the connections, as in Settings ▸ Databases.
    settings: (el: HTMLElement) => {
      const handle = mountSettings(el, ctx);
      return () => void Promise.resolve(handle).then((h) => h.dispose());
    },
    dispose() {
      live = false;
      stopWatching();
      stopSession();
      // The tab closed: what it asked stops, its connection closes and its rows go, once nothing shows them.
      const gone = unmount();
      root.remove();
      void gone.then(() => pro.invoke("pro_db_close", { token: session.token }).catch(() => {}));
    },
  };
}
