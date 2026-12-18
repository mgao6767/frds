// The connections, drawn in Settings ▸ Databases and in ⚙ beside a Databases tab: the list of
// them, and one's details in frds's own Settings rows (added, changed, tested or removed in
// place). Nothing connects anywhere until Test is pressed.

import type { PageContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { esc, message, onServersChanged, serversChanged } from "./session.ts";
import { SETTINGS_STYLES } from "./settingsStyles.ts";
import { words, type SettingsWords } from "./settingsWords.ts";
import type { Listed, Server } from "./types.ts";

type Tls = Server["tls"];

/** What a connection URL gives; only what it names. */
export interface FromUrl {
  host?: string;
  port?: number;
  database?: string;
  user?: string;
  password?: string;
  tls?: Tls;
}

/** libpq's sslmode as frds's encryption: verify-full and verify-ca check the certificate; require,
 * prefer and allow encrypt without checking it; disable is off; anything else is checked. */
function tlsOf(sslmode: string): Tls {
  if (sslmode === "disable") return "off";
  if (sslmode === "require" || sslmode === "prefer" || sslmode === "allow") return "unverified";
  return "verify";
}

/** postgresql://user[:password]@host[:port]/database?sslmode=…, or postgres://; null when it is not one. */
export function parseUrl(text: string): FromUrl | null {
  const m = /^(?:jdbc:)?postgres(?:ql)?:\/\/(.*)$/i.exec(text.trim());
  if (!m) return null;
  const decode = (s: string) => {
    try {
      return decodeURIComponent(s);
    } catch {
      return s;
    }
  };
  let rest = m[1].split("#")[0];
  let query = "";
  const q = rest.indexOf("?");
  if (q >= 0) [rest, query] = [rest.slice(0, q), rest.slice(q + 1)];
  const slash = rest.indexOf("/");
  const authority = slash >= 0 ? rest.slice(0, slash) : rest;
  const path = slash >= 0 ? rest.slice(slash + 1) : "";
  const at = authority.lastIndexOf("@");
  const userInfo = at >= 0 ? authority.slice(0, at) : "";
  const hostPort = at >= 0 ? authority.slice(at + 1) : authority;
  const out: FromUrl = {};
  if (userInfo) {
    const colon = userInfo.indexOf(":");
    out.user = decode(colon >= 0 ? userInfo.slice(0, colon) : userInfo);
    if (colon >= 0) out.password = decode(userInfo.slice(colon + 1));
  }
  let host = hostPort;
  let port = "";
  if (hostPort.startsWith("[")) {
    const end = hostPort.indexOf("]");
    if (end < 0) return null;
    host = hostPort.slice(1, end);
    if (hostPort[end + 1] === ":") port = hostPort.slice(end + 2);
  } else {
    const colon = hostPort.lastIndexOf(":");
    if (colon >= 0) [host, port] = [hostPort.slice(0, colon), hostPort.slice(colon + 1)];
  }
  if (host) out.host = decode(host);
  if (port) {
    const n = Number(port);
    if (!/^\d+$/.test(port) || n < 1 || n > 65535) return null;
    out.port = n;
  }
  if (path) out.database = decode(path.replace(/\/+$/, ""));
  for (const pair of query.split("&")) {
    const [k, v = ""] = pair.split("=");
    const key = decode(k).toLowerCase();
    const value = decode(v).toLowerCase();
    if (key === "sslmode") out.tls = tlsOf(value);
    else if (key === "user" && !out.user) out.user = decode(v);
    else if (key === "password" && out.password == null) out.password = decode(v);
    else if (key === "dbname" && !out.database) out.database = decode(v);
    else if (key === "port" && out.port == null && /^\d+$/.test(v) && Number(v) >= 1 && Number(v) <= 65535) out.port = Number(v);
  }
  return out.host || out.database || out.user ? out : null;
}

/** "Tables listed 3 days ago" or "Not connected yet". */
function status(l: Listed, w: SettingsWords): string {
  const at = l.summary.readAt;
  return at == null ? w.notConnected : w.listed(w.ago(Math.max(0, Date.now() / 1000 - at)));
}

function where(s: Server): string {
  return `${s.user}@${s.host}:${s.port}/${s.database}`;
}

/** Draws the connections in `element`. With `add`, it opens straight into a new connection's form
 * (the Databases page's empty state); Cancel then goes to the list, and after Save it stays as ever. */
export function mountSettings(element: HTMLElement, ctx: PageContext, options: { add?: boolean } = {}): ViewerHandle {
  const adding = !!options.add;
  const w = words(ctx.locale);
  const root = document.createElement("div");
  root.className = "dbs-settings";
  element.appendChild(root);
  const style = `<style>${SETTINGS_STYLES}</style>`;
  const pro = ctx.pro;
  if (!pro) {
    root.innerHTML = `${style}<p class="muted">${esc(w.needsPro)}</p>`;
    return { dispose: () => root.remove() };
  }

  let live = true;
  let servers: Listed[] = [];
  /** Why the list could not be read; null when it was. */
  let failed: string | null = null;
  /** The form is shown (and the list not redrawn under it). */
  let editing = false;

  const load = async () => {
    try {
      servers = await pro.invoke<Listed[]>("pro_db_servers", {});
      failed = null;
    } catch (e) {
      servers = [];
      failed = message(e);
    }
  };

  // The list: each connection, where it points and how it stands; one click to edit it.
  const showList = () => {
    editing = false;
    const rows = servers
      .map((l, i) => {
        const s = l.server;
        return `<div class="setting dbs-item" data-i="${i}" tabindex="0" role="button" aria-label="${esc(w.editHint(s.name))}">
          <div class="setting-text">
            <div class="dbs-item-name">${esc(s.name)}</div>
            <div class="muted setting-hint dbs-item-where">${esc(where(s))}</div>
            <div class="muted setting-hint"><span>${esc(status(l, w))}</span>${l.signed ? "" : `<span class="dbs-nopass" title="${esc(w.noPasswordHint)}">${esc(w.noPassword)}</span>`}</div>
          </div>
          <div class="setting-control"><button type="button" tabindex="-1" class="dbs-edit">${esc(w.edit)}</button></div>
        </div>`;
      })
      .join("");
    root.innerHTML = `${style}<section class="settings-section">
        <h2>${esc(w.connections)}</h2>
        <div class="settings-card">${rows || (failed ? `<p class="dbs-empty dbs-problem">${esc(w.loadFailed(failed))}</p>` : `<p class="muted dbs-empty">${esc(w.empty)}</p>`)}</div>
        <div class="dbs-after"><button type="button" class="${servers.length ? "" : "primary "}dbs-add">${esc(w.add)}</button></div>
      </section>`;
    root.querySelector<HTMLButtonElement>(".dbs-add")!.onclick = () => showForm(null);
    root.querySelectorAll<HTMLElement>(".dbs-item").forEach((item) => {
      const open = () => showForm(servers[Number(item.dataset.i)] ?? null);
      item.onclick = open;
      item.onkeydown = (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      };
    });
  };

  const backToList = async () => {
    editing = false;
    await load();
    if (live && !editing) showList();
  };

  // One connection's details, new (null) or kept.
  const showForm = (listed: Listed | null) => {
    editing = true;
    const s: Server = listed ? { ...listed.server } : { id: "", name: "", kind: "postgres", host: "", port: 5432, database: "", user: "", tls: "verify" };
    let signed = listed?.signed ?? false;

    // hint: on hovering the row; note: a line across the row under label and control, always shown.
    const row = (field: string, label: string, control: string, hint = "", note = "") =>
      `<label class="setting${note ? " dbs-noted" : ""}" data-row="${field}"${hint ? ` title="${esc(hint)}"` : ""}>
        <div class="setting-text"><div>${esc(label)}</div><div class="setting-hint dbs-problem" data-problem="${field}" hidden></div></div>
        <div class="setting-control">${control}</div>${note ? `
        <div class="muted setting-hint dbs-note">${esc(note)}</div>` : ""}
      </label>`;
    const text = (name: string, value: string, extra = "") =>
      `<input type="text" name="${name}" value="${esc(value)}" spellcheck="false" autocomplete="off"${extra}>`;
    const options = (choices: Record<string, string>, chosen: string) =>
      Object.entries(choices)
        .map(([k, t]) => `<option value="${esc(k)}"${k === chosen ? " selected" : ""}>${esc(t)}</option>`)
        .join("");

    root.innerHTML = `${style}<form class="dbs-form" autocomplete="off" novalidate>
        <div class="dbs-head">
          <button type="button" class="dbs-back" title="${esc(w.backHint)}">‹ ${esc(w.back)}</button>
          <span class="muted">/</span>
          <span class="dbs-title"></span>
        </div>
        <section class="settings-section"><div class="settings-card">
          ${row("url", w.url, text("url", "", ` placeholder="${esc(w.urlPlaceholder)}"`), w.urlHint)}
        </div></section>
        <section class="settings-section">
          <div class="settings-card">
            ${row("name", w.name, text("name", s.name, ` placeholder="${esc(w.namePlaceholder)}"`), w.nameHint)}
            ${row("kind", w.kind, `<select name="kind">${options(w.kinds, s.kind)}</select>`)}
            ${row("host", w.host, text("host", s.host), "", w.hostNote)}
            ${row("port", w.port, `<input type="number" name="port" class="dbs-narrow" value="${s.port}" min="1" max="65535" step="1">`)}
            ${row("database", w.database, text("database", s.database))}
            ${row("user", w.user, text("user", s.user))}
            ${row("password", w.password, `<input type="password" name="password" autocomplete="new-password">`, w.passwordHint)}
            ${row("tls", w.tls, `<select name="tls">${options(w.tlsChoices, s.tls)}</select>`, w.tlsHint)}
            <div class="dbs-warn" hidden>${esc(w.tlsOffWarning)}</div>
          </div>
          <div class="dbs-actions">
            <button type="button" class="dbs-test" title="${esc(w.testHint)}">${esc(w.test)}</button>
            <span class="dbs-status muted" role="status" aria-live="polite"></span>
            <span class="dbs-saved muted" role="status" aria-live="polite"></span>
            <button type="button" class="dbs-cancel">${esc(w.cancel)}</button>
            <button type="submit" class="primary dbs-save">${esc(w.save)}</button>
          </div>
        </section>
        <section class="settings-section dbs-removal" hidden><div class="settings-card">
          <div class="setting" title="${esc(w.removeHint)}">
            <div class="setting-text"><div>${esc(w.removeLabel)}</div></div>
            <div class="setting-control"><button type="button" class="dbs-remove">${esc(w.remove)}</button></div>
          </div>
        </div></section>
      </form>`;

    const form = root.querySelector<HTMLFormElement>(".dbs-form")!;
    const input = (n: string) => form.elements.namedItem(n) as HTMLInputElement;
    const select = (n: string) => form.elements.namedItem(n) as HTMLSelectElement;
    const $ = <T extends HTMLElement>(sel: string) => form.querySelector<T>(sel)!;
    const title = $<HTMLElement>(".dbs-title");
    const testButton = $<HTMLButtonElement>(".dbs-test");
    const testStatus = $<HTMLElement>(".dbs-status");
    const savedNote = $<HTMLElement>(".dbs-saved");
    const saveButton = $<HTMLButtonElement>(".dbs-save");
    const removal = $<HTMLElement>(".dbs-removal");
    const removeButton = $<HTMLButtonElement>(".dbs-remove");
    const warn = $<HTMLElement>(".dbs-warn");

    /** What changes once it is saved: the title, the password's placeholder, Remove. */
    const drawKept = () => {
      title.textContent = s.id ? s.name : w.newTitle;
      input("password").placeholder = signed ? w.passwordKept : "";
      removal.hidden = !s.id;
    };
    drawKept();

    const filled = (): Server => ({
      id: s.id,
      name: input("name").value.trim(),
      kind: select("kind").value as Server["kind"],
      host: input("host").value.trim(),
      port: Number(input("port").value),
      database: input("database").value.trim(),
      user: input("user").value.trim(),
      tls: select("tls").value as Tls,
    });
    const password = () => input("password").value || null;

    // What is missing or wrong, each said beside its field once it has been left (or filled in from a URL).
    const touched = new Set<string>();
    let saving = false;
    const problems = (): Record<string, string> => {
      const f = filled();
      const p: Record<string, string> = {};
      if (!f.host) p.host = w.required;
      if (!f.database) p.database = w.required;
      if (!f.user) p.user = w.required;
      const port = input("port").value.trim();
      if (!/^\d+$/.test(port) || f.port < 1 || f.port > 65535) p.port = port ? w.portRange : w.required;
      return p;
    };
    const check = () => {
      const p = problems();
      for (const field of ["host", "port", "database", "user"]) {
        const shown = touched.has(field) ? (p[field] ?? "") : "";
        const note = $<HTMLElement>(`[data-problem="${field}"]`);
        note.textContent = shown;
        note.hidden = !shown;
        input(field).classList.toggle("dbs-bad", !!shown);
        input(field).setAttribute("aria-invalid", String(!!shown));
      }
      const ok = Object.keys(p).length === 0;
      saveButton.disabled = !ok || saving;
      saveButton.title = ok ? "" : w.saveHint;
      // One test at a time for the same details: a second would ask for a second approval.
      testButton.disabled = !ok || testing;
      testButton.title = ok ? w.testHint : w.saveHint;
      warn.hidden = select("tls").value !== "off";
    };

    // Test: run beside typing; only the latest answer is shown, and an answer for details since changed is let go.
    let tested = 0;
    let testing = false;
    const say = (el: HTMLElement, text: string, kind: "" | "ok" | "problem" = "") => {
      el.textContent = text;
      el.classList.toggle("muted", kind === "");
      el.classList.toggle("dbs-ok", kind === "ok");
      el.classList.toggle("dbs-problem", kind === "problem");
    };
    const forgetTest = () => {
      tested++;
      testing = false;
      say(testStatus, "");
      check();
    };
    testButton.onclick = async () => {
      if (testing) return;
      const ask = ++tested;
      testing = true;
      check();
      say(testStatus, w.testing);
      try {
        const version = await pro.invoke<string>("pro_db_test", { server: filled(), password: password() });
        if (live && ask === tested) say(testStatus, `✓ ${w.works(version)}`, "ok");
      } catch (e) {
        if (live && ask === tested) say(testStatus, `✕ ${message(e)}`, "problem");
      } finally {
        if (ask === tested) testing = false;
        if (live) check();
      }
    };

    form.onsubmit = async (e) => {
      e.preventDefault();
      check();
      if (saveButton.disabled) return;
      saving = true;
      saveButton.disabled = true;
      say(savedNote, w.saving);
      const typed = password();
      try {
        const saved = await pro.invoke<Server>("pro_db_save", { server: filled(), password: typed });
        if (!live) return;
        Object.assign(s, saved);
        if (typed) signed = true;
        input("name").value = saved.name;
        input("password").value = "";
        drawKept();
        say(savedNote, w.saved);
        serversChanged();
      } catch (err) {
        if (live) say(savedNote, message(err), "problem");
      } finally {
        saving = false;
        if (live) check();
      }
    };

    form.addEventListener("input", (e) => {
      const field = (e.target as HTMLInputElement).name;
      if (field === "url") return;
      say(savedNote, "");
      // A test no longer speaks for details that changed (its answer, when it comes, is let go).
      if (field !== "name") forgetTest();
      if (field === "port") touched.add("port");
      check();
    });
    form.addEventListener("change", (e) => {
      const field = (e.target as HTMLInputElement).name;
      if (field !== "url") touched.add(field);
      check();
    });
    form.addEventListener("focusout", (e) => {
      const field = (e.target as HTMLInputElement).name;
      if (field && field !== "url") {
        touched.add(field);
        check();
      }
    });

    // A pasted URL fills in what it names; it is then cleared, as it may hold the password.
    const url = input("url");
    const urlNote = $<HTMLElement>(`[data-problem="url"]`);
    const fromUrl = () => {
      const text = url.value.trim();
      if (!text) {
        urlNote.hidden = true;
        return;
      }
      const got = parseUrl(text);
      urlNote.hidden = false;
      if (!got) {
        say(urlNote, w.urlBad, "problem");
        return;
      }
      if (got.host != null) input("host").value = got.host;
      input("port").value = String(got.port ?? 5432);
      if (got.database != null) input("database").value = got.database;
      if (got.user != null) input("user").value = got.user;
      if (got.password != null) input("password").value = got.password;
      select("tls").value = got.tls ?? "verify";
      url.value = "";
      say(urlNote, w.urlFilled);
      for (const f of ["host", "port", "database", "user"]) touched.add(f);
      say(savedNote, "");
      forgetTest();
      check();
    };
    url.addEventListener("paste", () => window.setTimeout(fromUrl, 0));
    url.addEventListener("change", fromUrl);
    url.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        fromUrl();
      }
    });

    // Remove: asked twice, in place; the second click within a while removes it.
    let sure = false;
    let unsure = 0;
    removeButton.onclick = async () => {
      if (!s.id) return;
      if (!sure) {
        sure = true;
        removeButton.textContent = w.removeSure;
        removeButton.classList.add("sure");
        unsure = window.setTimeout(() => {
          sure = false;
          removeButton.textContent = w.remove;
          removeButton.classList.remove("sure");
        }, 6000);
        return;
      }
      window.clearTimeout(unsure);
      removeButton.disabled = true;
      try {
        await pro.invoke("pro_db_remove", { id: s.id });
        serversChanged();
        if (live) await backToList();
      } catch (err) {
        if (!live) return;
        removeButton.disabled = false;
        sure = false;
        removeButton.textContent = w.remove;
        removeButton.classList.remove("sure");
        say(savedNote, message(err), "problem");
      }
    };

    $<HTMLButtonElement>(".dbs-back").onclick = () => void backToList();
    $<HTMLButtonElement>(".dbs-cancel").onclick = () => void backToList();
    // The first connection, added in the page: there is no list to go back to.
    if (adding && !servers.length) {
      $(".dbs-head").style.display = "none";
      $(".dbs-cancel").style.display = "none";
    }

    check();
    (listed ? input("name") : url).focus({ preventScroll: true });
  };

  // Connections changed elsewhere (another Settings, a tab's ⚙): the list follows; a form being filled in is left alone.
  const stopWatching = onServersChanged(() => {
    if (editing) return;
    void load().then(() => {
      if (live && !editing) showList();
    });
  });

  if (options.add) showForm(null);
  void load().then(() => {
    if (live && !editing) showList();
  });

  return {
    dispose() {
      live = false;
      stopWatching();
      root.remove();
    },
  };
}
