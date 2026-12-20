import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { openDownloadPage, errorMessage, reloadWindow, Settings } from "../api";
import { LANGUAGE_NAMES, Locale, t } from "../i18n";
import { localTitle, makePageContext, onPluginsChanged, pageList, pluginList, PluginInfo, viewerList } from "../plugins/host";
import PathVariables from "./PathVariables";
import { licenceChanged, useEdition } from "./edition";
import { GLYPH_ICON, Icon, IconName } from "./Icon";

interface Props {
  settings: Settings;
  onChange: (s: Settings) => void;
  version: string;
  /** A newer frds that is out, if frds has heard of one. */
  update: string | null;
  /** The page to show, or a section of one (as menus and links name them). */
  section?: string;
  /** Show another page: kept as the tab's own, so it comes back with the tab. */
  onPage: (page: string) => void;
  /** One page alone, beside a tab (⚙): without the list of pages. */
  embedded?: boolean;
}

/** The pages, in order, each with the heading it is listed under. */
const PAGES = [
  ["appearance", "settings.appearance"],
  ["tabs", "settings.tabs"],
  ["data", "settings.datasets"],
  ["indexing", "settings.indexing"],
  ["project", "settings.project"],
  ["agents", "settings.agents"],
  ["changes", "settings.changes"],
  ["licence", "settings.pro"],
  ["plugins", "settings.plugins"],
  ["about", "settings.about"],
] as const;
type Page = (typeof PAGES)[number][0];
const PAGE_ICON: Record<Page, IconName> = { appearance: "palette", tabs: "tabs", data: "database", indexing: "search", project: "folder", agents: "agent", changes: "changes", licence: "key", plugins: "puzzle", about: "info" };
/** Sections named from outside that live on a page of another name. */
const PAGE_OF: Record<string, Page> = { pro: "plugins", cloud: "data", datasets: "data" };
/** The page last shown, for Settings opened with none named. */
let lastPage: string = "appearance";

/** Plugins' pages and viewers with settings of their own, each a page of Settings ("plugin:<plugin>/<page>"). */
function pluginPages() {
  const pages = pageList()
    .filter((p) => p.page.settings)
    .map((p) => ({ id: `plugin:${p.plugin}/${p.page.id}` as string, plugin: p.plugin, page: p.page })); // i18n-ignore: an id
  const viewers = viewerList()
    .filter((v) => v.viewer.settings)
    .map((v) => ({ id: `plugin:${v.plugin}/${v.viewer.id}` as string, plugin: v.plugin, page: { id: v.viewer.id, title: v.viewer.title, glyph: undefined as string | undefined, settings: v.viewer.settings } })); // i18n-ignore: an id
  return [...pages, ...viewers];
}

/** A plugin page's or viewer's settings, drawn by the plugin. */
function PluginSettings({ plugin, id }: { plugin: string; id: string }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const page = pluginPages().find((p) => p.plugin === plugin && p.page.id === id)?.page;
    if (!page?.settings || !host.current) return;
    let live = true;
    let handle: { dispose(): void } | null = null;
    const ctx = makePageContext(plugin, null, {
      setArg: () => undefined,
      setTitle: () => undefined,
      openFile: (path, line) => window.dispatchEvent(new CustomEvent("frds:open-file", { detail: { path, line } })),
      folders: [],
    });
    Promise.resolve(page.settings.mount(host.current, ctx)).then((h) => (live ? (handle = h) : h.dispose()));
    return () => {
      live = false;
      handle?.dispose();
    };
  }, [plugin, id]);
  return <div className="plugin-settings" ref={host} />;
}

/** A setting: its name and its control. What it does more exactly is said when it is pointed at;
 * only what it sends off this computer (`note`) is said beside it. */
function Row({ label, hint, note, children }: { label: string; hint?: string; note?: string; children: React.ReactNode }) {
  return (
    <label className="setting" title={hint}>
      <div className="setting-text">
        <div>{label}</div>
        {note && <div className="muted setting-hint">{note}</div>}
      </div>
      <div className="setting-control">{children}</div>
    </label>
  );
}

interface Licence {
  id: string;
  name: string;
  issued: string;
  expires: string | null;
  /** A subscription bought through Polar. */
  subscription: boolean;
}

/** The frds Pro licence key, which turns on the Pro plugins. */
function Pro({ onChange }: { onChange: () => void }) {
  const [licence, setLicence] = useState<Licence | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [key, setKey] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [changed, setChanged] = useState(false);
  const [busy, setBusy] = useState(false);
  const page = (manage: boolean) => invoke("open_pro_page", { manage }).catch((e) => setError(errorMessage(e)));

  // The literature library's papers, which stay the person's to take without Pro.
  const [papers, setPapers] = useState(0);
  const [kept, setKept] = useState<string | null>(null);
  useEffect(() => {
    invoke<number>("library_count").then(setPapers, () => setPapers(0));
  }, []);
  const keep = () =>
    invoke<number | null>("library_keep").then(
      (n) => n !== null && setKept(t("settings.libraryKept", n)),
      (e) => setError(errorMessage(e)),
    );

  const refresh = () =>
    invoke<{ licence: Licence | null; problem: string | null }>("licence_status")
      .then((s) => {
        setLicence(s.licence);
        setProblem(s.problem);
      })
      .catch((e) => setError(errorMessage(e)));
  useEffect(() => {
    refresh();
  }, []);

  const act = async (f: () => Promise<unknown>) => {
    setError(null);
    setBusy(true);
    try {
      await f();
      setKey("");
      setChanged(true);
      await refresh();
      licenceChanged();
      onChange();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="settings-section" id="pro">
      <div className="settings-card">
      {changed && (
        <div className="banner">
          {t("settings.pluginsChanged")}{" "}
          <button className="link" onClick={() => void reloadWindow()}>
            {t("settings.reloadNow")}
          </button>
        </div>
      )}
      {error && <div className="banner error">{error}</div>}
      {licence ? (
        <div className="pro-licence">
          <div>
            <strong>{t("settings.proLicensedTo", licence.name)}</strong>
          </div>
          <div className="muted">
            {licence.subscription ? t("settings.proSubscription", licence.issued) : t("settings.proDetails", licence.id, licence.issued, licence.expires)}
          </div>
          <div className="settings-actions">
            {licence.subscription && (
              <button className="link" onClick={() => page(true)}>
                {t("settings.proManage")}
              </button>
            )}
            <button className="link" disabled={busy} onClick={() => act(() => invoke("remove_licence"))} title={licence.subscription ? t("settings.proRemoveHint") : undefined}>
              {t("settings.proRemove")}
            </button>
          </div>
        </div>
      ) : (
        <form
          className="pro-licence"
          onSubmit={(e) => {
            e.preventDefault();
            if (key.trim()) act(() => invoke("set_licence", { key }));
          }}
        >
          {problem && <div className="error">{t("settings.proSaved", problem)}</div>}
          <textarea
            className="mono"
            rows={3}
            spellCheck={false}
            aria-label={t("settings.proKey")}
            placeholder={t("settings.proKey")}
            value={key}
            onChange={(e) => setKey(e.target.value)}
          />
          <div className="settings-actions">
            <button type="submit" disabled={!key.trim() || busy}>
              {busy ? t("settings.proActivating") : t("settings.proActivate")}
            </button>
            <button type="button" className="link" onClick={() => page(false)}>
              {t("settings.proBuy")}
            </button>
            {problem && (
              <button type="button" className="link" onClick={() => page(true)}>
                {t("settings.proManage")}
              </button>
            )}
            {/* A saved key that grants nothing (ended, removed at Polar, not checked for a while) can still be removed. */}
            {problem && (
              <button type="button" className="link" disabled={busy} onClick={() => act(() => invoke("remove_licence"))} title={t("settings.proRemoveHint")}>
                {t("settings.proRemove")}
              </button>
            )}
          </div>
        </form>
      )}
      {!licence && papers > 0 && (
        <div className="pro-licence">
          <div>{t("settings.libraryKeep", papers)}</div>
          <div className="settings-actions">
            <button onClick={keep}>{t("settings.libraryExport")}</button>
          </div>
          {kept && <div className="muted">{kept}</div>}
        </div>
      )}
      </div>
    </section>
  );
}

/** Agents: frds's tools for AI agents (and, with frds Pro, Blueprint's) over MCP, at an address on this computer, while frds is open. */
function Agents({ settings, set }: { settings: Settings; set: <K extends keyof Settings>(key: K, value: Settings[K]) => void }) {
  const [status, setStatus] = useState<{ address: string | null; problem: string | null }>({ address: null, problem: null });
  const [copied, setCopied] = useState(false);
  useEffect(() => {
    // frds starts or stops listening on a thread of its own: ask again a moment after a change.
    const ask = () => invoke<{ address: string | null; problem: string | null }>("blueprint_status").then(setStatus).catch(() => {});
    ask();
    const again = setTimeout(ask, 600);
    return () => clearTimeout(again);
  }, [settings.agents, settings.agentsPort]);
  return (
    <>
    <p className="muted settings-intro">{t("settings.agentsIntro")}</p>
    <section className="settings-section" id="agents">
      <div className="settings-card">
      <Row label={t("settings.agentsOn")} note={t("settings.agentsOnHint")}>
        <input type="checkbox" checked={settings.agents} onChange={(e) => set("agents", e.target.checked)} />
      </Row>
      <Row label={t("settings.agentsPort")} hint={t("settings.agentsPortHint")}>
        <NumberBox min={1024} max={65535} value={settings.agentsPort} onCommit={(n) => set("agentsPort", Math.min(65535, Math.max(1024, n || 6767)))} />
      </Row>
      {settings.agents && status.address && (
        <div className="setting">
          <div className="setting-text">
            <div>{t("settings.agentsAddress")}</div>
            <div className="muted setting-hint">{t("settings.agentsAddressHint")}</div>
          </div>
          <div className="setting-control">
            <span className="mono selectable">{status.address}</span>{" "}
            <button
              className="link"
              onClick={() =>
                void navigator.clipboard.writeText(status.address ?? "").then(() => {
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1500);
                })
              }
            >
              {copied ? t("settings.agentsCopied") : t("settings.agentsCopy")}
            </button>
          </div>
        </div>
      )}
      {settings.agents && status.problem && <div className="banner error">{t("settings.agentsProblem", settings.agentsPort, status.problem)}</div>}
      </div>
    </section>
    </>
  );
}

function Plugins({ onLicence }: { onLicence: () => void }) {
  const edition = useEdition();
  const [list, setList] = useState<PluginInfo[]>([]);
  const [folder, setFolder] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [changed, setChanged] = useState(false);
  const loaded = new Map(pluginList().map((p) => [p.id, p]));

  const refresh = () =>
    invoke<PluginInfo[]>("list_plugins")
      .then(setList)
      .catch((e) => setError(errorMessage(e)));
  useEffect(() => {
    refresh();
    invoke<string>("plugin_folder").then(setFolder).catch(() => {});
  }, []);

  const act = async (f: () => Promise<unknown>) => {
    setError(null);
    try {
      await f();
      setChanged(true);
      await refresh();
    } catch (e) {
      setError(errorMessage(e));
    }
  };

  const isPro = (p: PluginInfo) => p.id.startsWith("frds.pro.");
  // A Pro plugin is listed under frds Pro, which says once what it needs; without a licence its
  // switch cannot be turned on, rather than turning on to nothing.
  const locked = (p: PluginInfo) => isPro(p) && edition !== "pro";
  const row = (p: PluginInfo) => {
    const failed = loaded.get(p.id)?.error;
    const preview = /preview/i.test(p.name);
    const name = p.name.replace(/\s*\(frds Pro[^)]*\)\s*$/i, "");
    return (
      <tr key={`${p.id}-${p.source}`}>
        <td>
          <div title={`${p.id} ${p.version}`}>
            <strong>{name}</strong>
            {preview && <span className="badge">{t("settings.pluginPreview")}</span>}
            {p.source === "user" && <span className="badge">{t("settings.pluginInstalled")}</span>}
          </div>
          <div className="muted plugin-desc" title={p.description}>{p.description}</div>
          {p.problem && !locked(p) && <div className="error">{p.problem}</div>}
          {failed && <div className="error">{t("settings.pluginFailed", failed)}</div>}
        </td>
        <td className="plugin-actions">
          {/* A locked switch takes a click to where the licence is entered. */}
          <input
            type="checkbox"
            onClickCapture={locked(p) ? onLicence : undefined}
            aria-label={t("settings.pluginEnabled")}
            title={locked(p) ? t("settings.pluginNeedsLicence") : t("settings.pluginEnabled")}
            checked={p.enabled && !locked(p)}
            disabled={locked(p)}
            onChange={(e) => act(() => invoke("set_plugin_enabled", { id: p.id, enabled: e.target.checked }))}
          />
          {p.source === "user" && (
            <button className="link" onClick={() => act(() => invoke("uninstall_plugin", { id: p.id }))}>
              {t("settings.remove")}
            </button>
          )}
        </td>
      </tr>
    );
  };

  return (
    <section className="settings-section" id="plugins">
      <div className="settings-card">
      {changed && (
        <div className="banner">
          {t("settings.pluginsChanged")}{" "}
          <button className="link" onClick={() => void reloadWindow()}>
            {t("settings.reloadNow")}
          </button>
        </div>
      )}
      {error && <div className="banner error">{error}</div>}
      <div className="plugin-group pro">
        <h3>
          <span className="badge badge-pro">Pro</span> {t("settings.pluginsPro")}{/* i18n-ignore: the edition's name */}
          {edition !== "pro" && (
            <button className="link plugin-licence" onClick={onLicence}>
              {t("settings.enterLicence")}
            </button>
          )}
        </h3>
        <table className="plugin-table">
          <tbody>{list.filter(isPro).map(row)}</tbody>
        </table>
      </div>
      <div className="plugin-group">
        <h3>{t("settings.pluginsBuiltIn")}</h3>
        <table className="plugin-table">
          <tbody>{list.filter((p) => !isPro(p)).map(row)}</tbody>
        </table>
      </div>
      <div className="settings-actions">
        <button
          onClick={async () => {
            const dir = await open({ directory: true, title: t("settings.choosePluginFolder") });
            if (typeof dir === "string") act(() => invoke("install_plugin", { from: dir }));
          }}
        >
          {t("settings.installPlugin")}
        </button>
        {folder && (
          <span className="muted mono selectable" title={t("settings.pluginFolderHint")}>
            {folder}
          </span>
        )}
      </div>
      </div>
    </section>
  );
}

/** A choice among a few, all in view: one button each, the one chosen marked. */
function Segmented({ name, value, options, onChange }: { name: string; value: string; options: [string, string][]; onChange: (v: string) => void }) {
  return (
    <span className="segmented-control" role="radiogroup" data-setting={name}>
      {options.map(([v, label]) => (
        <button key={v} type="button" role="radio" aria-checked={v === value} className={v === value ? "on" : ""} onClick={() => onChange(v)}>
          {label}
        </button>
      ))}
    </span>
  );
}

/** A number box that saves what is typed on Enter or on leaving it, not at each key, so a
 * value limited when saved does not jump while it is typed. */
function NumberBox({ value, onCommit, ...rest }: { value: number; onCommit: (n: number) => void; min?: number; max?: number; step?: number; disabled?: boolean }) {
  const [text, setText] = useState<string | null>(null);
  const commit = () => {
    if (text === null) return;
    setText(null);
    if (text.trim() !== "" && Number(text) !== value) onCommit(Number(text));
  };
  // What is typed is saved too when the settings close before the box is left.
  const last = useRef(commit);
  last.current = commit;
  useEffect(() => () => last.current(), []);
  return (
    <input
      type="number"
      {...rest}
      value={text ?? String(value)}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit();
        if (e.key === "Escape") setText(null);
      }}
    />
  );
}

export default function SettingsView({ settings, onChange, version, update, section, onPage, embedded }: Props) {
  // Settings are kept as they are changed; a word says so, then goes.
  const [saved, setSaved] = useState(0);
  useEffect(() => {
    if (!saved) return;
    const timer = window.setTimeout(() => setSaved(0), 1600);
    return () => clearTimeout(timer);
  }, [saved]);
  const set = <K extends keyof Settings>(key: K, value: Settings[K]) => (onChange({ ...settings, [key]: value }), setSaved(Date.now()));
  const edition = useEdition();
  const [skip, setSkip] = useState(settings.skipFolders.join(", "));
  const [pluginsShown, setPluginsShown] = useState(0);
  useEffect(() => setSkip(settings.skipFolders.join(", ")), [settings.skipFolders]);

  const [, plugged] = useState(0);
  useEffect(() => onPluginsChanged(() => plugged((n) => n + 1)), []);
  const own = pluginPages();
  const page: string =
    PAGES.find((p) => p[0] === section)?.[0] ?? PAGE_OF[section ?? ""] ?? own.find((p) => p.id === section)?.id ?? lastPage;
  lastPage = page;
  const pluginShown = own.find((p) => p.id === page);
  // A section within a page (the licence, on the plugins page) is brought into view.
  useEffect(() => {
    if (section && section !== page) document.getElementById(section)?.scrollIntoView();
  }, [section, page]);

  return (
    <div className={`settings-view${embedded ? " embedded" : ""}`}>
      {!embedded && (
        <nav className="settings-pages" aria-label={t("app.settings")}>
          {PAGES.map(([id, label]) => (
            <button key={id} className={id === page ? "on" : ""} aria-current={id === page ? "page" : undefined} onClick={() => onPage(id)}>
              <Icon name={PAGE_ICON[id]} />
              {t(label)}
            </button>
          ))}
          {own.length > 0 && <hr />}
          {own.map((p) => (
            <button key={p.id} className={p.id === page ? "on" : ""} aria-current={p.id === page ? "page" : undefined} onClick={() => onPage(p.id)}>
              {p.page.glyph && GLYPH_ICON[p.page.glyph] ? <Icon name={GLYPH_ICON[p.page.glyph]} /> : p.page.glyph ? <span className="nav-glyph">{p.page.glyph}</span> : <Icon name="file" />}
              {localTitle(p.page)}
            </button>
          ))}
        </nav>
      )}
      <div className="settings-page">
      <div className={`settings-saved${saved ? " on" : ""}`} aria-live="polite">
        {saved ? <><Icon name="check" small /> {t("settings.saved")}</> : null}
      </div>
      {!embedded && <h1 className="settings-title">{pluginShown ? localTitle(pluginShown.page) : t(PAGES.find((x) => x[0] === page)?.[1] ?? "app.settings")}</h1>}
      {pluginShown && (
        <section className="settings-section">
          <div className="settings-card">
          <PluginSettings key={pluginShown.id} plugin={pluginShown.plugin} id={pluginShown.page.id} />
          </div>
        </section>
      )}
      {page === "appearance" && (
      <section className="settings-section">
        <div className="settings-card">
        <Row label={t("settings.language")} hint={t("settings.languageHint")}>
          <select value={settings.language} onChange={(e) => set("language", e.target.value as Settings["language"])}>
            <option value="system">{t("settings.languageSystem")}</option>
            {(Object.keys(LANGUAGE_NAMES) as Locale[]).map((l) => (
              <option key={l} value={l}>
                {LANGUAGE_NAMES[l]}
              </option>
            ))}
          </select>
        </Row>
        <Row label={t("settings.theme")}>
          <select value={settings.theme} onChange={(e) => set("theme", e.target.value as Settings["theme"])}>
            <option value="system">{t("settings.themeSystem")}</option>
            <option value="light">{t("settings.themeLight")}</option>
            <option value="dark">{t("settings.themeDark")}</option>
          </select>
        </Row>
        <Row label={t("settings.textSize")} hint={t("settings.textSizeHint")}>
          <NumberBox
            min={10}
            max={20}
            value={settings.fontSize}
            onCommit={(n) => set("fontSize", n || 13)}
          />
        </Row>
        <Row label={t("settings.fileIcons")} hint={t("settings.fileIconsHint")}>
          <input type="checkbox" checked={settings.fileIcons} onChange={(e) => set("fileIcons", e.target.checked)} />
        </Row>
        <Row label={t("settings.wrapLines")} hint={t("settings.wrapLinesHint")}>
          <input type="checkbox" checked={settings.wrapLines} onChange={(e) => set("wrapLines", e.target.checked)} />
        </Row>
        <Row label={t("settings.dataInMargin")} hint={t("settings.dataInMarginHint")}>
          <input type="checkbox" checked={settings.dataInMargin} onChange={(e) => set("dataInMargin", e.target.checked)} />
        </Row>
        <Row label={t("settings.showHidden")} hint={t("settings.showHiddenHint")}>
          <input
            type="checkbox"
            checked={settings.showHiddenFiles}
            onChange={(e) => set("showHiddenFiles", e.target.checked)}
          />
        </Row>
        </div>
      </section>
      )}
      {page === "appearance" && (
      <section className="settings-section">
        <h2>{t("settings.rail")}</h2>
        <div className="settings-card">
        <Row label={t("settings.railLabels")}>
          <input type="checkbox" data-setting="railLabels" checked={settings.railLabels !== "icons"} onChange={(e) => set("railLabels", e.target.checked ? "names" : "icons")} />
        </Row>
        <Row label={t("settings.railSize")}>
          <Segmented
            name="railSize"
            value={settings.railSize}
            options={[["compact", t("settings.railCompact")], ["normal", t("settings.railNormal")], ["large", t("settings.railLarge")]]}
            onChange={(v) => set("railSize", v as Settings["railSize"])}
          />
        </Row>
        </div>
      </section>
      )}
      {page === "appearance" && (
      <section className="settings-section" title={t("settings.statusBarHint")}>
        <h2>{t("settings.statusBar")}</h2>
        <div className="settings-card">
        {(
          [
            ["statusCpu", "settings.statusCpu"],
            ["statusMemory", "settings.statusMemory"],
            ["statusDiskIo", "settings.statusDiskIo"],
            ["statusDiskFree", "settings.statusDiskFree"],
          ] as const
        ).map(([key, label]) => (
          <Row key={key} label={t(label)}>
            <input type="checkbox" checked={settings[key]} onChange={(e) => set(key, e.target.checked)} />
          </Row>
        ))}
        </div>
      </section>
      )}

      {page === "tabs" && (
      <section className="settings-section">
        <div className="settings-card">
        <Row label={t("settings.startup")} hint={t("settings.startupHint")}>
          <select value={settings.startup} onChange={(e) => set("startup", e.target.value as Settings["startup"])}>
            <option value="restore">{t("settings.startupRestore")}</option>
            <option value="fresh">{t("settings.startupFresh")}</option>
          </select>
        </Row>
        {/* On a Mac, closing the window always hides it, as Mac apps do. */}
        {!navigator.userAgent.includes("Mac") && (
          <Row label={t("settings.onClose")} hint={t("settings.onCloseHint")}>
            <select value={settings.onClose} onChange={(e) => set("onClose", e.target.value as Settings["onClose"])}>
              <option value="ask">{t("settings.onCloseAsk")}</option>
              <option value="quit">{t("settings.onCloseQuit")}</option>
              <option value="tray">{t("settings.onCloseTray")}</option>
            </select>
          </Row>
        )}
        <Row label={t("settings.checkUpdates")} note={t("settings.checkUpdatesHint")}>
          <input type="checkbox" checked={settings.checkUpdates} onChange={(e) => set("checkUpdates", e.target.checked)} />
        </Row>
        <Row label={t("settings.previewTabs")} hint={t("settings.previewTabsHint")}>
          <input type="checkbox" checked={settings.previewTabs} onChange={(e) => set("previewTabs", e.target.checked)} />
        </Row>
        <Row label={t("settings.maxTabs")} hint={t("settings.maxTabsHint")}>
          <NumberBox
            min={2}
            max={50}
            value={settings.maxTabs}
            onCommit={(n) => set("maxTabs", n || 12)}
          />
        </Row>
        </div>
      </section>
      )}

      {page === "data" && (
      <>
      <section className="settings-section" id="datasets">
        <div className="settings-card">
        <Row label={t("settings.largeFile")} hint={t("settings.largeFileHint")}>
          <NumberBox
            min={1}
            step={256}
            value={settings.largeFileMb}
            onCommit={(n) => set("largeFileMb", n || 1024)}
          />
        </Row>
        <Row label={t("settings.overviewRows")} hint={t("settings.overviewRowsHint")}>
          <NumberBox
            min={1000}
            step={100000}
            value={settings.overviewRows}
            onCommit={(n) => set("overviewRows", Math.round(n) || 200000)}
          />
        </Row>
        <Row label={t("settings.typeColours")} hint={t("settings.typeColoursHint")}>
          <input type="checkbox" checked={settings.typeColours} onChange={(e) => set("typeColours", e.target.checked)} />
        </Row>
        <Row label={t("settings.memory")} hint={t("settings.memoryHint")}>
          <NumberBox
            min={0}
            step={1}
            value={Math.round(settings.memoryMb / 1024)}
            onCommit={(n) => set("memoryMb", Math.max(0, Math.round(n || 0)) * 1024)}
          />
        </Row>
        </div>
      </section>
      <section className="settings-section" id="cloud">
        <h2>{t("settings.cloud")}</h2>
        <div className="settings-card">
        <Row label={t("settings.cloudOnly")} hint={t("settings.cloudOnlyHint")}>
          <select value={settings.cloudFiles} onChange={(e) => set("cloudFiles", e.target.value as Settings["cloudFiles"])}>
            <option value="ask">{t("settings.cloudAsk")}</option>
            <option value="open">{t("settings.cloudOpen")}</option>
            <option value="never">{t("settings.cloudNever")}</option>
          </select>
        </Row>
        </div>
      </section>
      </>
      )}

      {page === "indexing" && (
      <section className="settings-section">
        <div className="settings-card">
        <Row label={t("settings.watchFolders")} hint={t("settings.watchFoldersHint")}>
          <input type="checkbox" checked={settings.watchFolders} onChange={(e) => set("watchFolders", e.target.checked)} />
        </Row>
        <Row label={t("settings.rescanMinutes")} hint={t("settings.rescanMinutesHint")}>
          <NumberBox
            min={0}
            max={1440}
            value={settings.rescanMinutes}
            onCommit={(n) => set("rescanMinutes", n || 0)}
          />
        </Row>
        <Row label={t("settings.indexContents")} hint={t("settings.indexContentsHint")}>
          <input type="checkbox" checked={settings.indexContents} onChange={(e) => set("indexContents", e.target.checked)} />
        </Row>
        <Row label={t("settings.searchComments")} hint={t("settings.searchCommentsHint")}>
          <input type="checkbox" checked={settings.searchComments} onChange={(e) => set("searchComments", e.target.checked)} />
        </Row>
        <Row label={t("settings.maxIndexMb")} hint={t("settings.maxIndexMbHint")}>
          <NumberBox
            min={1}
            max={100}
            value={settings.maxIndexMb}
            onCommit={(n) => set("maxIndexMb", n || 5)}
          />
        </Row>
        <Row label={t("settings.skipFolders")} hint={t("settings.skipFoldersHint")}>
          <input
            className="wide"
            placeholder="node_modules, .venv, archive" // i18n-ignore: folder names
            value={skip}
            onChange={(e) => setSkip(e.target.value)}
            onBlur={() =>
              set(
                "skipFolders",
                skip
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean),
              )
            }
          />
        </Row>
        </div>
      </section>
      )}

      {page === "project" && (
      <section className="settings-section" id="project">
        <div className="settings-card">
        <Row
          label={t("settings.resolveWithComputer")}
          hint={t("settings.resolveWithComputerHint")}
        >
          <input
            type="checkbox"
            checked={settings.resolveWithComputer}
            onChange={(e) => set("resolveWithComputer", e.target.checked)}
          />
        </Row>
        <PathVariables />
        </div>
      </section>
      )}

      {page === "agents" && <Agents settings={settings} set={set} />}

      {page === "changes" && (
      <>
      <p className="muted settings-intro">{t("settings.changesIntro")}</p>
      <section className="settings-section" id="changes">
        <div className="settings-card">
        <Row label={t("settings.markOnConnect")} hint={t("settings.markOnConnectHint")}>
          <input type="checkbox" checked={settings.markOnConnect} onChange={(e) => set("markOnConnect", e.target.checked)} />
        </Row>
        </div>
      </section>
      <section className="settings-section">
        <h2>{t("settings.markDatasetsSection")}</h2>
        <div className="settings-card">
        <Row label={t("settings.markDatasets")} hint={t("settings.markDatasetsHint")}>
          <select value={settings.markDatasets} onChange={(e) => set("markDatasets", e.target.value as Settings["markDatasets"])}>
            <option value="off">{t("settings.markDatasetsOff")}</option>
            <option value="columns">{t("settings.markDatasetsColumns")}</option>
            <option value="rows">{t("settings.markDatasetsRows")}</option>
          </select>
        </Row>
        <Row label={t("settings.markLargestMb")} hint={t("settings.markLargestMbHint")}>
          <NumberBox min={0} max={1048576} disabled={settings.markDatasets === "off"} value={settings.markLargestMb} onCommit={(n) => set("markLargestMb", Math.max(0, Math.round(n || 0)))} />
        </Row>
        <Row label={t("settings.markPace")} hint={t("settings.markPaceHint")}>
          <select value={settings.markPace} disabled={settings.markDatasets === "off" && !settings.markDataCopies} onChange={(e) => set("markPace", e.target.value as Settings["markPace"])}>
            <option value="gentle">{t("settings.markPaceGentle")}</option>
            <option value="normal">{t("settings.markPaceNormal")}</option>
          </select>
        </Row>
        </div>
      </section>
      <section className="settings-section">
        <h2>{t("settings.markCopiesSection")}</h2>
        <div className="settings-card">
        <Row label={t("settings.markCopies")} hint={t("settings.markCopiesHint")}>
          <input type="checkbox" checked={settings.markDataCopies} onChange={(e) => set("markDataCopies", e.target.checked)} />
        </Row>
        <Row label={t("settings.markCopyMb")} hint={t("settings.markCopyMbHint")}>
          <NumberBox min={1} max={1048576} disabled={!settings.markDataCopies} value={settings.markCopyMb} onCommit={(n) => set("markCopyMb", Math.max(1, Math.round(n || 256)))} />
        </Row>
        <Row label={t("settings.markCopiesMb")} hint={t("settings.markCopiesMbHint")}>
          <NumberBox min={1} max={1048576} value={settings.markCopiesMb} onCommit={(n) => set("markCopiesMb", Math.max(1, Math.round(n || 1024)))} />
        </Row>
        </div>
      </section>
      </>
      )}

      {page === "licence" && <Pro onChange={() => setPluginsShown((n) => n + 1)} />}

      {page === "plugins" && (
      <>
      <Plugins key={pluginsShown} onLicence={() => onPage?.("licence")} />
      </>
      )}

      {page === "about" && (
      <section className="settings-section" id="about">
        <div className="settings-card">
        <p>
          <strong>frds</strong>{" "}{/* i18n-ignore: the app name */}
          <button className="link" onClick={() => onPage?.("licence")}>
            {t(edition === "pro" ? "app.about.editionPro" : "app.about.edition")}
          </button>{" "}
          {version}{/* i18n-ignore: the app name */}
        </p>
        {update && (
          <p>
            {t("app.status.update", update)}{" "}
            <button className="link" onClick={() => void openDownloadPage().catch(() => {})}>
              {t("settings.updateOpen")}
            </button>
          </p>
        )}
        <p>{t("app.about.purpose")}</p>
        <p className="muted">{t("app.about.licence")}</p>
        <p className="muted">{t("settings.thirdParty")}</p>
        </div>
      </section>
      )}
      </div>
    </div>
  );
}
