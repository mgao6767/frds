import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { errorMessage, Settings } from "../api";
import { LANGUAGE_NAMES, Locale, t } from "../i18n";
import { pluginList, PluginInfo } from "../plugins/host";
import PathVariables from "./PathVariables";

interface Props {
  settings: Settings;
  onChange: (s: Settings) => void;
  version: string;
  section?: string;
}

function Row({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="setting">
      <div className="setting-text">
        <div>{label}</div>
        {hint && <div className="muted setting-hint">{hint}</div>}
      </div>
      <div className="setting-control">{children}</div>
    </label>
  );
}

function Plugins() {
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

  return (
    <section className="settings-section" id="plugins">
      <h2>Plugins</h2>
      <p className="muted">
        Viewers and syntax highlighting come from plugins, so they can be updated without reinstalling frds. A newer
        copy in your plugin folder replaces the one shipped with the app.
      </p>
      {changed && (
        <div className="banner">
          Plugin changes take effect after a reload.{" "}
          <button className="link" onClick={() => location.reload()}>
            Reload now
          </button>
        </div>
      )}
      {error && <div className="banner error">{error}</div>}
      <table className="plugin-table">
        <tbody>
          {list.map((p) => {
            const failed = loaded.get(p.id)?.error;
            return (
              <tr key={`${p.id}-${p.source}`}>
                <td>
                  <div>
                    <strong>{p.name}</strong> <span className="muted">{p.version}</span>{" "}
                    <span className="badge">{p.source === "builtin" ? "shipped" : "installed"}</span>
                  </div>
                  <div className="muted">{p.description}</div>
                  {p.problem && <div className="error">{p.problem}</div>}
                  {failed && <div className="error">Failed to start: {failed}</div>}
                  <div className="muted mono setting-hint">{p.id}</div>
                </td>
                <td className="plugin-actions">
                  <label>
                    <input
                      type="checkbox"
                      checked={p.enabled}
                      onChange={(e) => act(() => invoke("set_plugin_enabled", { id: p.id, enabled: e.target.checked }))}
                    />{" "}
                    Enabled
                  </label>
                  {p.source === "user" && (
                    <button className="link" onClick={() => act(() => invoke("uninstall_plugin", { id: p.id }))}>
                      Remove
                    </button>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="settings-actions">
        <button
          onClick={async () => {
            const dir = await open({ directory: true, title: "Choose a plugin folder (it has a manifest.json)" });
            if (typeof dir === "string") act(() => invoke("install_plugin", { from: dir }));
          }}
        >
          Install plugin from folder…
        </button>
        {folder && (
          <span className="muted mono selectable" title="Plugins are copied here">
            {folder}
          </span>
        )}
      </div>
    </section>
  );
}

export default function SettingsView({ settings, onChange, version, section }: Props) {
  const set = <K extends keyof Settings>(key: K, value: Settings[K]) => onChange({ ...settings, [key]: value });
  const [skip, setSkip] = useState(settings.skipFolders.join(", "));
  useEffect(() => setSkip(settings.skipFolders.join(", ")), [settings.skipFolders]);

  useEffect(() => {
    if (section) document.getElementById(section)?.scrollIntoView();
  }, [section]);

  return (
    <div className="settings-view">
      <section className="settings-section">
        <h2>Appearance</h2>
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
        <Row label="Theme">
          <select value={settings.theme} onChange={(e) => set("theme", e.target.value as Settings["theme"])}>
            <option value="system">Follow the system</option>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </Row>
        <Row label="Text size" hint="Also Ctrl + and Ctrl −">
          <input
            type="number"
            min={10}
            max={20}
            value={settings.fontSize}
            onChange={(e) => set("fontSize", Number(e.target.value) || 13)}
          />
        </Row>
        <Row label="File icons" hint="Icons from Material Icon Theme (MIT licence)">
          <input type="checkbox" checked={settings.fileIcons} onChange={(e) => set("fileIcons", e.target.checked)} />
        </Row>
        <Row label="Show hidden files" hint="Files and folders whose names start with a dot">
          <input
            type="checkbox"
            checked={settings.showHiddenFiles}
            onChange={(e) => set("showHiddenFiles", e.target.checked)}
          />
        </Row>
      </section>

      <section className="settings-section">
        <h2>Tabs</h2>
        <Row label="Preview tabs" hint="A single click shows a file in a tab that the next single click replaces">
          <input type="checkbox" checked={settings.previewTabs} onChange={(e) => set("previewTabs", e.target.checked)} />
        </Row>
        <Row label="Most open tabs" hint="The oldest tab closes when another opens; each open dataset uses memory">
          <input
            type="number"
            min={2}
            max={50}
            value={settings.maxTabs}
            onChange={(e) => set("maxTabs", Number(e.target.value) || 12)}
          />
        </Row>
        <Row label="Compute column statistics automatically" hint="For datasets up to this many rows; larger ones on request">
          <input
            type="number"
            min={0}
            step={100000}
            value={settings.autoStatsRows}
            onChange={(e) => set("autoStatsRows", Number(e.target.value) || 0)}
          />
        </Row>
      </section>

      <section className="settings-section">
        <h2>Indexing and search</h2>
        <Row label="Watch folders for changes" hint="Update the index as soon as files change">
          <input type="checkbox" checked={settings.watchFolders} onChange={(e) => set("watchFolders", e.target.checked)} />
        </Row>
        <Row label="Rescan every (minutes)" hint="0 turns the periodic rescan off; Index ▸ Rescan works any time">
          <input
            type="number"
            min={0}
            max={1440}
            value={settings.rescanMinutes}
            onChange={(e) => set("rescanMinutes", Number(e.target.value) || 0)}
          />
        </Row>
        <Row label="Search inside files" hint="Index the text of scripts, notes, text files and PDFs">
          <input type="checkbox" checked={settings.indexContents} onChange={(e) => set("indexContents", e.target.checked)} />
        </Row>
        <Row label="Search comments" hint="Let words match in scripts' comments. comment: searches them either way">
          <input type="checkbox" checked={settings.searchComments} onChange={(e) => set("searchComments", e.target.checked)} />
        </Row>
        <Row label="Largest file to read (MB)" hint="Bigger text files are listed by name only">
          <input
            type="number"
            min={1}
            max={100}
            value={settings.maxIndexMb}
            onChange={(e) => set("maxIndexMb", Number(e.target.value) || 5)}
          />
        </Row>
        <Row label="Folders to skip" hint="Comma-separated names, skipped wherever they appear">
          <input
            className="wide"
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
      </section>

      <section className="settings-section">
        <h2>Cloud files</h2>
        <Row
          label="Files that are only in the cloud"
          hint="OneDrive, Dropbox and iCloud keep some files online only. frds never reads them while indexing."
        >
          <select value={settings.cloudFiles} onChange={(e) => set("cloudFiles", e.target.value as Settings["cloudFiles"])}>
            <option value="ask">Ask before downloading</option>
            <option value="open">Download when opened</option>
            <option value="never">Never download</option>
          </select>
        </Row>
      </section>

      <section className="settings-section" id="project">
        <h2>This project: path variables</h2>
        <p className="muted">
          Scripts often build paths from a macro or variable set elsewhere, such as <code>global root</code> in a master
          do-file. Give each one the folder it stands for on this computer and links through it resolve. frds never runs
          your scripts to find out.
        </p>
        <Row
          label="Use this computer's details to work out paths"
          hint="Answers c(username), c(hostname), `: env X', os.getenv, Path.home(), ~ and similar from this computer, so a master do-file's branch for this computer is followed. Scripts are only read, never run."
        >
          <input
            type="checkbox"
            checked={settings.resolveWithComputer}
            onChange={(e) => set("resolveWithComputer", e.target.checked)}
          />
        </Row>
        <PathVariables />
      </section>

      <Plugins />

      <section className="settings-section" id="about">
        <h2>About</h2>
        <p>
          <strong>frds</strong> {version}
        </p>
        <p className="muted">
          A read-only file browser for research projects: datasets, code, papers and how they connect. frds never changes
          your files.
        </p>
        <p className="muted">
          Third-party: DuckDB (MIT), pdf.js (Apache 2.0), marked (MIT), DOMPurify (Apache 2.0), Material Icon Theme
          icons (MIT), Glide Data Grid (MIT), React Flow (MIT).
        </p>
      </section>
    </div>
  );
}
