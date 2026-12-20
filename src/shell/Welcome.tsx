import { useEffect, useRef, useState } from "react";
import { homeDir } from "@tauri-apps/api/path";
import { formatDay, Project } from "../api";
import { t } from "../i18n";
import { useEdition } from "./edition";
import { Icon } from "./Icon";
import logo from "../../src-tauri/icons/128x128.png";

interface Props {
  version: string;
  projects: Project[];
  onOpen: (id: number) => void;
  onNew: () => void;
  onDelete: (id: number) => void;
  onAction: (id: string) => void;
  notices: { id: number; text: string }[];
}

/** A folder as people read it: the home folder as ~, forward slashes. */
function shown(path: string, home: string | null): string {
  const p = path.replace(/\\/g, "/");
  const h = home?.replace(/\\/g, "/").replace(/\/$/, "");
  return h && p.toLowerCase().startsWith(h.toLowerCase()) ? `~${p.slice(h.length)}` : p;
}

/** How many recent projects are listed before Show all. */
const RECENT_SHOWN = 6;

/** The first screen: start a project, or open a recent one; one line each, as editors list them. */
/** A project's mark: its initials on a colour of its own, the same each time. */
function Mark({ name }: { name: string }) {
  const words = name.split(/[\s_\-.]+/).filter(Boolean);
  const letters = (words.length > 1 ? words[0][0] + words[1][0] : name.slice(0, 2)).toUpperCase();
  let hue = 0;
  for (const c of name) hue = (hue * 31 + c.charCodeAt(0)) % 360;
  return (
    <span className="welcome-mark" style={{ "--hue": hue } as React.CSSProperties} aria-hidden="true">
      {letters}
    </span>
  );
}

export default function Welcome({ version, projects, onOpen, onNew, onDelete, onAction, notices }: Props) {
  const edition = useEdition();
  const [home, setHome] = useState<string | null>(null);
  useEffect(() => {
    homeDir().then(setHome, () => setHome(null));
  }, []);
  // A project taken off the list can be put back for a few seconds; it is forgotten after that,
  // or when the screen is left.
  const [gone, setGone] = useState<number[]>([]);
  // The most recent few, the rest a click away.
  const [all, setAll] = useState(false);
  const timers = useRef(new Map<number, number>());
  const forgetNow = useRef(onDelete);
  forgetNow.current = onDelete;
  useEffect(() => () => timers.current.forEach((timer, id) => (clearTimeout(timer), forgetNow.current(id))), []);
  const forget = (id: number) => {
    setGone((g) => [...g, id]);
    timers.current.set(id, window.setTimeout(() => (timers.current.delete(id), forgetNow.current(id)), 6000));
  };
  const undo = (id: number) => {
    clearTimeout(timers.current.get(id));
    timers.current.delete(id);
    setGone((g) => g.filter((x) => x !== id));
  };
  return (
    <div className="welcome">
      <div className="welcome-inner">
        <header className="welcome-head">
          <img className="welcome-logo" src={logo} alt="" width={64} height={64} />
          <h1>
            frds<span className="welcome-version">{version}{edition === "pro" ? ` ${t("app.about.editionPro")}` : ""}</span>{/* i18n-ignore: the product name */}
          </h1>
          <p className="muted">{t("app.welcome.tagline")}</p>
        </header>
        {notices.map((n) => (
          <p key={n.id} className="error">
            {n.text}
          </p>
        ))}
        <div className="welcome-cols">
          <section className="welcome-start">
            <h2>{t("app.welcome.start")}</h2>
            <button className="welcome-action main" onClick={onNew}>
              <span className="welcome-action-icon"><Icon name="folder" /></span>
              <span className="welcome-action-name">{t("app.welcome.newProject")}</span>
              <kbd>Ctrl+Shift+N</kbd>{/* i18n-ignore: a key */}
            </button>
            <button className="welcome-action" onClick={() => onAction("settings")}>
              <span className="welcome-action-icon"><Icon name="gear" /></span>
              <span className="welcome-action-name">{t("app.settings")}</span>
              <kbd>Ctrl+,</kbd>{/* i18n-ignore: a key */}
            </button>
            <button className="welcome-action" onClick={() => onAction("shortcuts")}>
              <span className="welcome-action-icon"><Icon name="keyboard" /></span>
              <span className="welcome-action-name">{t("app.shortcuts.title")}</span>
            </button>
          </section>
          {projects.length > 0 && (
            <section className="welcome-recent">
              <h2>{t("app.welcome.projects")}</h2>
              <ul>
                {(all ? projects : projects.slice(0, RECENT_SHOWN)).map((p) => {
                  if (gone.includes(p.id))
                    return (
                      <li key={p.id} className="welcome-project welcome-gone">
                        <span className="muted">{t("app.welcome.removed", p.name)}</span>
                        <button className="link" onClick={() => undo(p.id)}>
                          {t("app.welcome.undo")}
                        </button>
                      </li>
                    );
                  const where = p.folders.length === 0 ? t("app.welcome.noFolders") : shown(p.folders[0], home);
                  return (
                    <li
                      key={p.id}
                      className="welcome-project"
                      tabIndex={0}
                      role="button"
                      onClick={() => onOpen(p.id)}
                      onKeyDown={(e) => {
                        if (e.target !== e.currentTarget) return;
                        if (e.key === "Enter" || e.key === " ") (e.preventDefault(), onOpen(p.id));
                        if (e.key === "Delete") forget(p.id);
                      }}
                      title={p.folders.join("\n")}
                    >
                      <Mark name={p.name} />
                      <span className="welcome-text">
                        <span className="welcome-name">{p.name}</span>
                        <span className="welcome-where">
                          <span className="welcome-path">{"\u200e" + where}</span>
                          {p.folders.length > 1 && <span className="welcome-more">+{p.folders.length - 1}</span>}
                        </span>
                      </span>
                      <span className="welcome-when">{p.opened > 0 ? formatDay(p.opened) : ""}</span>
                      <button
                        className="welcome-forget"
                        title={t("app.welcome.forgetHint")}
                        aria-label={t("app.welcome.forget")}
                        onClick={(e) => {
                          e.stopPropagation();
                          forget(p.id);
                        }}
                      >
                        <Icon name="close" small />
                      </button>
                    </li>
                  );
                })}
              </ul>
              {projects.length > RECENT_SHOWN && (
                <button className="link welcome-all" data-recent-all={all ? "shown" : "hidden"} onClick={() => setAll((a) => !a)}>
                  {all ? t("app.welcome.fewer") : t("app.welcome.all", projects.length)}
                </button>
              )}
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
