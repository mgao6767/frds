import { useEffect, useState } from "react";
import { homeDir } from "@tauri-apps/api/path";
import { formatDate, Project } from "../api";
import { t } from "../i18n";
import { useEdition } from "./edition";
import { Icon } from "./Icon";

interface Props {
  version: string;
  projects: Project[];
  onOpen: (id: number) => void;
  onNew: () => void;
  onDelete: (id: number) => void;
  notices: { id: number; text: string }[];
}

/** A folder as people read it: the home folder as ~, forward slashes. */
function shown(path: string, home: string | null): string {
  const p = path.replace(/\\/g, "/");
  const h = home?.replace(/\\/g, "/").replace(/\/$/, "");
  return h && p.toLowerCase().startsWith(h.toLowerCase()) ? `~${p.slice(h.length)}` : p;
}

/** The first screen: start a project, or open a recent one; one line each, as editors list them. */
export default function Welcome({ version, projects, onOpen, onNew, onDelete, notices }: Props) {
  const edition = useEdition();
  const [home, setHome] = useState<string | null>(null);
  useEffect(() => {
    homeDir().then(setHome, () => setHome(null));
  }, []);
  return (
    <div className="welcome">
      <div className="welcome-inner">
        <header className="welcome-head">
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
            <button className="welcome-action" onClick={onNew}>
              <Icon name="folder" />
              {t("app.welcome.newProject")}
            </button>
          </section>
          {projects.length > 0 && (
            <section className="welcome-recent">
              <h2>{t("app.welcome.projects")}</h2>
              <ul>
                {projects.map((p) => {
                  const where = p.folders.length === 0 ? t("app.welcome.noFolders") : shown(p.folders[0], home);
                  return (
                    <li key={p.id} className="welcome-project" onClick={() => onOpen(p.id)} title={p.folders.join("\n")}>
                      <span className="welcome-name">{p.name}</span>
                      <span className="welcome-path">{"\u200e" + where}</span>
                      {p.folders.length > 1 && <span className="welcome-more">+{p.folders.length - 1}</span>}
                      <span className="welcome-when">{p.opened > 0 ? formatDate(p.opened) : ""}</span>
                      <button
                        className="welcome-forget"
                        title={t("app.welcome.forgetHint")}
                        aria-label={t("app.welcome.forget")}
                        onClick={(e) => {
                          e.stopPropagation();
                          onDelete(p.id);
                        }}
                      >
                        <Icon name="close" small />
                      </button>
                    </li>
                  );
                })}
              </ul>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
