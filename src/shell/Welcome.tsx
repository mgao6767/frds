import { formatDate, Project } from "../api";
import { t } from "../i18n";
import { useEdition } from "./edition";

interface Props {
  version: string;
  projects: Project[];
  onOpen: (id: number) => void;
  onNew: () => void;
  onDelete: (id: number) => void;
  notices: { id: number; text: string }[];
}

/** The first screen: recent projects, or how to start one. */
export default function Welcome({ version, projects, onOpen, onNew, onDelete, notices }: Props) {
  const edition = useEdition();
  return (
    <div className="welcome">
      <h1>
        frds <span className="muted version">{version}{edition === "pro" ? ` ${t("app.about.editionPro")}` : ""}</span>{/* i18n-ignore: the product name */}
      </h1>
      <p>{t("app.welcome.tagline")}</p>
      {notices.map((n) => (
        <p key={n.id} className="error">
          {n.text}
        </p>
      ))}
      {projects.length > 0 && (
        <div className="welcome-projects">
          <div className="sidebar-title">{t("app.welcome.projects")}</div>
          {projects.map((p) => (
            <div key={p.id} className="welcome-project" onClick={() => onOpen(p.id)} title={p.folders.join("\n")}>
              <div>
                <strong>{p.name}</strong>
                <div className="muted">
                  {p.folders.length === 0 ? t("app.welcome.noFolders") : p.folders.length === 1 ? p.folders[0] : t("app.welcome.folders", p.folders.length)}
                </div>
                {p.opened > 0 && <div className="muted welcome-opened">{t("app.welcome.opened", formatDate(p.opened))}</div>}
              </div>
              <button
                className="link"
                title={t("app.welcome.forgetHint")}
                onClick={(e) => {
                  e.stopPropagation();
                  onDelete(p.id);
                }}
              >
                {t("app.welcome.forget")}
              </button>
            </div>
          ))}
        </div>
      )}
      <button className="primary" onClick={onNew}>
        {t("app.welcome.newProject")}
      </button>
      <p className="muted">{t("app.welcome.about")}</p>
    </div>
  );
}
