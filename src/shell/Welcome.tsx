import { Project } from "../api";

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
  return (
    <div className="welcome">
      <h1>
        frds <span className="muted version">{version}</span>
      </h1>
      <p>Browse a research project's datasets, code and papers, and see how they connect.</p>
      {notices.map((n) => (
        <p key={n.id} className="error">
          {n.text}
        </p>
      ))}
      {projects.length > 0 && (
        <div className="welcome-projects">
          <div className="sidebar-title">Projects</div>
          {projects.map((p) => (
            <div key={p.id} className="welcome-project" onClick={() => onOpen(p.id)} title={p.folders.join("\n")}>
              <div>
                <strong>{p.name}</strong>
                <div className="muted">
                  {p.folders.length === 0 ? "No folders" : p.folders.length === 1 ? p.folders[0] : `${p.folders.length} folders`}
                </div>
              </div>
              <button
                className="link"
                title="Forget this project (its files are not touched)"
                onClick={(e) => {
                  e.stopPropagation();
                  onDelete(p.id);
                }}
              >
                Forget
              </button>
            </div>
          ))}
        </div>
      )}
      <button className="primary" onClick={onNew}>
        New project from a folder…
      </button>
      <p className="muted">
        A project can hold several folders, for example code on one drive and data on another. frds only reads them: it
        never changes, moves or deletes your files.
      </p>
    </div>
  );
}
