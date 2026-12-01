import { IndexProgress, Summary } from "../api";
import JobsIndicator from "../components/JobsIndicator";

interface Props {
  summary: Summary | null;
  progress: IndexProgress | null;
  paused: boolean;
  onRescan: () => void;
  onPause: (paused: boolean) => void;
  onJobFinished: (message: string) => void;
  version: string;
  show: (path: string) => string;
}

export default function StatusBar({ summary, progress, paused, onRescan, onPause, onJobFinished, version, show }: Props) {
  const s = summary;
  return (
    <footer className="status-bar">
      <span className="status-index">
        {paused ? (
          <span>Indexing paused</span>
        ) : progress ? (
          <span title={progress.folder}>
            Indexing {show(progress.folder)}
            {progress.total > 0 && ` · ${progress.done.toLocaleString()} of ${progress.total.toLocaleString()} changed files`}
            {progress.queued > 0 && ` · ${progress.queued} more folder${progress.queued === 1 ? "" : "s"} waiting`}
          </span>
        ) : s ? (
          <span
            title={`${s.texts.toLocaleString()} text files · ${s.links.toLocaleString()} links between files${
              s.unavailable.length ? `\nNot available: ${s.unavailable.join(", ")}` : ""
            }`}
          >
            {s.files.toLocaleString()} file{s.files === 1 ? "" : "s"} · {s.datasets.toLocaleString()} datasets · {s.variables.toLocaleString()} variables ·{" "}
            {s.scripts.toLocaleString()} scripts{s.papers ? ` · ${s.papers.toLocaleString()} paper${s.papers === 1 ? "" : "s"}` : ""}
            {s.cloud > 0 && ` · ☁ ${s.cloud.toLocaleString()} only in the cloud`}
          </span>
        ) : (
          <span>Indexing…</span>
        )}
      </span>
      <button className="link" onClick={onRescan} title="Look for changes in every folder of the project (F5)">
        Rescan
      </button>
      <button className="link" onClick={() => onPause(!paused)}>
        {paused ? "Resume" : "Pause"}
      </button>
      <span className="status-spacer" />
      <JobsIndicator onFinished={onJobFinished} />
      <span className="muted status-version">frds {version}</span>
    </footer>
  );
}
