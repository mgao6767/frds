import { IndexProgress, Summary } from "../api";
import JobsIndicator from "../components/JobsIndicator";
import { t } from "../i18n";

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
          <span>{t("app.status.paused")}</span>
        ) : progress ? (
          <span title={progress.folder}>
            {t("app.status.indexingFolder", show(progress.folder))}
            {progress.total > 0 && ` · ${t("app.status.progress", progress.done, progress.total)}`}
            {progress.queued > 0 && ` · ${t("app.status.queued", progress.queued)}`}
          </span>
        ) : s ? (
          <span title={`${t("app.status.details", s.texts, s.links)}${s.unavailable.length ? `\n${t("app.status.unavailable", s.unavailable)}` : ""}`}>
            {t("app.status.summary", s.files, s.datasets, s.variables, s.scripts)}
            {s.papers ? ` · ${t("app.status.papers", s.papers)}` : ""}
            {s.cloud > 0 && ` · ${t("app.status.cloud", s.cloud)}`}
          </span>
        ) : (
          <span>{t("app.status.indexing")}</span>
        )}
      </span>
      <button className="link" onClick={onRescan} title={t("app.status.rescanHint")}>
        {t("app.status.rescan")}
      </button>
      <button className="link" onClick={() => onPause(!paused)}>
        {paused ? t("app.status.resume") : t("app.status.pause")}
      </button>
      <span className="status-spacer" />
      <JobsIndicator onFinished={onJobFinished} />
      {/* The product name and version, the same in every language: i18n-ignore-next */}
      <span className="muted status-version">frds {version}</span>
    </footer>
  );
}
