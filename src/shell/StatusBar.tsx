import { IndexProgress, openDownloadPage, Summary } from "../api";
import JobsIndicator from "../components/JobsIndicator";
import UsageIndicator from "../components/UsageIndicator";
import { t } from "../i18n";

interface Props {
  summary: Summary | null;
  progress: IndexProgress | null;
  paused: boolean;
  onPause: (paused: boolean) => void;
  onJobFinished: (message: string) => void;
  show: (path: string) => string;
  /** A newer frds that is out, if frds has heard of one. */
  update: string | null;
  /** A file is open on its own: there is no index to tell of. */
  alone?: boolean;
}

/** What the index holds, or what indexing is doing; running jobs, and what
 * frds uses of the computer. Rescanning is in the side bar and the Index
 * menu. */
export default function StatusBar({ summary, progress, paused, onPause, onJobFinished, show, update, alone }: Props) {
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
        ) : alone ? null : (
          <span>{t("app.status.indexing")}</span>
        )}
      </span>
      {/* Pause only while indexing runs; Resume whenever it is paused. */}
      {(paused || progress) && (
        <button className="link" onClick={() => onPause(!paused)}>
          {paused ? t("app.status.resume") : t("app.status.pause")}
        </button>
      )}
      <span className="status-spacer" />
      {/* A newer release: the download page opens in the browser. frds installs nothing itself. */}
      {update && (
        <button className="link status-update" title={t("app.status.updateHint")} onClick={() => void openDownloadPage().catch(() => {})}>
          {t("app.status.update", update)}
        </button>
      )}
      <UsageIndicator />
      <JobsIndicator onFinished={onJobFinished} />
    </footer>
  );
}
