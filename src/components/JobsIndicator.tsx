import { useEffect, useRef, useState } from "react";
import { diskSpace, formatBytes, Job, onJobFinished, onJobs } from "../api";
import { t } from "../i18n";
import { useProject } from "../shell/project";

function elapsed(started: number): string {
  const s = Math.max(0, Math.floor(Date.now() / 1000) - started);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return t("app.jobs.elapsed", h, m, s % 60);
}

interface Props {
  onFinished: (message: string) => void;
}

/** Running Python, Stata, R and Julia jobs in the project, and free disk space. */
export default function JobsIndicator({ onFinished }: Props) {
  const { show, scope } = useProject();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [open, setOpen] = useState(false);
  const [disk, setDisk] = useState<{ available: number; total: number } | null>(null);
  const [, tick] = useState(0);
  // The latest callback, so a new one never needs a new subscription.
  const finished = useRef(onFinished);
  finished.current = onFinished;

  useEffect(() => {
    setJobs([]);
    const a = onJobs(setJobs);
    const b = onJobFinished((_, message) => finished.current(message));
    const refreshDisk = () => diskSpace().then(setDisk).catch(() => setDisk(null));
    refreshDisk();
    const timer = setInterval(() => {
      tick((t) => t + 1); // keep run times current
      refreshDisk();
    }, 15000);
    return () => {
      a.then((f) => f());
      b.then((f) => f());
      clearInterval(timer);
    };
  }, [scope]);

  return (
    <div className="jobs">
      {disk && (
        <span className="muted disk" title={t("app.jobs.diskHint", formatBytes(disk.available), formatBytes(disk.total))}>
          {t("app.jobs.free", formatBytes(disk.available))}
        </span>
      )}
      <button className={`jobs-button${jobs.length ? " busy" : ""}`} onClick={() => setOpen((o) => !o)}>
        {jobs.length ? t("app.jobs.running", jobs.length) : t("app.jobs.none")}
      </button>
      {open && (
        <div className="jobs-popover">
          {jobs.length === 0 ? (
            <div className="muted">{t("app.jobs.empty")}</div>
          ) : (
            jobs.map((j) => (
              <div key={j.pid} className="job">
                <strong>{j.program}</strong> {j.script ? show(j.script) : ""}
                <div className="muted">
                  {t("app.jobs.detail", elapsed(j.started), formatBytes(j.memory), j.pid)}
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
