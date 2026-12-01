import { useEffect, useRef, useState } from "react";
import { diskSpace, formatBytes, Job, onJobFinished, onJobs } from "../api";
import { useProject } from "../shell/project";

function elapsed(started: number): string {
  const s = Math.max(0, Math.floor(Date.now() / 1000) - started);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`;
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
        <span className="muted disk" title={`${formatBytes(disk.available)} free of ${formatBytes(disk.total)}`}>
          {formatBytes(disk.available)} free
        </span>
      )}
      <button className={`jobs-button${jobs.length ? " busy" : ""}`} onClick={() => setOpen((o) => !o)}>
        {jobs.length ? `${jobs.length} job${jobs.length === 1 ? "" : "s"} running` : "No jobs"}
      </button>
      {open && (
        <div className="jobs-popover">
          {jobs.length === 0 ? (
            <div className="muted">
              No Python, Stata, R or Julia process is working in this folder. Jobs started from here appear
              automatically, and frds tells you when they finish.
            </div>
          ) : (
            jobs.map((j) => (
              <div key={j.pid} className="job">
                <strong>{j.program}</strong> {j.script ? show(j.script) : ""}
                <div className="muted">
                  running {elapsed(j.started)} · {formatBytes(j.memory)} memory · pid {j.pid}
                </div>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
