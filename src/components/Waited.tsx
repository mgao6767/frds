import { useEffect, useState } from "react";
import { t } from "../i18n";

/** Seconds before how long something has taken is said, and before it is said that other tabs can be used meanwhile. */
const SAID_AFTER = 3;
const MEANWHILE_AFTER = 10;

/** How long something running has taken, once it is not over in a moment. `since` is when it began (`Date.now()`).
 * It goes on in the background, which is said once it takes long enough to be worth turning to something else. */
export default function Waited({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [since]);
  const s = Math.max(0, Math.floor((now - since) / 1000));
  if (s < SAID_AFTER) return null;
  return (
    // Not read out each second.
    <span className="muted waited" role="timer" aria-live="off" data-waited={s}>
      {t("app.jobs.elapsed", Math.floor(s / 3600), Math.floor((s % 3600) / 60), s % 60)}
      {s >= MEANWHILE_AFTER && ` · ${t("app.meanwhile")}`}
    </span>
  );
}
