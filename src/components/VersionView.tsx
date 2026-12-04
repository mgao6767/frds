import { entryFor, formatDate, kindOf } from "../api";
import { t } from "../i18n";
import TextView from "./TextView";

/** Which commit a file is shown as it was at, kept in its tab's `query`. */
export interface FileVersion {
  rev: string;
  /** Its path then, when a rename has changed it since. */
  revPath?: string | null;
  short: string;
  /** Milliseconds since the Unix epoch. */
  time: number;
  summary: string;
}

export function parseVersion(query: string | undefined | null): FileVersion | null {
  if (!query) return null;
  try {
    const v = JSON.parse(query) as FileVersion;
    return typeof v.rev === "string" ? v : null;
  } catch {
    return null;
  }
}

/** A text or code file as it was at a commit, read only. */
export default function VersionView({ path, version }: { path: string; version: FileVersion }) {
  const kind = kindOf(path) === "code" ? "code" : "text";
  return (
    <div className="version-view">
      <div className="banner info">{t("files.git.asAt", version.short, formatDate(version.time / 1000), version.summary)}</div>
      <TextView entry={entryFor(path, kind)} version={{ rev: version.rev, revPath: version.revPath }} />
    </div>
  );
}
