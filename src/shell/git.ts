// What the project's Git repositories say changed since the last commit, for
// the side bar's badges, the folder list, the viewer's marks and the lineage
// graph. One status is shared; it is read again after each index pass, when
// the window gets the focus, and when asked, at most once a second.

import { useEffect, useState } from "react";
import { gitLineChanges, gitStatus, GitStatus, LineChange } from "../api";
import { useProject } from "./project";

/** A path as the status keys it: `/` for separators, lower case, no trailing slash. */
export const gitKey = (path: string) => path.replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase();

export interface GitView {
  /** By `gitKey`. */
  files: Map<string, GitStatus>;
  /** Folders holding a changed file, by `gitKey`. */
  dirs: Set<string>;
  /** Bumped each time the status is read again. */
  version: number;
}

const EMPTY: GitView = { files: new Map(), dirs: new Set(), version: 0 };
let current = EMPTY;
let lastRead = 0;
let pending: Promise<void> | null = null;
const listeners = new Set<(v: GitView) => void>();

function build(status: Record<string, GitStatus>): GitView {
  const files = new Map(Object.entries(status));
  const dirs = new Set<string>();
  for (const k of files.keys()) {
    let at = k.lastIndexOf("/");
    while (at > 0) {
      const d = k.slice(0, at);
      if (dirs.has(d)) break;
      dirs.add(d);
      at = d.lastIndexOf("/");
    }
  }
  return { files, dirs, version: current.version + 1 };
}

/** Read the status again (not more than once a second unless `force`). */
export function refreshGit(force = false): Promise<void> {
  if (pending) return pending;
  if (!force && Date.now() - lastRead < 1000) return Promise.resolve();
  pending = gitStatus()
    .then((s) => {
      current = build(s);
      listeners.forEach((l) => l(current));
    })
    .catch(() => {})
    .finally(() => {
      lastRead = Date.now();
      pending = null;
    });
  return pending;
}

let focusListening = false;
/** The index pass and folders the status was last asked for, so views shown later do not ask again. */
let readFor: string | null = null;

/** The shared status, read again after index passes and when the window gets the focus. */
export function useGitStatus(): GitView {
  const { indexVersion, scope } = useProject();
  const [view, setView] = useState(current);
  useEffect(() => {
    listeners.add(setView);
    if (!focusListening) {
      focusListening = true;
      // A commit made elsewhere changes nothing frds watches; looking again on focus catches it.
      window.addEventListener("focus", () => void refreshGit(true));
    }
    return () => {
      listeners.delete(setView);
    };
  }, []);
  useEffect(() => {
    const now = `${indexVersion} ${scope}`;
    if (readFor === now) return;
    readFor = now;
    void refreshGit(true);
  }, [indexVersion, scope]);
  return view;
}

/** The lines of a file changed since the last commit, read again when the status is. */
export function useLineChanges(path: string | null): LineChange[] {
  const { version } = useGitStatus();
  const [changes, setChanges] = useState<LineChange[]>([]);
  useEffect(() => {
    if (!path) return setChanges([]);
    let live = true;
    gitLineChanges(path)
      .then((c) => live && setChanges(c))
      .catch(() => live && setChanges([]));
    return () => {
      live = false;
    };
  }, [path, version]);
  return changes;
}
