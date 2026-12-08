// What every view needs to know about the open project.

import { createContext, useContext } from "react";
import { BulkFolder, displayPath, Project, Settings } from "../api";
import type { TabKind } from "./navigation";

export interface OpenOptions {
  line?: number | null;
  preview?: boolean;
  /** Words to highlight in the file, e.g. from a search. */
  find?: string | null;
  /** Open in the pane to the right, splitting the window if needed. */
  side?: boolean;
}

export interface ProjectContext {
  project: Project;
  folders: string[];
  /** Changes whenever the folders do; use it to reload project-wide data. */
  scope: string;
  /** Bumped whenever the index changes. */
  indexVersion: number;
  /** Bulk folders in the project (see `BulkFolder`). */
  bulk: BulkFolder[];
  /** Bumped whenever notes or tags change. */
  notesVersion: number;
  bumpNotes: () => void;
  settings: Settings;
  /** A path as people should read it: relative to its project folder. */
  show: (path: string) => string;
  /** Open a file in a tab, optionally at a line. */
  openFile: (path: string, opts?: OpenOptions) => void;
  openFolder: (path: string) => void;
  /** Open the search tab with a query. */
  openSearch: (query: string) => void;
  /** Open one of the app's pages, e.g. lineage focused on a file or a query with SQL. */
  openPage: (kind: TabKind, query?: string) => void;
  /** A short message in the corner. */
  notify: (text: string) => void;
}

const Ctx = createContext<ProjectContext | null>(null);

export const ProjectProvider = Ctx.Provider;

/** The project a file opened on its own is shown in: no folders, nothing indexed, no notes kept. */
export const ALONE = -1;

export function useProject(): ProjectContext {
  const c = useContext(Ctx);
  if (!c) throw new Error("useProject outside a project");
  return c;
}

export function makeShow(folders: string[]) {
  return (path: string) => displayPath(folders, path);
}
