// What every view needs to know about the open project.

import { createContext, useContext } from "react";
import { displayPath, Project, Settings } from "../api";

export interface ProjectContext {
  project: Project;
  folders: string[];
  /** Changes whenever the folders do; use it to reload project-wide data. */
  scope: string;
  /** Bumped whenever the index changes. */
  indexVersion: number;
  /** Bumped whenever notes or tags change. */
  notesVersion: number;
  bumpNotes: () => void;
  settings: Settings;
  /** A path as people should read it: relative to its project folder. */
  show: (path: string) => string;
  /** Open a file in a tab, optionally at a line. */
  openFile: (path: string, opts?: { line?: number | null; preview?: boolean }) => void;
  openFolder: (path: string) => void;
  /** Open the search tab with a query. */
  openSearch: (query: string) => void;
}

const Ctx = createContext<ProjectContext | null>(null);

export const ProjectProvider = Ctx.Provider;

export function useProject(): ProjectContext {
  const c = useContext(Ctx);
  if (!c) throw new Error("useProject outside a project");
  return c;
}

export function makeShow(folders: string[]) {
  return (path: string) => displayPath(folders, path);
}
