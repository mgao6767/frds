// What each file of the open project is for (raw data, derived data, scripts…),
// as the index works it out from lineage and the user corrects it.

import { useEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { FileRole, fileRoleCounts, RoleCounts } from "../api";
import { t } from "../i18n";
import { useProject } from "./project";

/** The roles in the order they are shown. */
export const ROLES: FileRole[] = ["raw", "derived", "script", "output", "document", "other"];

const LABEL = {
  raw: "files.role.raw",
  derived: "files.role.derived",
  script: "files.role.script",
  output: "files.role.output",
  document: "files.role.document",
  other: "files.role.other",
} as const satisfies Record<FileRole, string>;

export const roleLabel = (r: FileRole) => t(LABEL[r]);

/** A file type's name: its extension, or "No extension". */
export const typeLabel = (ext: string) => (ext ? `.${ext}` : t("files.types.none"));

export const isRole = (s: string | undefined | null): s is FileRole => !!s && (ROLES as string[]).includes(s);

/** A role's tab: `query` is the role, then `|` and an extension for one type of its files. */
export const roleTabQuery = (role: FileRole, ext?: string) => (ext === undefined ? role : `${role}|${ext}`);

export function parseRoleTab(query: string | undefined): { role: FileRole; ext?: string } | null {
  const [role, ...rest] = (query ?? "").split("|");
  if (!isRole(role)) return null;
  return rest.length ? { role, ext: rest.join("|") } : { role };
}

/** A role's tab's title: the role, and the type when it shows one. */
export const roleTabTitle = (query: string | undefined) => {
  const p = parseRoleTab(query);
  return p ? (p.ext === undefined ? roleLabel(p.role) : `${roleLabel(p.role)} · ${typeLabel(p.ext)}`) : "";
};

/** While indexing, counts are asked for again at most this often. */
const SETTLE_MS = 3000;

/**
 * Bumped when roles may have changed: by the index (at most every few seconds)
 * or by the user giving a file a role (at once). Changes only while `active`.
 */
export function useRolesVersion(active: boolean): number {
  const { indexVersion, scope } = useProject();
  const [version, setVersion] = useState(0);
  const pending = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Throttled, not debounced: a long indexing run still updates every few seconds.
  useEffect(() => {
    if (!active || pending.current) return;
    pending.current = setTimeout(() => {
      pending.current = null;
      setVersion((v) => v + 1);
    }, SETTLE_MS);
  }, [active, indexVersion]);
  useEffect(
    () => () => {
      if (pending.current) clearTimeout(pending.current);
      pending.current = null;
    },
    [active],
  );
  useEffect(() => {
    if (!active) return;
    setVersion((v) => v + 1);
    const off = listen("file-roles", () => setVersion((v) => v + 1));
    return () => void off.then((f) => f());
  }, [active, scope]);
  return version;
}

/**
 * How many files each role has (null until known, and not asked while not
 * `active`), and the version they were counted at, for lists to reload with.
 */
export function useRoleCounts(active: boolean): { counts: RoleCounts | null; version: number } {
  return useCounts(active, fileRoleCounts);
}

function useCounts<T>(active: boolean, ask: () => Promise<T>): { counts: T | null; version: number } {
  const version = useRolesVersion(active);
  const [counts, setCounts] = useState<T | null>(null);
  useEffect(() => {
    if (!active) return;
    let live = true;
    ask()
      .then((c) => live && setCounts(c))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [active, version]);
  return { counts, version };
}
