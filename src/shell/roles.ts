// What folders of the open project are for: roles plugins offer (frds Pro's
// Literature offers "literature"), set from a folder's menu and kept in the
// library. One shared map, read again when roles change.

import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { folderRoleList } from "../plugins/host";
import type { FolderRole } from "../plugins/types";

const key = (p: string) => p.replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase();

let roles = new Map<string, string>();
let loading: Promise<void> | null = null;
const listeners = new Set<(m: Map<string, string>) => void>();

export function refreshRoles(): Promise<void> {
  loading ??= invoke<Record<string, string>>("folder_roles")
    .then((r) => {
      roles = new Map(Object.entries(r).map(([p, role]) => [key(p), role]));
      listeners.forEach((l) => l(roles));
    })
    .catch(() => {})
    .finally(() => {
      loading = null;
    });
  return loading;
}

let listening = false;

/** The open project's folder roles, by folder (lower case, `/`). */
export function useFolderRoles(): Map<string, string> {
  const [m, setM] = useState(roles);
  useEffect(() => {
    listeners.add(setM);
    if (!listening) {
      listening = true;
      void listen("folder-roles", () => void refreshRoles());
    }
    void refreshRoles();
    return () => {
      listeners.delete(setM);
    };
  }, []);
  return m;
}

/** The role a folder has, if any. */
export function roleOf(path: string): string | null {
  return roles.get(key(path)) ?? null;
}

/** The role a folder has, or that a folder above it has (a literature folder's subfolders are literature too). */
export function roleWithin(path: string, m: Map<string, string> = roles): { role: string; own: boolean } | null {
  const k = key(path);
  if (m.has(k)) return { role: m.get(k)!, own: true };
  for (const [p, role] of m) if (k.startsWith(`${p}/`)) return { role, own: false };
  return null;
}

export function setFolderRole(path: string, role: string | null): Promise<void> {
  return invoke("set_folder_role", { path, role }).then(() => refreshRoles());
}

/** The roles plugins offer, with their names in the language frds shows. */
export function offeredRoles(): FolderRole[] {
  return folderRoleList();
}
