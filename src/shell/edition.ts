// Which edition is running: frds Pro with a licence key, frds Lite without.
// Shown beside the version (title bar, About, Settings, the welcome screen),
// and kept up to date when a key is entered or removed in Settings.

import { invoke } from "@tauri-apps/api/core";
import { useEffect, useState } from "react";
import { reloadPlugins } from "../plugins/host";

export type Edition = "lite" | "pro";

const CHANGED = "frds:licence-changed";

async function current(): Promise<Edition> {
  try {
    const s = await invoke<{ licence: unknown | null }>("licence_status");
    return s.licence ? "pro" : "lite";
  } catch {
    return "lite";
  }
}

/** Tell the window the licence changed, so the edition shown follows. */
export function licenceChanged() {
  window.dispatchEvent(new Event(CHANGED));
}

export function useEdition(): Edition {
  const [edition, setEdition] = useState<Edition>("lite");
  useEffect(() => {
    let live = true;
    const read = () => current().then((e) => live && setEdition(e));
    read();
    window.addEventListener(CHANGED, read);
    return () => {
      live = false;
      window.removeEventListener(CHANGED, read);
    };
  }, []);
  return edition;
}

let checked = false;

/** Once a session, a while after frds starts, ask Polar whether a subscription's key still
 * holds (frds asks only when a week has passed since it last did). */
export function checkLicenceLater(after = 8000) {
  if (checked) return;
  checked = true;
  // When a check changed what frds Pro may do (a key that had gone unchecked for a while holds
  // again, say), Pro's plugins start or stop now rather than at the next start.
  const check = () =>
    invoke<boolean>("check_licence")
      .then((changed) => {
        if (!changed) return;
        licenceChanged();
        return reloadPlugins();
      })
      .catch(() => {});
  setTimeout(check, after);
  // And now and then while frds stays open; Polar is asked only when a check is due.
  setInterval(check, 6 * 60 * 60 * 1000);
}
