import { lazy, Suspense, useEffect, useState } from "react";
import { baseName, closeDataset, entryFor } from "../api";
import { t } from "../i18n";

// The data grid loads when a page first asks for it, as it does for a file's tab.
const DataView = lazy(() => import("./DataView"));

/** What the page's handle and the drawn viewer share. */
export interface PageDataViewLife {
  /** Drawn at least once: going, it lets go of the file itself. */
  mounted: boolean;
  /** Drawn now (false between a cleanup and a drawing again, as React's strict mode does). */
  live: boolean;
  /** A tab shows the file too: it is left open for that tab. */
  keep: boolean;
  /** frds has let go of the file. */
  closed(): void;
}

interface Props {
  path: string;
  name?: string;
  life: PageDataViewLife;
}

/** frds's data viewer for a file a plugin's page shows (a query's rows, say), drawn into the page. */
export default function PageDataView({ path, name, life }: Props) {
  const [entry] = useState(() => ({ ...entryFor(path), name: name || baseName(path) }));
  useEffect(() => {
    life.mounted = true;
    life.live = true;
    return () => {
      life.live = false;
      // Let go once it is surely gone, not when it is only drawn again.
      window.setTimeout(() => {
        if (life.live) return;
        if (life.keep) return life.closed();
        closeDataset(path)
          .catch(() => {})
          .finally(() => life.closed());
      }, 0);
    };
  }, [life, path]);
  return (
    <Suspense fallback={<div className="message">{t("data.opening", entry.name)}</div>}>
      <DataView entry={entry} />
    </Suspense>
  );
}
