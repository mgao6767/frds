import { lazy, useEffect, useMemo, useState } from "react";
import { approveDownload, baseName, entryFor, Entry, findWords, isCloudOnly } from "../api";
import CodeView from "../components/CodeView";
import DatasetLinksBar from "../components/DatasetLinksBar";
import MetaView from "../components/MetaView";
import NotesBar from "../components/NotesBar";
import PluginView from "../components/PluginView";
import TextView from "../components/TextView";
import { t } from "../i18n";
import { ALONE, useProject } from "./project";
import { isJsonFile, useJsonAsSaved } from "../components/jsonLayout";

// The data grid and the PDF reader load when a dataset or paper is first opened.
const DataView = lazy(() => import("../components/DataView"));
const PaperView = lazy(() => import("../components/PaperView"));

interface Props {
  path: string;
  line: number | null;
  /** The search that opened the file; its words are highlighted. */
  find: string | null;
  /** Bumped when the same tab is asked to show a line again. */
  nonce: number;
  /** Bumped when the file changes on disk. */
  diskVersion: number;
  /** The tab's id, whose ⚙ shows a viewer's settings. */
  tab?: string;
}

/**
 * Asks before reading a file that is only in the cloud: reading it makes
 * OneDrive, Dropbox or iCloud download it.
 */
function CloudGate({ path, children }: { path: string; children: JSX.Element }) {
  const { settings } = useProject();
  const [state, setState] = useState<"checking" | "local" | "cloud" | "approved">("checking");

  useEffect(() => {
    let live = true;
    setState("checking");
    isCloudOnly(path)
      .then((cloud) => {
        if (!live) return;
        if (cloud && settings.cloudFiles === "open") approveDownload(path);
        setState(cloud && settings.cloudFiles !== "open" ? "cloud" : "local");
      })
      .catch(() => live && setState("local"));
    return () => {
      live = false;
    };
  }, [path, settings.cloudFiles]);

  if (state === "checking") return <div className="message">{t("files.tab.opening", baseName(path))}</div>;
  if (state === "cloud") {
    return (
      <div className="message cloud-prompt">
        <div className="cloud-big">☁</div>
        {t("files.tab.cloudOnly", <strong>{baseName(path)}</strong>)}
        <p className="muted">
          {settings.cloudFiles === "never"
            ? t("files.tab.cloudOff")
            : t("files.tab.cloudAsk")}
        </p>
        {settings.cloudFiles === "ask" && (
          <button
            className="primary"
            onClick={() => {
              approveDownload(path);
              setState("approved");
            }}
          >
            {t("files.tab.download")}
          </button>
        )}
      </div>
    );
  }
  return children;
}

export default function FileTab({ path, line, find: query, nonce, diskVersion, tab }: Props) {
  const { openFile, bumpNotes, indexVersion, project } = useProject();
  const [jsonAsSaved, setJsonAsSaved] = useJsonAsSaved();
  // A file on its own has no project's scripts to link it to, and no project to keep notes in.
  const alone = project.id === ALONE;
  // One quoted phrase is found whole (a sentence a paper says, from Literature); otherwise word by word.
  const find = useMemo(() => {
    if (!query) return [];
    const phrase = /^"([^"]{2,})"$/.exec(query.trim());
    return phrase ? [phrase[1].toLowerCase()] : findWords(query);
  }, [query]);
  const [entry] = useState<Entry>(() => entryFor(path));
  const openScript = (p: string, l: number) => openFile(p, { line: l });
  const notes = alone ? null : <NotesBar path={path} onSaved={bumpNotes} />;
  const links = alone ? null : (
    <DatasetLinksBar path={path} indexVersion={indexVersion} onOpenScript={openScript} />
  );
  const key = `${path}#${diskVersion}`;

  let view: JSX.Element;
  switch (entry.kind) {
    case "data":
      view = entry.previewable ? (
        <DataView key={path} entry={entry} extra={<>{links}{notes}</>} diskVersion={diskVersion} onOpenScript={openScript} find={find} />
      ) : (
        <MetaView key={key} entry={entry} extra={<>{links}{notes}</>} onOpenScript={openScript} find={find} />
      );
      break;
    case "code":
      view = (
        <CodeView
          key={key}
          entry={entry}
          indexVersion={indexVersion}
          focusLine={line}
          focusNonce={nonce}
          find={find}
          onOpenDataset={(p) => openFile(p)}
          extra={notes}
        />
      );
      break;
    case "paper":
      view = (
        <PaperView
          key={key}
          tab={tab}
          entry={entry}
          extra={<>{links}{notes}</>}
          onOpenFile={(p, l) => openFile(p, { line: l })}
          find={find}
          page={line}
          onShow={(page, phrase) => openFile(path, { line: page, find: phrase ? `"${phrase.replace(/"/g, "")}"` : undefined })}
        />
      );
      break;
    default:
      view = (
        <div className="data-view" key={key}>
          <div className="data-header">
            <div className="data-title">
              <strong>{entry.name}</strong>
            </div>
            {/* JSON laid out compactly, or as the file is written: a choice kept for every JSON file. */}
            {isJsonFile(path) && (
              <div className="header-actions">
                <button
                  className="link"
                  data-json-layout={jsonAsSaved ? "saved" : "laid-out"}
                  title={jsonAsSaved ? t("files.text.jsonFormatHint") : t("files.text.jsonAsSavedHint")}
                  onClick={() => setJsonAsSaved(!jsonAsSaved)}
                >
                  {jsonAsSaved ? t("files.text.jsonFormat") : t("files.text.jsonAsSaved")}
                </button>
              </div>
            )}
          </div>
          {notes}
          <div className="viewer-body">
            <PluginView
              tab={tab}
              path={path}
              focusLine={line}
              find={find}
              onOpenFile={(p, l) => openFile(p, { line: l })}
              fallback={
                entry.kind === "text" ? (
                  <TextView entry={entry} focusLine={line} find={find} />
                ) : (
                  <OtherFile path={path} />
                )
              }
            />
          </div>
        </div>
      );
  }
  return <CloudGate path={path}>{view}</CloudGate>;
}

/** A file frds has no viewer for: offer to show it as text anyway. */
function OtherFile({ path }: { path: string }) {
  const [asText, setAsText] = useState(false);
  if (asText) return <TextView entry={entryFor(path, "text")} />;
  return (
    <div className="message">
      {t("files.tab.noViewer")}
      <br />
      <button className="link" onClick={() => setAsText(true)}>
        {t("files.tab.showAsText")}
      </button>
    </div>
  );
}
