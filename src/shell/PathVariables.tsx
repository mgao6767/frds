import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { errorMessage, pathVariables, setPathVariable, UnresolvedVar } from "../api";
import { useProject } from "./project";

/**
 * Values for the macros and variables scripts build paths from, such as
 * Stata's `$root` set in a master do-file on each co-author's machine. frds
 * never runs scripts to find them: it suggests a value when the rest of a
 * path matches exactly one file, and otherwise asks.
 */
export default function PathVariables({ compact = false }: { compact?: boolean }) {
  const { indexVersion, openFile, settings, openPage } = useProject();
  const [data, setData] = useState<{ set: [string, string][]; unresolved: UnresolvedVar[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [value, setValue] = useState("");

  const load = () =>
    pathVariables()
      .then(setData)
      .catch((e) => setError(errorMessage(e)));
  useEffect(() => {
    load();
  }, [indexVersion]);

  const set = async (n: string, v: string | null) => {
    setError(null);
    try {
      await setPathVariable(n, v);
      await load();
    } catch (e) {
      setError(errorMessage(e));
    }
  };
  const pick = async (n: string) => {
    const dir = await open({ directory: true, title: `What folder does ${n} stand for?` });
    if (typeof dir === "string") set(n, dir);
  };

  if (!data) return error ? <div className="error">{error}</div> : null;
  if (compact && data.unresolved.length === 0) return null;
  return (
    <div className="path-vars">
      {error && <div className="banner error">{error}</div>}
      {data.unresolved.length > 0 && (
        <>
          <div className="io-title">
            Paths frds could not work out <span className="muted">{data.unresolved.length}</span>
          </div>
          <p className="muted setting-hint">
            Scripts build these paths from macros or variables set elsewhere. Tell frds what each stands for; scripts are
            never run to find out.
            {!settings.resolveWithComputer && (
              <>
                {" "}
                Paths chosen by user name or environment variables can be worked out from this computer instead:{" "}
                <span className="link-like" onClick={() => openPage("settings", "project")}>
                  turn that on in Settings
                </span>
                .
              </>
            )}
          </p>
          {data.unresolved.map((u) => (
            <div key={u.name} className="path-var">
              <div>
                <span className="mono">{u.name}</span>{" "}
                <span className="muted">
                  in {u.uses} link{u.uses === 1 ? "" : "s"}, e.g.{" "}
                  <span className="link-like mono" onClick={() => openFile(u.script, { line: u.line })} title={`${u.script}, line ${u.line}`}>
                    {u.target}
                  </span>
                </span>
              </div>
              <div className="path-var-actions">
                {u.suggestion && (
                  <button
                    onClick={() => set(u.name, u.suggestion!)}
                    title={`${u.agree} link${u.agree === 1 ? "" : "s"} point to files that exist under this folder`}
                  >
                    Use {u.suggestion}
                  </button>
                )}
                <button className="link" onClick={() => pick(u.name)}>
                  Choose folder…
                </button>
              </div>
            </div>
          ))}
        </>
      )}
      {!compact && (
        <>
          <div className="io-title">Set for this project</div>
          {data.set.length === 0 && <div className="muted">None yet.</div>}
          {data.set.map(([n, v]) => (
            <div key={n} className="path-var">
              <span>
                <span className="mono">{n}</span> = <span className="mono selectable">{v}</span>
              </span>
              <span className="path-var-actions">
                <button className="link" onClick={() => pick(n)}>
                  Change…
                </button>
                <button className="link" onClick={() => set(n, null)}>
                  Remove
                </button>
              </span>
            </div>
          ))}
          <div className="path-var add">
            <input className="search" placeholder="Name, e.g. root" value={name} onChange={(e) => setName(e.target.value)} />
            <input
              className="search wide"
              placeholder="Folder it stands for"
              value={value}
              onChange={(e) => setValue(e.target.value)}
            />
            <button
              disabled={!name.trim() || !value.trim()}
              onClick={() => set(name, value).then(() => (setName(""), setValue("")))}
            >
              Add
            </button>
          </div>
        </>
      )}
    </div>
  );
}
