import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { errorMessage, pathVariables, setPathVariable, UnresolvedVar } from "../api";
import { t } from "../i18n";
import { useProject } from "./project";
import { PanelSection } from "../components/PanelSection";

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
    const dir = await open({ directory: true, title: t("settings.pathVarPick", n) });
    if (typeof dir === "string") set(n, dir);
  };

  if (!data) return error ? <div className="error">{error}</div> : null;
  if (compact && data.unresolved.length === 0) return null;
  const unresolved = (
    <>
          <p className="muted setting-hint">
            {t("settings.pathVarsUnresolvedHint")}
            {!settings.resolveWithComputer && (
              <>
                {" "}
                {t("settings.pathVarsUseComputer", (text) => (
                  <span className="link-like" onClick={() => openPage("settings", "project")}>
                    {text}
                  </span>
                ))}
              </>
            )}
          </p>
          {data.unresolved.map((u) => (
            <div key={u.name} className="path-var">
              <div>
                <span className="mono">{u.name}</span>{" "}
                <span className="muted">
                  {t(
                    "settings.pathVarUses",
                    u.uses,
                    <span
                      className="link-like mono"
                      onClick={() => openFile(u.script, { line: u.line })}
                      title={t("settings.pathVarWhere", u.script, u.line)}
                    >
                      {u.target}
                    </span>,
                  )}
                </span>
              </div>
              <div className="path-var-actions">
                {u.suggestion && (
                  <button
                    onClick={() => set(u.name, u.suggestion!)}
                    title={t("settings.pathVarAgree", u.agree)}
                  >
                    {t("settings.pathVarUse", u.suggestion)}
                  </button>
                )}
                <button className="link" onClick={() => pick(u.name)}>
                  {t("settings.pathVarChoose")}
                </button>
              </div>
            </div>
          ))}
    </>
  );
  return (
    <div className="path-vars">
      {error && <div className="banner error">{error}</div>}
      {data.unresolved.length > 0 &&
        (compact ? (
          <PanelSection id="path-vars" title={t("settings.pathVarsUnresolved")} count={data.unresolved.length}>
            {unresolved}
          </PanelSection>
        ) : (
          <>
            <div className="io-title">
              {t("settings.pathVarsUnresolved")} <span className="muted">{data.unresolved.length}</span>
            </div>
            {unresolved}
          </>
        ))}
      {!compact && (
        <>
          <div className="io-title">{t("settings.pathVarsSet")}</div>
          {data.set.length === 0 && <div className="muted">{t("settings.pathVarsNone")}</div>}
          {data.set.map(([n, v]) => (
            <div key={n} className="path-var">
              <span>
                <span className="mono">{n}</span> = <span className="mono selectable">{v}</span>
              </span>
              <span className="path-var-actions">
                <button className="link" onClick={() => pick(n)}>
                  {t("settings.pathVarChange")}
                </button>
                <button className="link" onClick={() => set(n, null)}>
                  {t("settings.remove")}
                </button>
              </span>
            </div>
          ))}
          <div className="path-var add">
            <input className="search" placeholder={t("settings.pathVarName")} value={name} onChange={(e) => setName(e.target.value)} />
            <input
              className="search wide"
              placeholder={t("settings.pathVarFolder")}
              value={value}
              onChange={(e) => setValue(e.target.value)}
            />
            <button
              disabled={!name.trim() || !value.trim()}
              onClick={() => set(name, value).then(() => (setName(""), setValue("")))}
            >
              {t("settings.pathVarAdd")}
            </button>
          </div>
        </>
      )}
    </div>
  );
}
