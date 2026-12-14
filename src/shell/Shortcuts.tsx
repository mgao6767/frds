import { Messages, t } from "../i18n";

/** A message with no arguments. */
type Text = { [K in keyof Messages]: Messages[K] extends string ? K : never }[keyof Messages];

// The keys, as typed (or a message when they need words), and what they do.
const SHORTCUTS: [string | { key: Text }, Text][] = [
  ["Ctrl+Shift+F", "app.shortcuts.search"],
  ["Ctrl+P", "app.shortcuts.goToFile"],
  ["Alt+Left / Alt+Right", "app.shortcuts.backForward"],
  ["Ctrl+Tab / Ctrl+Shift+Tab", "app.shortcuts.nextTab"],
  ["Ctrl+W", "app.shortcuts.closeTab"],
  ["Ctrl+Shift+T", "app.shortcuts.reopenTab"],
  ["Ctrl+B", "app.shortcuts.sidebar"],
  ["F11", "app.shortcuts.focus"],
  ["Ctrl+Shift+L", "app.lineage"],
  ["Ctrl+Shift+Q", "app.query"],
  ["Ctrl+Shift+C", "app.shortcuts.copyPath"],
  ["F5", "app.shortcuts.rescan"],
  [{ key: "app.shortcuts.definitionKeys" }, "app.shortcuts.definition"],
  ["Ctrl+= / Ctrl+- / Ctrl+0", "app.shortcuts.zoom"],
  ["Ctrl+,", "app.settings"],
  [{ key: "app.shortcuts.treeKeys" }, "app.shortcuts.tree"],
  [{ key: "app.shortcuts.middleClickKeys" }, "app.shortcuts.middleClick"],
  [{ key: "app.shortcuts.doubleClickKeys" }, "app.shortcuts.doubleClick"],
];

export default function Shortcuts() {
  return (
    <div className="settings-view">
      <section className="settings-section">
        <h2>{t("app.shortcuts.title")}</h2>
        <p className="muted">{t("app.shortcuts.mac")}</p>
        <table className="shortcut-table">
          <tbody>
            {SHORTCUTS.map(([k, what]) => (
              <tr key={what}>
                <td>
                  <kbd>{typeof k === "string" ? k : t(k.key)}</kbd>
                </td>
                <td>{t(what)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
