const SHORTCUTS: [string, string][] = [
  ["Ctrl+Shift+F", "Search the project"],
  ["Ctrl+P", "Go to a file"],
  ["Alt+Left / Alt+Right", "Back and forward (also the mouse's side buttons)"],
  ["Ctrl+Tab / Ctrl+Shift+Tab", "Next and previous tab"],
  ["Ctrl+W", "Close the tab"],
  ["Ctrl+Shift+T", "Reopen the last closed tab"],
  ["Ctrl+B", "Show or hide the side bar"],
  ["Ctrl+Shift+L", "Lineage"],
  ["Ctrl+Shift+Q", "Query"],
  ["Ctrl+Shift+C", "Copy the path of the open file"],
  ["F5", "Rescan the project"],
  ["F12 or Ctrl+click", "Go to where the selected name is defined, in a script"],
  ["Ctrl+= / Ctrl+- / Ctrl+0", "Larger, smaller and normal text"],
  ["Ctrl+,", "Settings"],
  ["Arrow keys, Enter", "Move through the file tree and open files"],
  ["Middle click on a tab", "Close it"],
  ["Double click on a tab", "Keep a preview tab open"],
];

export default function Shortcuts() {
  return (
    <div className="settings-view">
      <section className="settings-section">
        <h2>Keyboard shortcuts</h2>
        <p className="muted">On macOS, use ⌘ for Ctrl.</p>
        <table className="shortcut-table">
          <tbody>
            {SHORTCUTS.map(([k, what]) => (
              <tr key={k}>
                <td>
                  <kbd>{k}</kbd>
                </td>
                <td>{what}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
