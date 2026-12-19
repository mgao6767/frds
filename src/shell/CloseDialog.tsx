import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { t } from "../i18n";
import icon from "../../src-tauri/icons/128x128.png";

/** Asked when the window is closed while frds is working in the background: keep it running in the system tray, or
 * quit. The choice is kept only when the person ticks to remember it. Esc, or a click outside, closes nothing. */
export default function CloseDialog({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [remember, setRemember] = useState(false);
  useEffect(() => {
    const d = dialog.current;
    if (d && !d.open) d.showModal();
  }, []);
  const answer = (keep: boolean) => {
    dialog.current?.close();
    void invoke("close_window_as", { keep, remember }).catch(() => {});
  };
  return (
    <dialog
      ref={dialog}
      className="close-dialog"
      onClose={onClose}
      onClick={(e) => {
        // A click on the backdrop leaves the window as it was.
        if (e.target === dialog.current) dialog.current?.close();
      }}
    >
      <div className="close-body">
        {/* frds's icon, with the dot that says it is still at work. */}
        <div className="close-mark" aria-hidden="true">
          <img src={icon} alt="" />
          <span className="close-dot" />
        </div>
        <h2>{t("app.close.title")}</h2>
        <p>{t("app.close.text")}</p>
        <div className="close-actions">
          <button className="primary" autoFocus onClick={() => answer(true)}>
            {t("app.close.keep")}
          </button>
          <button onClick={() => answer(false)}>{t("app.close.quit")}</button>
        </div>
        <label className="close-remember">
          <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
          {t("app.close.remember")}
        </label>
      </div>
    </dialog>
  );
}
