import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { t } from "../i18n";

/** Asked when the window is closed while frds is working in the background: keep it running in the system tray, or
 * quit. The choice is kept only when the person ticks to remember it. */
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
    <dialog ref={dialog} className="about-dialog close-dialog" onClose={onClose}>
      <div className="about-body">
        <h2>{t("app.close.title")}</h2>
        <p>{t("app.close.text")}</p>
        <label className="close-remember">
          <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
          {t("app.close.remember")}
        </label>
        <div className="about-actions">
          <button onClick={() => answer(false)}>{t("app.close.quit")}</button>
          <button className="primary" autoFocus onClick={() => answer(true)}>
            {t("app.close.keep")}
          </button>
        </div>
      </div>
    </dialog>
  );
}
