import { useEffect, useRef } from "react";
import { t } from "../i18n";
import { useEdition } from "./edition";
import icon from "../../src-tauri/icons/128x128.png";

/** What frds is for, its version and licence, in a dialog over the window. */
export default function AboutDialog({ version, onClose }: { version: string; onClose: () => void }) {
  const edition = useEdition();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = dialog.current;
    if (d && !d.open) d.showModal();
  }, []);
  return (
    <dialog
      ref={dialog}
      className="about-dialog"
      onClose={onClose}
      onClick={(e) => {
        // A click on the backdrop closes it.
        if (e.target === dialog.current) dialog.current?.close();
      }}
    >
      <div className="about-body">
        <img className="about-icon" src={icon} alt="" />
        <h2>
          frds <span className="muted">{t(edition === "pro" ? "app.about.editionPro" : "app.about.edition")} {version}</span>{/* i18n-ignore: the product name */}
        </h2>
        <p>{t("app.about.purpose")}</p>
        <p className="muted">{t("app.about.licence")}</p>
        <p className="muted">frds.io{/* i18n-ignore: the website */}</p>
        <p className="muted about-credits">{t("settings.thirdParty")}</p>
        <div className="about-actions">
          <button className="primary" autoFocus onClick={() => dialog.current?.close()}>
            {t("app.about.close")}
          </button>
        </div>
      </div>
    </dialog>
  );
}
