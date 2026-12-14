import React from "react";
import ReactDOM from "react-dom/client";
import "./styles.css";
import "./shell/shell.css";
import "./shell/icons.css";
import { invoke } from "@tauri-apps/api/core";
import App from "./App";
import type { Settings } from "./api";
import { resolveLocale, setLocale, setSystemLocale } from "./i18n";

// The startup trace (FRDS_STARTUP_TRACE): the first mark learns whether it is on, and the rest cost nothing when not.
let tracing = true;
const mark = (name: string) => {
  if (tracing)
    invoke<boolean>("startup_mark", { name })
      .then((on) => (tracing = on))
      .catch(() => (tracing = false));
};
mark("script"); // i18n-ignore: a startup trace mark
(window as unknown as { __frdsMark: typeof mark }).__frdsMark = mark;

// Know the language before the first paint, so nothing shows in the wrong one.
Promise.all([invoke<string>("system_language"), invoke<Settings>("get_settings")])
  .then(([system, settings]) => {
    setSystemLocale(system);
    setLocale(resolveLocale(settings.language));
  })
  .catch(() => {})
  .finally(() => {
    mark("language known"); // i18n-ignore: a startup trace mark
    ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
      <React.StrictMode>
        <App />
      </React.StrictMode>,
    );
  });
