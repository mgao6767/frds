import React from "react";
import ReactDOM from "react-dom/client";
import "@glideapps/glide-data-grid/dist/index.css";
import "./styles.css";
import "./shell/shell.css";
import { invoke } from "@tauri-apps/api/core";
import App from "./App";
import type { Settings } from "./api";
import { resolveLocale, setLocale, setSystemLocale } from "./i18n";

// Know the language before the first paint, so nothing shows in the wrong one.
Promise.all([invoke<string>("system_language"), invoke<Settings>("get_settings")])
  .then(([system, settings]) => {
    setSystemLocale(system);
    setLocale(resolveLocale(settings.language));
  })
  .catch(() => {})
  .finally(() =>
    ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
      <React.StrictMode>
        <App />
      </React.StrictMode>,
    ),
  );
