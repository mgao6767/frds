// Setting up the model that checks what the rules found (stage 2): a model
// file on this computer, run by llama.cpp's server (fetched on request), or
// the user's own subscription to a hosted model.

import type { PageContext } from "../../../../src/plugins/types.ts";
import { h, type ModelStatus } from "./ui.ts";
import type { Words } from "./words.ts";

export interface Listed {
  id: string;
  name: string;
  file: string;
  size: number;
  licence: string;
  page: string;
  link: string;
  scores: string;
  recommended: boolean;
}
export type Choice = { kind: "local"; path: string } | { kind: "openai"; endpoint: string; model: string } | { kind: "anthropic"; model: string };
export interface Models {
  listed: Listed[];
  choice: Choice | null;
  runtime: boolean;
  runtimeHere: boolean;
  status: ModelStatus;
}

const gb = (n: number) => `${(n / 1024 ** 3).toFixed(1)} GB`;
const fileName = (p: string) => p.split(/[\\/]/).pop() ?? p;

/** What the bar says of the model in use. */
export function modelLabel(w: Words, m: ModelStatus | undefined): string {
  if (!m?.using) return w.modelOff;
  const id = m.using;
  const name = id.startsWith("local:") ? id.split(":")[1].replace(/\.gguf$/i, "") : id.split(":").slice(2).join(":") || id;
  return m.checking ? w.modelChecking(name, m.checking[0], m.checking[1]) : w.modelOn(name);
}

/** The panel, drawn into `into`; `changed` is told when the model in use changes. */
export function modelPanel(into: HTMLElement, ctx: PageContext, w: Words, close: () => void, changed: () => void): void {
  const pro = ctx.pro!;
  let models: Models | null = null;
  let busy: string | null = null;
  let error: string | null = null;
  let copied: string | null = null;
  let hosted: { kind: "openai" | "anthropic"; endpoint: string; model: string; key: string } = { kind: "openai", endpoint: "https://api.openai.com/v1", model: "", key: "" };

  const act = async (label: string, f: () => Promise<Models | void>) => {
    busy = label;
    error = null;
    draw();
    try {
      const m = await f();
      models = m ?? (await pro.invoke<Models>("pro_literature_models", {}));
      changed();
    } catch (e) {
      error = String(e);
    }
    busy = null;
    draw();
  };

  const draw = () => {
    if (!models) {
      into.replaceChildren(h("div", { class: "lit-empty lit-muted" }, "…"));
      return;
    }
    const m = models;
    const choice = m.choice;
    const local = choice?.kind === "local" ? choice.path : null;
    const runtime = !m.runtimeHere
      ? h("div", { class: "lit-muted" }, w.runtimeNotHere)
      : m.runtime
        ? h("div", { class: "lit-row" }, h("span", null, `✓ ${w.runtimeReady}`), h("button", { class: "lit-link", type: "button", onclick: () => act("runtime", () => pro.invoke("pro_literature_runtime_remove", {})) }, w.runtimeRemove))
        : h(
            "div",
            { class: "lit-row" },
            h("span", { class: "lit-muted" }, w.runtimeNeeded),
            h("button", { class: "lit-button", type: "button", disabled: busy !== null, onclick: () => act("runtime", () => pro.invoke("pro_literature_runtime_fetch", {})) }, busy === "runtime" ? w.runtimeGetting : w.runtimeGet),
          );
    const listed = m.listed.map((x) =>
      h(
        "div",
        { class: `lit-model${local && fileName(local) === x.file ? " on" : ""}` },
        h("div", { class: "lit-model-head" }, h("strong", null, x.name), x.recommended ? h("span", { class: "lit-tag" }, w.recommended) : null, h("span", { class: "lit-muted" }, `${gb(x.size)} · ${x.licence}`)),
        h("div", { class: "lit-muted" }, w.measured(x.scores)),
        h(
          "div",
          { class: "lit-row" },
          h("code", { class: "lit-file" }, x.file),
          h(
            "button",
            {
              class: "lit-link",
              type: "button",
              title: x.link,
              onclick: () => {
                void navigator.clipboard.writeText(x.link).then(() => ((copied = x.id), draw()));
              },
            },
            copied === x.id ? w.copied : w.copyLink,
          ),
        ),
      ),
    );
    const pick = h(
      "button",
      {
        class: "lit-button",
        type: "button",
        disabled: busy !== null || !m.runtimeHere,
        onclick: async () => {
          const path = await ctx.pickFile(["gguf"]);
          if (path) await act("pick", () => pro.invoke<Models>("pro_literature_model_pick", { path }));
        },
      },
      busy === "pick" ? w.checkingFile : w.chooseFile,
    );
    const field = (label: string, input: HTMLInputElement | HTMLSelectElement) => h("label", { class: "lit-field" }, h("span", { class: "lit-muted" }, label), input);
    const kind = h("select", null, h("option", { value: "openai", selected: hosted.kind === "openai" }, w.openaiCompatible), h("option", { value: "anthropic", selected: hosted.kind === "anthropic" }, "Anthropic")) as HTMLSelectElement;
    kind.onchange = () => ((hosted.kind = kind.value as "openai" | "anthropic"), draw());
    const input = (key: "endpoint" | "model" | "key", type = "text", placeholder = "") => {
      const el = h("input", { type, value: hosted[key], placeholder, autocomplete: "off", spellcheck: "false" }) as HTMLInputElement;
      el.oninput = () => (hosted[key] = el.value);
      return el;
    };
    const inUse = choice
      ? h(
          "div",
          { class: "lit-note" },
          h("span", null, choice.kind === "local" ? w.inUseLocal(fileName(choice.path)) : w.inUseHosted(choice.model)),
          h("button", { class: "lit-button", type: "button", disabled: busy !== null, onclick: () => act("off", () => pro.invoke<Models>("pro_literature_model_off", {})) }, w.stopUsing),
        )
      : null;
    into.replaceChildren(
      h(
        "div",
        { class: "lit-setup" },
        h("div", { class: "lit-row" }, h("h2", null, w.setupTitle), h("button", { class: "lit-link", type: "button", onclick: close }, w.close)),
        h("p", { class: "lit-muted" }, w.setupWhat),
        inUse,
        error || m.status.error ? h("div", { class: "lit-note lit-error" }, error ?? m.status.error) : null,
        h("h3", null, w.onComputer),
        h("p", { class: "lit-muted" }, w.onComputerHow),
        runtime,
        h("div", { class: "lit-models" }, listed),
        h("div", { class: "lit-row" }, pick, local ? h("span", { class: "lit-muted" }, `✓ ${fileName(local)}`) : null),
        h("h3", null, w.ownSubscription),
        h("p", { class: "lit-muted" }, w.ownSubscriptionHow),
        h(
          "div",
          { class: "lit-form" },
          field(w.provider, kind),
          hosted.kind === "openai" ? field(w.endpoint, input("endpoint", "url", "https://api.openai.com/v1")) : null,
          field(w.modelName, input("model", "text", hosted.kind === "anthropic" ? "claude-…" : "gpt-…")),
          field(w.key, input("key", "password")),
          h(
            "button",
            {
              class: "lit-button",
              type: "button",
              disabled: busy !== null,
              onclick: () =>
                act("hosted", () =>
                  pro.invoke<Models>("pro_literature_model_hosted", { kind: hosted.kind, endpoint: hosted.kind === "openai" ? hosted.endpoint : null, model: hosted.model, key: hosted.key }),
                ).then(() => (hosted.key = "")),
            },
            w.useSubscription,
          ),
        ),
      ),
    );
  };

  draw();
  void pro
    .invoke<Models>("pro_literature_models", {})
    .then((m) => {
      models = m;
      draw();
    })
    .catch((e) => {
      error = String(e);
      models = { listed: [], choice: null, runtime: false, runtimeHere: false, status: { using: null, checking: null, error: null } };
      draw();
    });
}
