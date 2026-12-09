// Blueprint: a study's blueprint (blueprint.toml), shown as what it does, step by
// step, with whether the compiled script still matches it; and, when turned on
// in Settings, the tools an agent builds a blueprint with, over MCP (frds
// listens; agents.ts answers). Any other TOML file is left to frds's text
// view. Nothing is written to the project.

import type { PluginApi } from "../../../../src/plugins/types.ts";
import { answerAgents } from "./agents.ts";
import { mountPlan } from "./view.ts";

export function activate(api: PluginApi) {
  api.registerViewer({ id: "frds.pro.blueprint", title: "Blueprint", extensions: ["toml"], priority: 1, mount: (element, file, ctx) => mountPlan(element, file, ctx) });
  if (api.pro && api.assetUrl) answerAgents(api.pro, api.assetUrl, api.appVersion);
}
