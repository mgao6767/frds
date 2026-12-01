// Simplified Chinese messages: settings. See docs/translating.md.

import type { settings as en } from "../en/settings";
import type { Translation } from "../types";

export const settings: Translation<typeof en> = {
  "settings.language": "语言",
  "settings.languageHint": "跟随系统：若 frds 已翻译成电脑的语言则使用该语言，否则使用英语",
  "settings.languageSystem": "跟随系统",
};
