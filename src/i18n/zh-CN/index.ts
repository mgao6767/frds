import type { en } from "../en";
import type { Translation } from "../types";
import { app } from "./app";
import { common } from "./common";
import { data } from "./data";
import { files } from "./files";
import { follow } from "./follow";
import { lineage } from "./lineage";
import { match } from "./match";
import { search } from "./search";
import { settings } from "./settings";

export const zhCN: Translation<typeof en> = { ...common, ...app, ...search, ...lineage, ...match, ...data, ...files, ...follow, ...settings };
