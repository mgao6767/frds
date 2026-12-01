import { app } from "./app";
import { common } from "./common";
import { data } from "./data";
import { files } from "./files";
import { lineage } from "./lineage";
import { search } from "./search";
import { settings } from "./settings";

export const en = { ...common, ...app, ...search, ...lineage, ...data, ...files, ...settings };
