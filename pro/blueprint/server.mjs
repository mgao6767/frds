// Blueprint's MCP server under Node, over stdio: for tests and development.
// frds itself serves the same tools while it is open (Settings, frds Pro).
//
//   node pro/blueprint/server.mjs --project <folder> [--log <file>]
//
// It reads the project's files and writes nothing there: the blueprint and
// the compiled script are answered to the agent, which saves them. With
// --log, every call and its answer are appended to <file> (outside the
// project).

import { appendFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { blueprintServer } from "../plugins/blueprint/engine/tools.mjs";
import { Db } from "./db.mjs";

const arg = (n) => {
  const i = process.argv.indexOf(`--${n}`);
  return i > 0 ? process.argv[i + 1] : null;
};
const db = new Db(arg("project") ?? process.cwd());
const logFile = arg("log");
const server = blueprintServer(db, { name: "frds-blueprint", version: "dev" });

let queue = Promise.resolve();
createInterface({ input: process.stdin }).on("line", (line) => {
  queue = queue
    .then(async () => {
      let msg;
      try {
        msg = JSON.parse(line);
      } catch {
        return;
      }
      const answer = await server.handle(msg);
      if (logFile && msg.method === "tools/call") appendFileSync(logFile, JSON.stringify({ at: new Date().toISOString(), tool: msg.params?.name, args: msg.params?.arguments, answer: answer?.result }) + "\n");
      if (answer) process.stdout.write(JSON.stringify(answer) + "\n");
    })
    .catch(() => {});
});
process.stdin.on("end", () => queue.then(() => (db.close(), process.exit(0))));
