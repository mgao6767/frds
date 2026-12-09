// The spike's link to DuckDB: duck.py in a process of its own, one request at a time.
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { join } from "node:path";

export class Db {
  constructor() {
    this.proc = spawn("python", ["-I", join(import.meta.dirname, "duck.py")], { stdio: ["pipe", "pipe", "inherit"] });
    this.waiting = [];
    createInterface({ input: this.proc.stdout }).on("line", (line) => this.waiting.shift()?.(JSON.parse(line)));
    this.chain = Promise.resolve();
  }

  /** One request; its answer, or an Error with DuckDB's message. */
  ask(req) {
    const run = () =>
      new Promise((resolve, reject) => {
        this.waiting.push((a) => (a.error ? reject(new Error(a.error)) : resolve(a)));
        this.proc.stdin.write(JSON.stringify(req) + "\n");
      });
    const p = this.chain.then(run, run);
    this.chain = p.catch(() => {});
    return p;
  }

  load(name, path) {
    return this.ask({ op: "load", name, path });
  }
  exec(sql) {
    return this.ask({ op: "exec", sql });
  }
  async rows(sql) {
    return (await this.ask({ op: "query", sql })).rows;
  }
  async one(sql) {
    return (await this.rows(sql))[0]?.[0];
  }
  async describe(name) {
    return new Map((await this.ask({ op: "describe", name })).columns);
  }
  reset() {
    return this.ask({ op: "reset" });
  }
  close() {
    this.proc.stdin.end();
  }
}
