// The Node host of Blueprint's engine, for tests and the command-line server:
// DuckDB in duck.py, a process of its own, one request at a time, and the
// project's files read from `root`. frds's own host (the app) offers the same.
import { spawn } from "node:child_process";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { createInterface } from "node:readline";
import { join, relative, resolve } from "node:path";

export class Db {
  /** `root`: the project's folder; files are named relative to it. */
  constructor(root = process.cwd()) {
    this.root = resolve(root);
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

  /** A path in the project, or an error for one outside it. */
  path(file) {
    const p = resolve(this.root, file);
    if (relative(this.root, p).startsWith("..") || /^[a-z]:|^[\\/]/i.test(file)) throw new Error(`${file} is outside the project`);
    return p;
  }
  async load(name, file) {
    const path = this.path(file);
    if (!existsSync(path)) throw new Error(`no file ${file} in the project`);
    return this.ask({ op: "load", name, path });
  }
  async stat(file) {
    try {
      const st = statSync(this.path(file));
      return [st.size, st.mtimeMs];
    } catch {
      return null;
    }
  }
  async read(file) {
    try {
      return readFileSync(this.path(file), "utf8");
    } catch {
      return null;
    }
  }
  async datasets(dir = this.root, out = []) {
    for (const n of readdirSync(dir)) {
      if (n.startsWith(".")) continue;
      const p = join(dir, n);
      if (statSync(p).isDirectory()) await this.datasets(p, out);
      else if (/\.(dta|csv|csv\.gz|parquet)$/i.test(n)) out.push(relative(this.root, p).replace(/\\/g, "/"));
    }
    return out;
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
