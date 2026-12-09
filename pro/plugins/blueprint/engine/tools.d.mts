// Types of tools.mjs, for the worker that runs it in frds.
export const INSTRUCTIONS: string;
export interface BlueprintHost {
  root: string;
  load(name: string, file: string): Promise<unknown>;
  exec(sql: string): Promise<unknown>;
  rows(sql: string): Promise<unknown[][]>;
  one(sql: string): Promise<unknown>;
  describe(name: string): Promise<Map<string, string>>;
  reset(): Promise<unknown>;
  stat(file: string): Promise<unknown>;
  read(file: string): Promise<string | null>;
  datasets(): Promise<string[]>;
  close(): void;
}
export function blueprintServer(db: BlueprintHost, info?: { name: string; version: string }): { handle(msg: unknown): Promise<unknown> };
