// English messages: lineage. See docs/translating.md.

export const lineage = {
  "lineage.role.sets": (lines: string) => `sets at ${lines}`,
  "lineage.role.changes": (lines: string) => `changes at ${lines}`,
  "lineage.role.uses": (n: number) => `uses on ${n} line${n === 1 ? "" : "s"}`,
  "lineage.role.has": (name: string) => `has ${name}`,
  "lineage.role.passes": (name: string) => `passes ${name} on without naming it`,
  "lineage.dup.sameFile": "Same variables, rows and file size; probably the same data saved twice",
  "lineage.dup.sameShape": "Same variables and number of rows",
  "lineage.dup.sameLabel": (label: string) => `Same label: “${label}”`,
  "lineage.dup.sameName": "Names that differ only in case or underscores",
};
