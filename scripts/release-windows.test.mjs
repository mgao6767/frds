import test from "node:test";
import assert from "node:assert/strict";
import { checkDraft, pending, verifySignature } from "./release-windows.mjs";

test("only a draft of this tag and commit can receive installers", () => {
  const draft = { isDraft: true, tagName: "v3.3.0", targetCommitish: "abc" };
  checkDraft(draft, "abc", "v3.3.0");
  for (const change of [{ isDraft: false }, { tagName: "v3.2.1" }, { targetCommitish: "main" }])
    assert.throws(() => checkDraft({ ...draft, ...change }, "abc", "v3.3.0"));
});

test("require a trusted signature from the selected certificate and a timestamp", () => {
  const valid = { status: "Valid", signer: "ABC", timestamp: "DEF" };
  verifySignature(valid, "ABC");
  for (const change of [{ status: "NotSigned" }, { signer: "XYZ" }, { timestamp: null }])
    assert.throws(() => verifySignature({ ...valid, ...change }, "ABC"));
});

test("skip matching uploads, never replace an asset or accept a missing digest", () => {
  const exe = { name: "setup.exe", digest: "sha256:a" };
  const msi = { name: "setup.msi", digest: "sha256:b" };
  const files = [exe, msi];
  assert.deepEqual(pending([], files), files);
  assert.deepEqual(pending([exe], files), [msi]);
  assert.deepEqual(pending(files, files), []);
  for (const digest of [null, "sha256:c"])
    assert.throws(() => pending([{ ...msi, digest }], files));
});
