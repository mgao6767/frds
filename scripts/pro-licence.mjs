// Issue frds Pro licence keys.
//
//   node scripts/pro-licence.mjs keygen <private-key.pem>
//       Makes the signing key pair once, writes the private key (keep it out
//       of every repository) and prints the public key to put in
//       src-tauri/src/licence.rs.
//
//   node scripts/pro-licence.mjs issue <private-key.pem> --name "Holder" [--expires YYYY-MM-DD] [--id ID]
//       Prints a licence key for one holder.
//
// A key is "frds-pro-1." + the payload + "." + its Ed25519 signature, both
// base64url. The payload is JSON: { v, id, name, issued, expires }.

import { createPrivateKey, createPublicKey, generateKeyPairSync, randomUUID, sign } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";

const [cmd, file, ...rest] = process.argv.slice(2);
const flag = (name) => {
  const i = rest.indexOf(`--${name}`);
  return i >= 0 ? rest[i + 1] : undefined;
};
const raw = (key) => (key.type === "public" ? key : createPublicKey(key)).export({ format: "der", type: "spki" }).subarray(-32);
const hex = (b) => [...b].map((x) => `0x${x.toString(16).padStart(2, "0")}`).join(", ");

if (cmd === "keygen" && file) {
  if (existsSync(file)) throw new Error(`${file} exists; not replacing a signing key`);
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  writeFileSync(file, privateKey.export({ format: "pem", type: "pkcs8" }), { mode: 0o600 });
  console.log(`Private key written to ${file}. Public key for licence.rs:\n[${hex(raw(publicKey))}]`);
} else if (cmd === "issue" && file && flag("name")) {
  const key = createPrivateKey(readFileSync(file));
  const expires = flag("expires") ?? null;
  if (expires && !/^\d{4}-\d{2}-\d{2}$/.test(expires)) throw new Error("--expires takes YYYY-MM-DD");
  const payload = Buffer.from(
    JSON.stringify({ v: 1, id: flag("id") ?? randomUUID(), name: flag("name"), issued: new Date().toISOString().slice(0, 10), expires }),
  );
  const signature = sign(null, payload, key);
  console.log(`frds-pro-1.${payload.toString("base64url")}.${signature.toString("base64url")}`);
} else if (cmd === "public" && file) {
  console.log(`[${hex(raw(createPrivateKey(readFileSync(file))))}]`);
} else {
  console.error("usage: pro-licence.mjs keygen <private.pem> | issue <private.pem> --name NAME [--expires YYYY-MM-DD] [--id ID] | public <private.pem>");
  process.exit(2);
}
