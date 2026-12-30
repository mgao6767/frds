// Windows only. The certificate stays on SimplySign's virtual card.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, rmdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const repo = "mgao6767/frds";
const version = JSON.parse(readFileSync(join(root, "package.json"))).version;
const tag = "v" + version;
const timestampUrl = "http://time.certum.pl";

function run(program, args, inherit = false) {
  return execFileSync(program, args, {
    cwd: root, encoding: "utf8", stdio: inherit ? "inherit" : ["ignore", "pipe", "inherit"],
  })?.trim();
}

function windows(command) {
  return run("powershell.exe", ["-NoProfile", "-NonInteractive", "-Command",
    "$ErrorActionPreference = 'Stop'; Import-Module (Join-Path $PSHOME 'Modules\\Microsoft.PowerShell.Security'); " + command]);
}

function tools() {
  const tool = windows(String.raw`
    $sdk = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Windows Kits\10\bin'
    Get-ChildItem (Join-Path $sdk '*\x64\signtool.exe') |
      Sort-Object { [version]$_.Directory.Parent.Name } -Descending |
      Select-Object -First 1 -ExpandProperty FullName`);
  if (!tool) throw Error("Install Windows SDK Signing Tools.");
  console.log(tool);
  const certs = JSON.parse(windows(String.raw`
    $now = Get-Date
    $cards = @(Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert |
      Where-Object { $_.Issuer -match 'Certum' -and $_.HasPrivateKey -and
        $_.NotBefore -le $now -and $_.NotAfter -gt $now } |
      Select-Object Thumbprint, Subject, @{Name='Expiry';Expression={$_.NotAfter.ToString('yyyy-MM-dd')}})
    ConvertTo-Json -InputObject $cards -Compress`));
  const pin = process.env.FRDS_SIGNING_THUMBPRINT?.toUpperCase();
  const matching = certs.filter(c => !pin || c.Thumbprint === pin);
  if (!matching.length) throw Error("No matching valid Certum certificate. Connect SimplySign Desktop and check FRDS_SIGNING_THUMBPRINT.");
  if (matching.length > 1) throw Error("Multiple Certum certificates. Set FRDS_SIGNING_THUMBPRINT to select one.");
  const cert = matching[0];
  console.log("Signing as", cert.Subject, "until", cert.Expiry, cert.Thumbprint);
  return { tool, thumbprint: cert.Thumbprint };
}

export function checkDraft(draft, sha, expectedTag) {
  if (!draft.isDraft || draft.tagName !== expectedTag || draft.targetCommitish !== sha)
    throw Error("Expected an unpublished draft for " + expectedTag + " at " + sha);
}

function draftAt(sha) {
  if (run("git", ["rev-parse", "HEAD"]) !== sha ||
      run("git", ["status", "--porcelain", "--", ".", ":(exclude).codex/"]))
    throw Error("Build the clean release commit. Check git status.");
  const draft = JSON.parse(run("gh", ["release", "view", tag, "--repo", repo,
    "--json", "isDraft,tagName,targetCommitish,assets,databaseId"]));
  checkDraft(draft, sha, tag);
  return draft;
}

export function verifySignature(signature, thumbprint) {
  if (signature.status !== "Valid" || !signature.timestamp || signature.signer !== thumbprint)
    throw Error("Missing timestamp, invalid signature or unexpected signing certificate.");
}

function verify(file, { tool, thumbprint }) {
  run(tool, ["verify", "/pa", "/all", "/tw", file], true);
  const literal = file.replaceAll("'", "''");
  verifySignature(JSON.parse(windows(`
    $s = Get-AuthenticodeSignature -LiteralPath '${literal}'
    @{status=$s.Status.ToString(); signer=$s.SignerCertificate.Thumbprint;
      timestamp=$s.TimeStamperCertificate.Thumbprint} | ConvertTo-Json -Compress`)), thumbprint);
}

export function pending(assets, files) {
  return files.filter(file => {
    const existing = assets.find(a => a.name === file.name);
    if (!existing) return true;
    if (existing.digest !== file.digest) throw Error("Refusing to replace " + file.name);
    return false;
  });
}

// Use one real signature on a fresh program that does nothing. Never run it.
function testSigning(signing) {
  const dir = mkdtempSync(join(tmpdir(), "frds-signing-"));
  const source = join(dir, "Test.cs");
  const exe = join(dir, "Test.exe");
  try {
    writeFileSync(source, "class Test { static void Main() {} }", { flag: "wx" });
    const compiler = join(process.env.SystemRoot, "Microsoft.NET", "Framework64", "v4.0.30319", "csc.exe");
    run(compiler, ["/nologo", "/out:" + exe, source], true);
    run(signing.tool, ["sign", "/sha1", signing.thumbprint, "/fd", "SHA256",
      "/tr", timestampUrl, "/td", "SHA256", exe], true);
    verify(exe, signing);
    console.log("Signing test passed. Windows verified the selected publisher and timestamp.");
  } finally {
    rmSync(exe, { force: true });
    rmSync(source, { force: true });
    rmdirSync(dir);
  }
}

function main(args) {
  if (args.length === 1 && args[0] === "--test") return testSigning(tools());
  if (args.length > 1 || (args.length && args[0] !== "--check")) throw Error("Expected --check, --test or no arguments.");
  run("gh", ["auth", "status", "--hostname", "github.com", "--active"]);
  run(process.execPath, ["node_modules/@tauri-apps/cli/tauri.js", "--version"], true);
  const signing = tools();
  if (args.length) return;
  const sha = run("git", ["rev-parse", "HEAD"]);
  const draft = draftAt(sha);
  if (!run("rustc", ["-vV"]).includes("host: x86_64-pc-windows-msvc") ||
      process.env.CARGO_BUILD_TARGET || process.env.CARGO_TARGET_DIR)
    throw Error("Use the native Windows x64 MSVC toolchain and default Cargo build directory.");
  const dir = join(root, "src-tauri", "target", "release");
  const config = { bundle: { windows: {
    certificateThumbprint: signing.thumbprint, digestAlgorithm: "sha256",
    timestampUrl, tsp: true,
  } } };
  console.log("Building", tag, "and signing the app and installers. Keep SimplySign connected.");
  const start = Date.now();
  run(process.execPath, ["node_modules/@tauri-apps/cli/tauri.js", "build",
    "--bundles", "nsis,msi", "--config", JSON.stringify(config), "--", "--locked"], true);
  verify(join(dir, "frds.exe"), signing);
  const files = [["nsis", `frds_${version}_x64-setup.exe`], ["msi", `frds_${version}_x64_en-US.msi`]]
    .map(([folder, name]) => {
      const path = join(dir, "bundle", folder, name);
      if (statSync(path).mtimeMs < start) throw Error("Stale installer " + name);
      verify(path, signing);
      const digest = "sha256:" + createHash("sha256").update(readFileSync(path)).digest("hex");
      return { name, path, digest };
    });
  const current = () => {
    const latest = draftAt(sha);
    if (latest.databaseId !== draft.databaseId) throw Error("Release draft changed.");
    return pending(latest.assets, files);
  };
  const uploads = current();
  for (const file of uploads) {
    if (!current().includes(file)) continue;
    run("gh", ["release", "upload", tag, file.path, "--repo", repo], true);
  }
  if (current().length) throw Error("Missing uploaded installer.");
  console.log("Verified both downloads on the draft. Review and publish manually.");
}

if (import.meta.main) {
  try { main(process.argv.slice(2)); }
  catch (error) { console.error(error.message); process.exitCode = 1; }
}
