// Nothing in frds may look like malware to Windows Security (Defender) or any antivirus. This reads frds's Rust
// (not its tests) and fails on what such software distrusts:
//
//   - starting another program, except the few listed here with why (ALLOWED). Windows' own programs are never
//     started by hand: explorer.exe started with a web address raised a false Trojan alert in 3.0.0 to 3.0.4.
//     Files, folders and web addresses are handed to the system through its own calls (ShellExecute,
//     SHOpenFolderAndSelectItems).
//   - a download that is not checked against a SHA-256 fixed in frds before it is used (fetch::download does).
//   - calls that reach into other programs, watch the keyboard, or make frds start with the computer.
//
//     node scripts/defender-check.mjs
//
// A new entry in ALLOWED needs its reason beside it, and a look at whether the system can do it without a process.
import { fileURLToPath } from "node:url";

import { rustCode } from "./rust-code.mjs";

const root = fileURLToPath(new URL("..", import.meta.url));
const DIRS = ["src-tauri/src", "pro", "crates"];

// Programs frds may start, by file: [what the line must contain, why].
const ALLOWED = {
  "src-tauri/src/files.rs": [
    ['Command::new("open")', "macOS's own way to open or reveal a file"],
    ['Command::new("xdg-open")', "Linux's own way to open a file or folder"],
  ],
  "src-tauri/src/i18n.rs": [['Command::new("/usr/bin/defaults")', "macOS: reads the system's language"]],
  "src-tauri/src/model.rs": [["Command::new(&self.inner.runtime)", "llama.cpp, fetched only when asked for and checked against its pinned SHA-256 (runtime.rs)"]],
};
// Never, whatever the reason.
const NEVER = [
  [/Command::new\(\s*"(explorer|cmd|powershell|pwsh|wscript|cscript|mshta|rundll32|regsvr32|reg|schtasks|certutil|bitsadmin|wmic|sc|net|taskkill)(\.exe)?"/i, "starts a Windows program by hand"],
  [/\b(CreateRemoteThread|WriteProcessMemory|VirtualAllocEx|NtUnmapViewOfSection|QueueUserAPC|SetWindowsHookEx|GetAsyncKeyState|RegisterHotKey)\b/, "reaches into other programs or watches the keyboard"],
  [/\b(RegSetValueEx|RegCreateKeyEx|RegSetKeyValue)\w*\b/, "writes the registry from the app (the installer does what is needed)"],
  [/CurrentVersion\\\\+Run\b|autostart|launch_at_login/i, "makes frds start with the computer"],
  [/\b(AdjustTokenPrivileges|SeDebugPrivilege|runas)\b/, "asks for more rights"],
];

// Test code ships to nobody (tests, examples and benches, and each file's own test modules); all else is read.
const files = rustCode(root, DIRS, ["target", "node_modules", "dist", "tests", "examples", "benches", "bench"]);

const problems = [];
const used = new Set();
let lines = 0;
for (const { rel, lines: code, inTests } of files) {
  code.forEach((line, i) => {
    if (inTests.has(i)) return;
    lines++;
    if (/^\s*\/\//.test(line)) return;
    for (const [what, why] of NEVER) if (what.test(line)) problems.push(`${rel}:${i + 1}: ${why}: ${line.trim()}`);
    if (/Command::new\(/.test(line)) {
      const allowed = (ALLOWED[rel] ?? []).find(([has]) => line.includes(has));
      if (allowed) used.add(allowed);
      else problems.push(`${rel}:${i + 1}: starts a program that is not listed in scripts/defender-check.mjs: ${line.trim()}`);
    }
    // A download names its SHA-256: fetch::download takes it, and nothing else fetches a file to keep.
    if (/fetch::download\(/.test(line) && !/sha256/.test(line)) problems.push(`${rel}:${i + 1}: a download without its SHA-256: ${line.trim()}`);
  });
}
// An entry nothing matches means the list or this check no longer fits the code.
for (const [rel, list] of Object.entries(ALLOWED))
  for (const entry of list) if (!used.has(entry)) problems.push(`${rel}: listed in scripts/defender-check.mjs but not found: ${entry[0]}`);
for (const p of problems) console.log(p);
console.log(`${lines} lines of ${files.length} files checked, ${problems.length} problems`);
process.exit(problems.length ? 1 : 0);
