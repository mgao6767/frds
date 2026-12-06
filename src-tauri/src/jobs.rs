//! Long-running Python, Stata, R and Julia jobs that work in a project.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use sysinfo::{Disks, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Job {
    pub pid: u32,
    /// python, stata, R or julia.
    pub program: String,
    /// The script it runs, when one is named on the command line.
    pub script: Option<String>,
    /// Seconds since the Unix epoch.
    pub started: u64,
    pub memory: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskSpace {
    pub available: u64,
    pub total: u64,
}

/// The kind of program, judged by the executable name. Names differ by
/// system: `python.exe` and `StataMP-64.exe` on Windows; `Python`,
/// `StataMP`, `stata-mp` and `rsession-arm64` on macOS.
fn program_of(name: &str) -> Option<&'static str> {
    let n = name.to_lowercase();
    let n = n.trim_end_matches(".exe");
    if n.starts_with("python") || n == "pythonw" || n == "ipykernel" {
        Some("python")
    } else if n.starts_with("stata") || n.starts_with("xstata") {
        Some("stata")
    } else if n == "r" || n == "rscript" || n == "rterm" || n.starts_with("rsession") {
        Some("R")
    } else if n.starts_with("julia") {
        Some("julia")
    } else {
        None
    }
}

/// The full, long form of a path where it exists, so that a short Windows
/// name such as `JANEDO~1` or a symbolic link compares equal to the real path.
fn full(p: &Path) -> String {
    std::fs::canonicalize(p)
        .map(crate::files::strip_verbatim)
        .unwrap_or_else(|_| crate::links::normalize(p))
        .to_string_lossy()
        .to_lowercase()
}

fn inside(root: &str, p: &Path) -> bool {
    let p = full(p);
    p == root || p.starts_with(&format!("{root}{}", std::path::MAIN_SEPARATOR))
}

/// Tracks jobs between refreshes.
pub struct Monitor {
    system: System,
}

impl Default for Monitor {
    fn default() -> Self {
        Monitor { system: System::new() }
    }
}

impl Monitor {
    /// Jobs whose working folder or script is inside `root`.
    pub fn jobs(&mut self, root: &Path) -> Vec<Job> {
        self.system.refresh_processes_specifics(
            ProcessesToUpdate::All,
            true,
            ProcessRefreshKind::nothing()
                .with_memory()
                .with_cmd(UpdateKind::OnlyIfNotSet)
                .with_cwd(UpdateKind::OnlyIfNotSet)
                .with_exe(UpdateKind::OnlyIfNotSet),
        );
        let root = full(root);
        let mut out = Vec::new();
        for (pid, p) in self.system.processes() {
            let Some(program) = program_of(&p.name().to_string_lossy()) else { continue };
            let cwd = p.cwd().map(Path::to_path_buf);
            // The first argument that names a script or data file.
            let script = p.cmd().iter().skip(1).map(|a| a.to_string_lossy().into_owned()).find(|a| {
                !a.starts_with('-') && Path::new(a).extension().is_some()
            });
            let script_path = script.as_ref().map(|s| {
                let s = PathBuf::from(s);
                match (&cwd, s.is_absolute()) {
                    (Some(c), false) => c.join(s),
                    _ => s,
                }
            });
            let in_project = cwd.as_deref().is_some_and(|c| inside(&root, c))
                || script_path.as_deref().is_some_and(|s| inside(&root, s));
            if !in_project {
                continue;
            }
            out.push(Job {
                pid: pid.as_u32(),
                program: program.into(),
                script: script_path.map(|s| {
                    std::fs::canonicalize(&s)
                        .map(crate::files::strip_verbatim)
                        .unwrap_or_else(|_| crate::links::normalize(&s))
                        .to_string_lossy()
                        .into_owned()
                }),
                started: p.start_time(),
                memory: p.memory(),
            });
        }
        out.sort_by_key(|j| j.started);
        out
    }
}

/// Free and total space on the disk holding `path`.
pub fn disk_space(path: &Path) -> Option<DiskSpace> {
    let disks = Disks::new_with_refreshed_list();
    let p = path.to_string_lossy().to_lowercase();
    disks
        .list()
        .iter()
        .filter(|d| p.starts_with(&d.mount_point().to_string_lossy().to_lowercase()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| DiskSpace { available: d.available_space(), total: d.total_space() })
}

/// What frds itself uses of the computer: its own process and those it
/// starts, such as the web view's.
#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Usage {
    /// Percent of the whole computer's processors, as Task Manager counts.
    pub cpu: f32,
    pub memory: u64,
    /// Bytes per second since the last sample.
    pub read: u64,
    pub written: u64,
}

/// Samples `Usage`; processor time and bytes are measured between samples.
pub struct UsageMonitor {
    system: System,
    last: Option<Instant>,
}

impl Default for UsageMonitor {
    fn default() -> Self {
        UsageMonitor { system: System::new(), last: None }
    }
}

impl UsageMonitor {
    pub fn sample(&mut self) -> Usage {
        self.system.refresh_processes_specifics(
            ProcessesToUpdate::All,
            true,
            ProcessRefreshKind::nothing().with_cpu().with_memory().with_disk_usage().without_tasks(),
        );
        let now = Instant::now();
        let seconds = self.last.map(|t| (now - t).as_secs_f64()).filter(|s| *s > 0.0);
        self.last = Some(now);
        // frds and every process started under it.
        let mut ours: HashSet<sysinfo::Pid> = HashSet::from([sysinfo::Pid::from_u32(std::process::id())]);
        loop {
            let more: Vec<_> = self
                .system
                .processes()
                .iter()
                // On Linux a process's threads are listed too, each as a
                // child sharing its memory: they are not more processes.
                .filter(|(pid, p)| {
                    !ours.contains(*pid) && p.thread_kind().is_none() && p.parent().is_some_and(|parent| ours.contains(&parent))
                })
                .map(|(pid, _)| *pid)
                .collect();
            if more.is_empty() {
                break;
            }
            ours.extend(more);
        }
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get()) as f32;
        let mut u = Usage::default();
        for pid in &ours {
            let Some(p) = self.system.process(*pid) else { continue };
            u.cpu += p.cpu_usage() / cpus;
            u.memory += p.memory();
            if let Some(s) = seconds {
                let d = p.disk_usage();
                u.read += (d.read_bytes as f64 / s) as u64;
                u.written += (d.written_bytes as f64 / s) as u64;
            }
        }
        u.cpu = u.cpu.clamp(0.0, 100.0);
        u
    }
}

/// Jobs that were running before and are not now.
pub fn finished(before: &[Job], now: &[Job]) -> Vec<Job> {
    let alive: HashMap<u32, u64> = now.iter().map(|j| (j.pid, j.started)).collect();
    before.iter().filter(|j| alive.get(&j.pid) != Some(&j.started)).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn recognises_programs() {
        assert_eq!(program_of("python.exe"), Some("python"));
        assert_eq!(program_of("python3.12"), Some("python"));
        assert_eq!(program_of("StataMP-64.exe"), Some("stata"));
        assert_eq!(program_of("Rscript.exe"), Some("R"));
        assert_eq!(program_of("julia"), Some("julia"));
        assert_eq!(program_of("Python"), Some("python"));
        assert_eq!(program_of("StataMP"), Some("stata"));
        assert_eq!(program_of("stata-mp"), Some("stata"));
        assert_eq!(program_of("R"), Some("R"));
        assert_eq!(program_of("rsession-arm64"), Some("R"));
        assert_eq!(program_of("explorer.exe"), None);
        assert_eq!(program_of("Finder"), None);
        assert_eq!(program_of("rustc"), None);
    }

    #[test]
    fn sees_a_job_start_and_finish() {
        let dir = tempfile::tempdir().unwrap();
        let root = crate::files::strip_verbatim(dir.path().canonicalize().unwrap());
        std::fs::write(root.join("slow.py"), "import time\ntime.sleep(4)\n").unwrap();
        let Ok(mut child) = Command::new("python").arg("slow.py").current_dir(&root).spawn() else {
            eprintln!("python not available; skipping");
            return;
        };
        // Seen once it has started, however long that takes.
        let mut m = Monitor::default();
        let mut running = m.jobs(&root);
        while !running.iter().any(|j| j.pid == child.id()) && child.try_wait().unwrap().is_none() {
            std::thread::yield_now();
            running = m.jobs(&root);
        }
        let job = running.iter().find(|j| j.pid == child.id()).expect("job not found");
        assert_eq!(job.program, "python");
        assert!(job.script.as_deref().unwrap().ends_with("slow.py"));
        child.wait().unwrap();
        let now = m.jobs(&root);
        let done = finished(&running, &now);
        assert!(done.iter().any(|j| j.pid == job.pid));
        assert!(disk_space(&root).is_some_and(|d| d.total > 0));
    }

    #[test]
    fn measures_what_frds_uses() {
        let mut m = UsageMonitor::default();
        m.sample();
        let busy: u64 = (0..20_000_000u64).fold(0, |a, b| a.wrapping_add(b * b));
        assert!(busy > 0);
        std::thread::sleep(std::time::Duration::from_millis(300));
        let u = m.sample();
        assert!(u.memory > 1 << 20, "{u:?}");
        assert!(u.cpu >= 0.0 && u.cpu <= 100.0, "{u:?}");
    }
}
