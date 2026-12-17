//! frds Pro's Literature, stage 2: asking a language model the engine's
//! questions (`frds_pro_literature::model`). A provider is either llama.cpp's
//! server run on this computer on a model file the user chose, or a hosted
//! model with the user's own key. Answers are JSON in the question's shape.
//!
//! The local server is started on first use, on 127.0.0.1 and a free port,
//! and stopped after five idle minutes and when frds no longer needs it; it
//! is never left running.

use std::io::Read;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use frds_pro_literature::model::{Question, Style, TemplateQuestion};
use serde_json::{json, Value};

use crate::error::{Error, Result};

/// Answers a question with the model's text (JSON in the question's shape, if it behaved).
pub trait Provider: Send + Sync {
    /// Which model this is, for keeping results: changing it reads papers again.
    fn id(&self) -> String;
    fn ask(&self, q: &Question, max_tokens: u32) -> Result<String>;
    /// How it is asked: instructions with a schema, or a template (an extraction model such as NuExtract).
    fn style(&self) -> Style {
        Style::Chat
    }
    /// Whether it reads a whole paper: a hosted model does; a model on this computer, whose
    /// context is small, reads an excerpt.
    fn whole(&self) -> bool {
        true
    }
    /// A template model's answer: the document as the message, the template and instructions in the chat template.
    fn ask_template(&self, _q: &TemplateQuestion, _max_tokens: u32) -> Result<String> {
        Err(Error::Other("this model is not asked with templates".into()))
    }
}

/// A template model's text without what may wrap the JSON (a fence, a model's thinking).
fn unwrap_json(text: &str) -> String {
    frds_pro_literature::model::unwrap_json(text).to_string()
}

/// The context the local server is started with: the long excerpt fits (about 16,000 tokens at most) with room to answer.
const CONTEXT: u32 = 20_480;
/// A mixture of experts' context: a whole paper (capped to fit, `brief::MOST_LOCAL_PAPER_CHARS`)
/// and its brief. Twice as much leaves less GPU memory for the experts: on an RTX 3080 it wrote at
/// 33 tokens a second, against 37, and read at 1,640 against 2,030.
const WHOLE_CONTEXT: u32 = 65_536;

/// A mixture of experts, fast enough with its experts in memory: not held to the GPU, and it reads
/// whole papers.
pub fn mixture(model: &Path) -> bool {
    frds_pro_literature::model::mixture(&model.file_name().unwrap_or_default().to_string_lossy())
}
const START_WAIT: Duration = Duration::from_secs(240);
const IDLE: Duration = Duration::from_secs(300);
/// A whole paper read by a mixture of experts partly in memory takes up to ten minutes.
const ANSWER_WAIT: Duration = Duration::from_secs(1200);

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder().timeout_global(Some(timeout)).http_status_as_error(false).build().into()
}

/// What a provider's refusal means, in a line, never with the key.
fn refused(status: u16, body: &str) -> Error {
    let why = match status {
        401 | 403 => "the provider refused the key".to_string(),
        429 => "the provider says too many requests, or no credit left".to_string(),
        _ => format!("the model answered {status}"),
    };
    // A provider's own message helps (a model name it does not know); keep it short.
    let detail: String = body.chars().filter(|c| !c.is_control()).take(160).collect();
    let why = if detail.is_empty() { why } else { format!("{why}: {detail}") };
    // A request turned down for what it held (too long a paper) is that paper's; a refused key,
    // a model or address not found, a timeout or a server error is every paper's.
    match status {
        400..=499 if !matches!(status, 401 | 403 | 404 | 408 | 429) => Error::Paper(why),
        _ => Error::Other(why),
    }
}

fn chat_body(q: &Question, max_tokens: u32, model: Option<&str>) -> Value {
    let mut body = json!({
        "messages": [{ "role": "system", "content": q.system }, { "role": "user", "content": q.user }],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": { "type": "json_schema", "json_schema": { "name": "answer", "schema": q.schema } },
        // Qwen3 thinks aloud first unless told not to; other templates ignore this.
        "chat_template_kwargs": { "enable_thinking": false },
    });
    if model.is_none() {
        // llama.cpp turns the schema into a grammar for the answer's shape; the model never reads
        // its descriptions (what each kind and design means), so they go in the instructions too.
        body["messages"][0]["content"] = json!(format!("{}\n\nAnswer with JSON in this schema, whose descriptions say what each field holds:\n{}", q.system, q.schema));
    }
    if q.long && model.is_none() {
        // Greedy decoding makes a quantized local model repeat itself in a long answer; Qwen's
        // own settings for answering without thinking.
        body["temperature"] = json!(0.7);
        body["top_p"] = json!(0.8);
        body["top_k"] = json!(20);
        body["presence_penalty"] = json!(1.0);
    }
    if let Some(m) = model {
        body["model"] = json!(m);
        // A hosted reasoning model takes no temperature.
        let o = body.as_object_mut().unwrap();
        o.remove("chat_template_kwargs");
        o.remove("temperature");
    }
    body
}

fn chat_content(v: &Value) -> Result<String> {
    // Stopped at the most it may write: what it wrote is not a whole answer.
    if v["choices"][0]["finish_reason"].as_str() == Some("length") {
        return Err(Error::Paper(CUT_SHORT.into()));
    }
    v["choices"][0]["message"]["content"].as_str().map(str::to_string).ok_or_else(|| Error::Other("the model's answer had no text".into()))
}

pub(crate) const CUT_SHORT: &str = "the model's answer was cut short";

fn post(agent: &ureq::Agent, url: &str, headers: &[(&str, &str)], body: &Value) -> Result<Value> {
    let mut req = agent.post(url);
    for (k, v) in headers {
        req = req.header(*k, *v);
    }
    let mut res = req.send_json(body).map_err(|e| Error::Other(format!("the model could not be reached: {e}")))?;
    let status = res.status().as_u16();
    let text = res.body_mut().read_to_string().unwrap_or_default();
    if status >= 400 {
        return Err(refused(status, &text));
    }
    serde_json::from_str(&text).map_err(|_| Error::Other("the model's answer was not JSON".into()))
}

/// Every local model's server frds made, to stop as it quits.
static SERVERS: Mutex<Vec<std::sync::Weak<Inner>>> = Mutex::new(Vec::new());

/// Stop every local model's server: frds is quitting.
pub fn stop_all() {
    for s in std::mem::take(&mut *SERVERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)) {
        if let Some(i) = s.upgrade() {
            i.stop();
        }
    }
}

/// Stop the local servers that read papers (not search by meaning's), now, answering or not:
/// the user turned briefs off and wants the memory and GPU back. They start again when asked.
pub fn stop_readers() {
    for s in SERVERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter() {
        if let Some(i) = s.upgrade() {
            if !i.args.iter().any(|a| a == "--embedding") {
                i.stop();
            }
        }
    }
}

/// A server ends when frds does, however it ends: on Windows, by a job that closes with frds.
#[cfg(windows)]
fn tie_to_frds(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let job = *JOB.get_or_init(|| unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return 0;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info as *const _ as *const std::ffi::c_void, std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32);
        job as usize
    });
    if job != 0 {
        unsafe { AssignProcessToJobObject(job as _, child.as_raw_handle() as _) };
    }
}

#[cfg(not(windows))]
fn tie_to_frds(_: &Child) {}

struct Running {
    child: Child,
    port: u16,
    /// Answering: false while the model loads.
    ready: bool,
}

struct Inner {
    runtime: PathBuf,
    model: PathBuf,
    /// What the server is started with besides the model and its port.
    args: Vec<String>,
    /// The server, loading or answering. Held only for a moment, never through the load, so
    /// stopping (from the window, say) does not wait for a model to load.
    running: Mutex<Option<Running>>,
    /// One start at a time: a second question waits for the server the first is starting.
    start: Mutex<()>,
    last: Mutex<Instant>,
    /// Questions being answered: a server answering is not idle, however long the answer takes.
    busy: std::sync::atomic::AtomicUsize,
    /// Where the server's own messages go (why it would not start).
    log: PathBuf,
}

impl Inner {
    fn stop(&self) {
        if let Some(mut r) = self.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
            let _ = r.child.kill();
            let _ = r.child.wait();
        }
    }

    /// Stop the server when it has not been asked anything for `idle`.
    /// Whether nothing has been asked for `idle` and nothing is being answered.
    fn idle(&self, idle: Duration) -> bool {
        self.busy.load(std::sync::atomic::Ordering::SeqCst) == 0 && self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner).elapsed() >= idle
    }

    /// Marks a question being answered until the mark is dropped.
    fn asking(&self) -> Asking<'_> {
        self.busy.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        *self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Instant::now();
        Asking(self)
    }

    fn stop_if_idle(&self, idle: Duration) -> bool {
        if self.idle(idle) && self.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some() {
            self.stop();
            return true;
        }
        false
    }
}

/// A question being answered by a local server; when it ends, the server's idle time starts.
struct Asking<'a>(&'a Inner);

impl Drop for Asking<'_> {
    fn drop(&mut self) {
        *self.0.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Instant::now();
        self.0.busy.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The server is llama.cpp's CUDA build: its CUDA library is beside it.
fn cuda(runtime: &Path) -> bool {
    let lib = if cfg!(windows) { "ggml-cuda.dll" } else { "libggml-cuda.so" };
    runtime.parent().is_some_and(|d| d.join(lib).exists())
}

/// llama.cpp's server, on this computer, on a model file the user chose.
pub struct Local {
    inner: Arc<Inner>,
    whole: bool,
}

impl Local {
    /// The whole model on the GPU (when there is one): a model that does not fit there does not
    /// load, and says so, rather than run part on the CPU many times slower. A mixture of experts
    /// is placed by llama.cpp, as much on the GPU as fits and its experts in memory, and given a
    /// whole paper's context.
    pub fn new(runtime: &Path, model: &Path) -> Local {
        if mixture(model) {
            // Flash attention and larger batches read a paper faster (Qwen4 35B-A3B on a 10 GB GPU,
            // Vulkan: 440 tokens a second, from 265; CUDA, in batches of 2,048: 1,450); batches
            // larger still take GPU memory from the model and slow the writing (CUDA: 34 tokens a
            // second at 2,048, 19 at 4,096; Vulkan: 25 at 1,024, 20 at 2,048).
            let batch = if cuda(runtime) { "2048" } else { "1024" };
            let mut l = Self::with(runtime, model, &["-c", &WHOLE_CONTEXT.to_string(), "--jinja", "-fa", "on", "-b", "2048", "-ub", batch], "llama");
            l.whole = true;
            return l;
        }
        Self::with(runtime, model, &["-c", &CONTEXT.to_string(), "-ngl", "99", "--jinja"], "llama")
    }

    /// A server with settings of its own, for measuring (`brief::tests::bench_brief`).
    #[cfg(test)]
    pub(crate) fn tuned(runtime: &Path, model: &Path, args: &[&str], whole: bool) -> Local {
        let mut l = Self::with(runtime, model, args, "llama-bench");
        l.whole = whole;
        l
    }

    /// The server for an embedding model: what search by meaning asks for a text's vector.
    pub fn embedder(runtime: &Path, model: &Path) -> Local {
        Self::with(runtime, model, &["-c", "2048", "-b", "2048", "-ub", "2048", "-ngl", "99", "--embedding", "--pooling", "mean"], "llama-embed")
    }

    fn with(runtime: &Path, model: &Path, args: &[&str], name: &str) -> Local {
        // Among frds's temporary files, which is one of the folders it may write in (own.rs).
        let log = std::env::temp_dir().join("frds").join(format!("{name}-{}.log", std::process::id()));
        let args = args.iter().map(|a| a.to_string()).collect();
        let inner = Arc::new(Inner { runtime: runtime.into(), model: model.into(), args, running: Mutex::new(None), start: Mutex::new(()), last: Mutex::new(Instant::now()), busy: Default::default(), log });
        SERVERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(Arc::downgrade(&inner));
        // Stops the server when idle; ends when the provider is dropped.
        let weak = Arc::downgrade(&inner);
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(30));
            match weak.upgrade() {
                Some(i) => {
                    i.stop_if_idle(IDLE);
                }
                None => break,
            }
        });
        Local { inner, whole: false }
    }

    fn port(&self) -> Result<u16> {
        let _one = self.inner.start.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        {
            let mut running = self.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(r) = running.as_mut() {
                if r.ready && matches!(r.child.try_wait(), Ok(None)) {
                    return Ok(r.port);
                }
                let _ = r.child.kill();
                let _ = r.child.wait();
                *running = None;
            }
        }
        let port = TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map_err(|e| Error::Other(e.to_string()))?.port();
        if let Some(dir) = self.inner.log.parent() {
            crate::own::create_dir_all(dir).map_err(|e| Error::Other(e.to_string()))?;
        }
        let log = crate::own::create(&self.inner.log).map_err(|e| Error::Other(e.to_string()))?;
        let mut cmd = Command::new(&self.inner.runtime);
        cmd.arg("-m")
            .arg(&self.inner.model)
            .args(&self.inner.args)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // No console window.
            cmd.creation_flags(0x0800_0000);
        }
        let child = cmd.spawn().map_err(|e| Error::Other(format!("the model's runtime could not start: {e}")))?;
        tie_to_frds(&child);
        let pid = child.id();
        *self.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Running { child, port, ready: false });
        self.wait_ready(pid, port, START_WAIT)
    }

    /// Wait for the server started (`pid`) to answer on `port`, for at most `most`. Stopped
    /// meanwhile, it is gone from `running` and the wait ends at once.
    fn wait_ready(&self, pid: u32, port: u16, most: Duration) -> Result<u16> {
        let health = agent(Duration::from_secs(2));
        let start = Instant::now();
        loop {
            {
                let mut running = self.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some(r) = running.as_mut().filter(|r| r.child.id() == pid) else {
                    return Err(Error::Other("the model was stopped as it loaded".into()));
                };
                if let Ok(Some(status)) = r.child.try_wait() {
                    *running = None;
                    drop(running);
                    if self.log_says("failed to fit params") {
                        return Err(Error::Other(crate::t!("literature.noFit")));
                    }
                    return Err(Error::Other(format!("the model's runtime stopped ({status}): {}", self.last_log_line())));
                }
            }
            if health.get(&format!("http://127.0.0.1:{port}/health")).call().is_ok_and(|r| r.status() == 200) {
                let mut running = self.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                return match running.as_mut().filter(|r| r.child.id() == pid) {
                    Some(r) => {
                        r.ready = true;
                        Ok(port)
                    }
                    None => Err(Error::Other("the model was stopped as it loaded".into())),
                };
            }
            if start.elapsed() > most {
                let taken = {
                    let mut running = self.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if running.as_ref().is_some_and(|r| r.child.id() == pid) {
                        running.take()
                    } else {
                        None
                    }
                };
                if let Some(mut r) = taken {
                    let _ = r.child.kill();
                    let _ = r.child.wait();
                }
                return Err(Error::Other(format!("the model did not load in {} s: {}", most.as_secs(), self.last_log_line())));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    /// Whether the runtime's log holds these words.
    fn log_says(&self, words: &str) -> bool {
        std::fs::read_to_string(&self.inner.log).is_ok_and(|s| s.contains(words))
    }

    fn last_log_line(&self) -> String {
        let mut s = String::new();
        let _ = std::fs::File::open(&self.inner.log).and_then(|mut f| f.read_to_string(&mut s));
        s.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").chars().take(200).collect()
    }
}

impl Local {
    /// The vectors of `texts`, from an embedding model's server.
    pub fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let _asking = self.inner.asking();
        let port = self.port()?;
        embeddings(&format!("http://127.0.0.1:{port}"), texts)
    }
}

/// The vectors of `texts` from an OpenAI-style embeddings endpoint at `base` (`/v1/embeddings`).
pub fn embeddings(base: &str, texts: &[String]) -> Result<Vec<Vec<f32>>> {
    let v = post(&agent(Duration::from_secs(120)), &format!("{base}/v1/embeddings"), &[], &serde_json::json!({ "input": texts }))?;
    let mut data: Vec<(usize, Vec<f32>)> = v["data"]
        .as_array()
        .map(|a| a.iter().map(|d| (d["index"].as_u64().unwrap_or(0) as usize, d["embedding"].as_array().map(|e| e.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()).unwrap_or_default())).collect())
        .unwrap_or_default();
    data.sort_by_key(|d| d.0);
    if data.len() != texts.len() || data.iter().any(|d| d.1.is_empty()) {
        return Err(Error::Other("the embedding model's answer was not a vector for each text".into()));
    }
    Ok(data.into_iter().map(|d| d.1).collect())
}

impl Drop for Local {
    fn drop(&mut self) {
        self.inner.stop();
    }
}

impl Provider for Local {
    fn id(&self) -> String {
        let size = std::fs::metadata(&self.inner.model).map(|m| m.len()).unwrap_or(0);
        format!("local:{}:{size}", self.inner.model.file_name().unwrap_or_default().to_string_lossy())
    }

    fn ask(&self, q: &Question, max_tokens: u32) -> Result<String> {
        let _asking = self.inner.asking();
        let port = self.port()?;
        let v = post(&agent(ANSWER_WAIT), &format!("http://127.0.0.1:{port}/v1/chat/completions"), &[], &chat_body(q, max_tokens, None))?;
        chat_content(&v)
    }

    fn whole(&self) -> bool {
        self.whole
    }

    fn style(&self) -> Style {
        frds_pro_literature::model::style_of(&self.inner.model.file_name().unwrap_or_default().to_string_lossy())
    }

    fn ask_template(&self, q: &TemplateQuestion, max_tokens: u32) -> Result<String> {
        let _asking = self.inner.asking();
        let port = self.port()?;
        let body = json!({
            "messages": [{ "role": "user", "content": q.document }],
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": { "template": q.template.to_string(), "instructions": q.instructions, "enable_thinking": false },
        });
        let v = post(&agent(ANSWER_WAIT), &format!("http://127.0.0.1:{port}/v1/chat/completions"), &[], &body)?;
        Ok(unwrap_json(&chat_content(&v)?))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Any OpenAI-compatible endpoint (OpenAI, OpenRouter, a server of one's own).
    OpenAi,
    Anthropic,
}

/// A schema as structured output takes it: every object closed and every property required, and
/// no bounds it does not read (lengths, counts).
fn strict(schema: &Value) -> Value {
    match schema {
        Value::Object(o) => {
            let mut out = serde_json::Map::new();
            for (k, v) in o {
                if matches!(k.as_str(), "maxLength" | "minLength" | "maxItems" | "minItems" | "maximum" | "minimum" | "pattern" | "format") {
                    continue;
                }
                out.insert(k.clone(), strict(v));
            }
            if out.get("type").and_then(Value::as_str) == Some("object") || out.contains_key("properties") {
                let keys: Vec<Value> = out.get("properties").and_then(Value::as_object).map(|p| p.keys().map(|k| json!(k)).collect()).unwrap_or_default();
                out.insert("required".into(), Value::Array(keys));
                out.insert("additionalProperties".into(), json!(false));
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(strict).collect()),
        other => other.clone(),
    }
}

/// A hosted model with the user's own key.
pub struct Hosted {
    pub kind: Kind,
    pub endpoint: String,
    pub model: String,
    pub key: String,
}

pub const ANTHROPIC_ENDPOINT: &str = "https://api.anthropic.com/v1";

impl Provider for Hosted {
    fn id(&self) -> String {
        format!("{:?}:{}:{}", self.kind, self.endpoint, self.model).to_lowercase()
    }

    fn ask(&self, q: &Question, max_tokens: u32) -> Result<String> {
        let a = agent(ANSWER_WAIT);
        let base = self.endpoint.trim_end_matches('/');
        match self.kind {
            Kind::OpenAi => {
                let auth = format!("Bearer {}", self.key);
                let v = post(&a, &format!("{base}/chat/completions"), &[("Authorization", &auth)], &chat_body(q, max_tokens, Some(&self.model)))?;
                chat_content(&v)
            }
            Kind::Anthropic => {
                // The answer in the question's shape (structured output); current models take no
                // temperature and no forced tool.
                let body = json!({
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "system": q.system,
                    "messages": [{ "role": "user", "content": q.user }],
                    "output_config": { "format": { "type": "json_schema", "schema": strict(&q.schema) } },
                });
                let v = post(&a, &format!("{base}/messages"), &[("x-api-key", &self.key), ("anthropic-version", "2023-06-01")], &body)?;
                match v["stop_reason"].as_str() {
                    Some("refusal") => return Err(Error::Paper("the model declined to answer".into())),
                    Some("max_tokens") => return Err(Error::Paper(CUT_SHORT.into())),
                    _ => {}
                }
                let text: String = v["content"].as_array().into_iter().flatten().filter(|x| x["type"] == "text").filter_map(|x| x["text"].as_str()).collect();
                Some(text).filter(|t| !t.trim().is_empty())
                    .ok_or_else(|| Error::Other("the model's answer had no text".into()))
            }
        }
    }
}

/// The user's key for a hosted provider, kept in the system's keychain.
pub mod keys {
    use super::Kind;
    use crate::error::{Error, Result};

    /// The keychain's name for frds's keys; end-to-end tests of a development build use one of their own, so a
    /// test never touches a real key.
    fn service() -> String {
        #[cfg(debug_assertions)]
        if let Ok(s) = std::env::var("FRDS_KEYRING_SERVICE") {
            return s;
        }
        "frds".into()
    }

    fn entry(kind: Kind) -> Result<keyring::Entry> {
        keyring::Entry::new(&service(), &format!("literature-{kind:?}").to_lowercase()).map_err(|e| Error::Other(e.to_string()))
    }

    pub fn set(kind: Kind, key: &str) -> Result<()> {
        entry(kind)?.set_password(key).map_err(|e| Error::Other(e.to_string()))
    }

    pub fn get(kind: Kind) -> Result<String> {
        entry(kind)?.get_password().map_err(|_| Error::Other("no key is kept for this provider".into()))
    }

    pub fn remove(kind: Kind) {
        if let Ok(e) = entry(kind) {
            let _ = e.delete_credential();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};

    /// A server answering each connection with the next canned (status, body); it records each request's body.
    pub(crate) fn fake(answers: Vec<(u16, String)>) -> (u16, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = seen.clone();
        std::thread::spawn(move || {
            for (status, body) in answers {
                let Ok((mut c, _)) = l.accept() else { return };
                let mut r = BufReader::new(c.try_clone().unwrap());
                let mut len = 0;
                let mut head = String::new();
                loop {
                    let mut line = String::new();
                    if r.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                    head.push_str(&line);
                }
                let mut b = vec![0; len];
                let _ = r.read_exact(&mut b);
                s.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(format!("{head}\n{}", String::from_utf8_lossy(&b)));
                let _ = write!(c, "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        (port, seen)
    }

    fn q() -> Question {
        Question { system: "sys".into(), user: "paper".into(), schema: json!({ "type": "object" }), long: false }
    }

    #[test]
    fn a_local_model_reads_the_schema_a_hosted_one_is_given_it() {
        let mut q = q();
        q.schema = json!({ "type": "object", "properties": { "kind": { "type": "string", "description": "theory: a model's propositions" } } });
        let local = chat_body(&q, 10, None);
        assert!(local["messages"][0]["content"].as_str().unwrap().contains("theory: a model's propositions"));
        let hosted = chat_body(&q, 10, Some("m1"));
        assert_eq!(hosted["messages"][0]["content"], "sys", "a hosted model reads the schema's descriptions itself");
    }

    #[test]
    fn a_server_answering_a_long_question_is_not_idle() {
        let dir = std::env::temp_dir();
        let l = Local::new(&dir.join("x"), &dir.join("m.gguf"));
        *l.inner.last.lock().unwrap() = Instant::now() - Duration::from_secs(3600);
        assert!(l.inner.idle(IDLE));
        let asking = l.inner.asking();
        *l.inner.last.lock().unwrap() = Instant::now() - Duration::from_secs(3600);
        assert!(!l.inner.idle(IDLE), "an answer taking an hour does not make the server idle");
        drop(asking);
        assert!(!l.inner.idle(IDLE), "its idle time starts when the answer ends");
    }

    #[test]
    fn hosted_openai_sends_the_schema_and_reads_the_answer() {
        let (port, seen) = fake(vec![(200, json!({ "choices": [{ "message": { "content": "{\"databases\":[]}" } }] }).to_string())]);
        let h = Hosted { kind: Kind::OpenAi, endpoint: format!("http://127.0.0.1:{port}/v1"), model: "m1".into(), key: "sk-secret".into() };
        assert_eq!(h.ask(&q(), 100).unwrap(), "{\"databases\":[]}");
        let req = seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner)[0].clone();
        assert!(req.contains("POST /v1/chat/completions") && req.contains("json_schema") && req.replace(char::is_whitespace, "").contains("\"model\":\"m1\""), "{req}");
        assert!(req.to_lowercase().contains("authorization: bearer sk-secret"));
    }

    #[test]
    fn hosted_anthropic_answers_in_the_schemas_shape() {
        let (port, seen) = fake(vec![
            (200, json!({ "stop_reason": "end_turn", "content": [{ "type": "thinking", "thinking": "" }, { "type": "text", "text": "{\"period\":null}" }] }).to_string()),
            (200, json!({ "stop_reason": "refusal", "content": [] }).to_string()),
        ]);
        let h = Hosted { kind: Kind::Anthropic, endpoint: format!("http://127.0.0.1:{port}/v1"), model: "claude".into(), key: "k".into() };
        assert_eq!(h.ask(&q(), 100).unwrap(), "{\"period\":null}");
        let req = seen.lock().unwrap_or_else(std::sync::PoisonError::into_inner)[0].replace(char::is_whitespace, "");
        assert!(req.contains("\"output_config\"") && req.contains("\"additionalProperties\":false") && !req.contains("tool_choice") && !req.contains("temperature"), "{req}");
        assert!(h.ask(&q(), 100).unwrap_err().to_string().contains("declined"));
    }

    #[test]
    fn a_schema_is_made_strict_for_structured_output() {
        let s = strict(&json!({ "type": "object", "properties": { "a": { "type": "string", "maxLength": 9 }, "b": { "type": "array", "items": { "type": "object", "properties": { "c": { "type": "integer" } } } } }, "required": ["a"] }));
        assert_eq!(s["required"], json!(["a", "b"]));
        assert_eq!(s["properties"]["b"]["items"]["additionalProperties"], json!(false));
        assert!(s["properties"]["a"].get("maxLength").is_none());
    }

    #[test]
    fn an_answer_cut_short_or_turned_down_is_the_papers_failure_and_a_refused_key_is_not() {
        let (port, _) = fake(vec![
            (200, json!({ "choices": [{ "message": { "content": "{\"tldr\": \"Banks" }, "finish_reason": "length" }] }).to_string()),
            (400, "{\"error\":\"too many tokens\"}".into()),
            (401, "{}".into()),
        ]);
        let h = Hosted { kind: Kind::OpenAi, endpoint: format!("http://127.0.0.1:{port}/v1"), model: "m".into(), key: "k".into() };
        assert!(matches!(h.ask(&q(), 10), Err(Error::Paper(e)) if e.contains("cut short")));
        assert!(matches!(h.ask(&q(), 10), Err(Error::Paper(_))));
        assert!(matches!(h.ask(&q(), 10), Err(Error::Other(_))));
    }

    #[test]
    fn a_refused_key_is_said_once_without_the_key() {
        let (port, _) = fake(vec![(401, "{\"error\":\"invalid api key\"}".into())]);
        let h = Hosted { kind: Kind::OpenAi, endpoint: format!("http://127.0.0.1:{port}/v1"), model: "m".into(), key: "sk-secret".into() };
        let e = h.ask(&q(), 10).unwrap_err().to_string();
        assert!(e.contains("refused the key") && !e.contains("sk-secret"), "{e}");
    }

    #[test]
    fn a_runtime_that_cannot_start_says_so() {
        let dir = std::env::temp_dir().join(format!("frds-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let l = Local::new(&dir.join("no-such-llama-server"), &dir.join("m.gguf"));
        let e = l.ask(&q(), 10).unwrap_err().to_string();
        assert!(e.contains("could not start"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A long-running stand-in for the server.
    fn stand_in() -> Child {
        if cfg!(windows) { Command::new("ping").args(["-n", "60", "127.0.0.1"]).stdout(Stdio::null()).spawn() } else { Command::new("sleep").arg("60").spawn() }.unwrap()
    }

    #[test]
    fn a_server_loading_is_stopped_at_once_and_its_wait_ends() {
        let dir = std::env::temp_dir();
        let l = Arc::new(Local::new(&dir.join("x"), &dir.join("m.gguf")));
        let child = stand_in();
        let pid = child.id();
        // A port nothing answers on: the model never loads.
        let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        *l.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Running { child, port, ready: false });
        let waiting = l.clone();
        let wait = std::thread::spawn(move || {
            let _one = waiting.inner.start.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            waiting.wait_ready(pid, port, Duration::from_secs(120))
        });
        std::thread::sleep(Duration::from_millis(600));
        let t = Instant::now();
        l.inner.stop();
        assert!(t.elapsed() < Duration::from_secs(5), "stopping does not wait for the model to load");
        assert!(l.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_none(), "the loading server is killed");
        let e = wait.join().unwrap().unwrap_err().to_string();
        assert!(e.contains("stopped"), "{e}");
    }

    #[test]
    fn an_idle_server_is_stopped() {
        let dir = std::env::temp_dir();
        let l = Local::new(&dir.join("x"), &dir.join("m.gguf"));
        let child = stand_in();
        *l.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Running { child, port: 1, ready: true });
        assert!(!l.inner.stop_if_idle(Duration::from_secs(3600)));
        assert!(l.inner.stop_if_idle(Duration::ZERO));
        assert!(l.inner.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_none());
    }
}
