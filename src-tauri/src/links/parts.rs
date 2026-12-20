//! Scripts in more than one language, or in a language their name does not tell: a notebook's
//! cells, in its kernel's language or in the one a cell magic such as `%%R` names, and the code
//! chunks of a Quarto or R Markdown document. Each is read once into the text shown for it and,
//! for each language in it, that language's code alone, line for line with the shown text and
//! every other line left empty. Each language's reader then reads its part as it reads a script
//! of its own, and the lines its links name are the shown text's.

use super::{placeholders, Access, FileRef, Language};

/// A file read by the languages its parts are written in.
pub struct Parts {
    /// The text shown for the file, which links' lines point into: a notebook's code cells, a
    /// document as it is.
    pub shown: String,
    /// The language a notebook's kernel runs; None for a document, whose chunks each say theirs.
    pub main: Option<Language>,
    /// Each language's code, its lines at the shown text's lines and other lines empty.
    pub parts: Vec<(Language, String)>,
    /// Files a notebook's magics and shell lines name (`%run x.py`, `%%writefile y.py`,
    /// `!python z.py`), which no language's reader would see.
    pub refs: Vec<FileRef>,
}

/// The parts built line by line: a line is given to at most one language.
struct Builder {
    /// Lines of the shown text so far.
    line: u32,
    /// Each language's code and how many lines it has.
    parts: Vec<(Language, String, u32)>,
    refs: Vec<FileRef>,
    /// Where the Python code of the current cell or chunk has got to, so that a line that goes on
    /// with an open statement is not taken for a magic.
    py: PyScan,
}

/// Enough of Python's reading of its lines to tell whether a statement is still open: inside a
/// bracket, a triple-quoted string or after a line ending in `\`.
#[derive(Default)]
struct PyScan {
    depth: u32,
    triple: Option<u8>,
    backslash: bool,
}

impl PyScan {
    fn open(&self) -> bool {
        self.depth > 0 || self.triple.is_some() || self.backslash
    }

    fn line(&mut self, line: &str) {
        let b = line.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if let Some(q) = self.triple {
                if b[i..].starts_with(&[q, q, q]) {
                    self.triple = None;
                    i += 3;
                } else {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                continue;
            }
            match b[i] {
                b'#' => break,
                q @ (b'"' | b'\'') if b[i..].starts_with(&[q, q, q]) => {
                    self.triple = Some(q);
                    i += 3;
                    continue;
                }
                q @ (b'"' | b'\'') => {
                    // A string on one line: to its closing quote, or the line's end.
                    i += 1;
                    while i < b.len() && b[i] != q {
                        i += if b[i] == b'\\' { 2 } else { 1 };
                    }
                }
                b'(' | b'[' | b'{' => self.depth += 1,
                b')' | b']' | b'}' => self.depth = self.depth.saturating_sub(1),
                _ => {}
            }
            i += 1;
        }
        self.backslash = self.triple.is_none() && line.trim_end().ends_with('\\');
    }
}

impl Builder {
    fn new() -> Builder {
        Builder { line: 0, parts: Vec::new(), refs: Vec::new(), py: PyScan::default() }
    }

    /// A new cell or chunk, which starts a statement of its own.
    fn start(&mut self) {
        self.py = PyScan::default();
    }

    /// The current line, as code of `lang`.
    fn put(&mut self, lang: Language, code: &str) {
        let at = self.line;
        let i = self.parts.iter().position(|p| p.0 == lang).unwrap_or_else(|| {
            self.parts.push((lang, String::new(), 0));
            self.parts.len() - 1
        });
        let p = &mut self.parts[i];
        for _ in p.2..at {
            p.1.push('\n');
        }
        p.1.push_str(code.trim_end_matches(['\n', '\r']));
        p.1.push('\n');
        p.2 = at + 1;
    }

    /// A file the current line names.
    fn named(&mut self, access: Access, target: &str) {
        let target = unquote(target);
        if target.is_empty() {
            return;
        }
        // IPython puts the values of `$name` and `{name}` into a magic's words.
        let partial = !placeholders(target).is_empty();
        self.refs.push(FileRef { access, line: self.line + 1, target: target.to_string(), base: None, partial });
    }

    /// The current line of a cell or chunk in `lang`, passing over what is not that language's
    /// code: IPython's magics and shell lines, stata_kernel's magics, IJulia's shell and package
    /// modes. Of these, running a script and loading one name it. IPython reads `%name` and
    /// `!command` as such only where a statement starts, so a `% 2020` or `!= 0` that goes on with
    /// an open bracket is Python's.
    fn code(&mut self, lang: Language, line: &str) {
        let body = line.trim_end_matches(['\n', '\r']);
        let t = body.trim_start();
        let starts = lang == Language::Python && !self.py.open();
        match lang {
            Language::Python if starts && t.starts_with('!') && !t.starts_with("!=") => {
                if let Some(script) = shell_runs(&t[1..]) {
                    self.named(Access::Read, script);
                }
            }
            Language::Python if starts && t.starts_with('%') && t[1..].starts_with(|c: char| c.is_ascii_alphabetic()) => {
                let (word, rest) = split_word(&t[1..]);
                match word {
                    // Timed code is code: `%time df = pd.read_csv("a.csv")`.
                    "time" | "timeit" | "prun" => {
                        let indent = &body[..body.len() - t.len()];
                        let mut code = rest;
                        while code.starts_with('-') {
                            let (flag, after) = split_word(code);
                            // `-n 10` and `-r 3` are followed by their number.
                            code = if matches!(flag, "-n" | "-r") { split_word(after).1 } else { after };
                        }
                        if !code.is_empty() {
                            self.py.line(code);
                            self.put(lang, &format!("{indent}{code}"));
                        }
                    }
                    // Running another script reads it, as Stata's `do` reads a do-file.
                    "run" if !words(rest).any(|w| w == "-m") => {
                        if let Some(script) = words(rest).find(|w| !w.starts_with('-')) {
                            self.named(Access::Read, script);
                        }
                    }
                    "load" => {
                        if let Some(script) = words(rest).find(|w| !w.starts_with('-')) {
                            self.named(Access::Read, script);
                        }
                    }
                    _ => {}
                }
            }
            Language::Stata if t.starts_with('%') => {}
            // `]add CSV` and `;ls`, not a `]` closing an array.
            Language::Julia if t.starts_with([';', ']']) && t[1..].trim_start().starts_with(|c: char| c.is_ascii_alphabetic()) => {}
            _ => {
                if lang == Language::Python {
                    self.py.line(body);
                }
                self.put(lang, body)
            }
        }
    }

    fn next(&mut self) {
        self.line += 1;
    }

    fn finish(self, shown: String, main: Option<Language>) -> Parts {
        Parts { shown, main, parts: self.parts.into_iter().map(|(l, s, _)| (l, s)).collect(), refs: self.refs }
    }
}

/// The first word of a line and the rest after it.
fn split_word(s: &str) -> (&str, &str) {
    let s = s.trim_start();
    let end = s.find(char::is_whitespace).unwrap_or(s.len());
    (&s[..end], s[end..].trim_start())
}

/// A command's words as a shell splits them: a quoted word is one, its quotes kept.
fn words(s: &str) -> impl Iterator<Item = &str> {
    let mut rest = s;
    std::iter::from_fn(move || {
        rest = rest.trim_start();
        let end = match rest.chars().next()? {
            q @ ('"' | '\'') => rest[1..].find(q).map_or(rest.len(), |i| i + 2),
            _ => rest.find(char::is_whitespace).unwrap_or(rest.len()),
        };
        let (word, after) = rest.split_at(end);
        rest = after;
        Some(word)
    })
}

fn unquote(s: &str) -> &str {
    let s = s.trim();
    for q in ['"', '\''] {
        if let Some(inner) = s.strip_prefix(q).and_then(|r| r.strip_suffix(q)) {
            return inner;
        }
    }
    s
}

/// The script a shell line runs: `python x.py`, `Rscript x.R`, `julia x.jl`, `stata -b do x.do`.
/// None for a module (`python -m`), code given inline (`-c`, `-e`) or any other program.
fn shell_runs(line: &str) -> Option<&str> {
    let mut w = words(line);
    let program = w.next()?;
    let name = program.rsplit(['/', '\\']).next().unwrap_or(program).to_ascii_lowercase();
    let name = name.strip_suffix(".exe").unwrap_or(&name);
    let runner = matches!(name, "python" | "python3" | "py" | "rscript" | "julia") || name.starts_with("stata");
    if !runner {
        return None;
    }
    for word in w {
        if matches!(word, "-m" | "-c" | "-e") {
            return None;
        }
        let bare = unquote(word);
        let ext = bare.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
        if !word.starts_with('-') && matches!(ext.as_str(), "py" | "r" | "jl" | "do") {
            return Some(word);
        }
    }
    None
}

/// The language a notebook's kernel or a cell magic or chunk names, of those frds reads.
fn language_named(name: &str) -> Option<Language> {
    let n = name.trim().to_ascii_lowercase();
    Some(match n.as_str() {
        "r" | "ir" => Language::R,
        "stata" => Language::Stata,
        "sas" => Language::Sas,
        "sql" => Language::Sql,
        _ if n.starts_with("python") || n == "ipython" || n == "py" => Language::Python,
        _ if n.starts_with("julia") => Language::Julia,
        _ => return None,
    })
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum Source {
    One(String),
    Lines(Vec<String>),
}

#[derive(serde::Deserialize)]
struct Cell {
    #[serde(default)]
    cell_type: String,
    source: Option<Source>,
    // nbformat 3 called a code cell's text its input.
    input: Option<Source>,
}

#[derive(serde::Deserialize)]
struct Sheet {
    #[serde(default)]
    cells: Vec<Cell>,
}

// Kept as they are written, so that an odd value in them leaves the notebook readable; they are
// small, and the rest of the metadata (widgets' state, which can be large) is passed over without
// being built. Metadata that is not an object, as an odd tool may write it, is read as none.
#[derive(Default)]
struct Metadata {
    kernelspec: Option<serde_json::Value>,
    language_info: Option<serde_json::Value>,
}

impl<'de> serde::Deserialize<'de> for Metadata {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::{IgnoredAny, MapAccess, SeqAccess, Visitor};
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Metadata;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a notebook's metadata")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Metadata, A::Error> {
                let mut m = Metadata::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "kernelspec" => m.kernelspec = Some(map.next_value()?),
                        "language_info" => m.language_info = Some(map.next_value()?),
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(m)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Metadata, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(Metadata::default())
            }
            fn visit_str<E>(self, _: &str) -> Result<Metadata, E> {
                Ok(Metadata::default())
            }
            fn visit_bool<E>(self, _: bool) -> Result<Metadata, E> {
                Ok(Metadata::default())
            }
            fn visit_i64<E>(self, _: i64) -> Result<Metadata, E> {
                Ok(Metadata::default())
            }
            fn visit_u64<E>(self, _: u64) -> Result<Metadata, E> {
                Ok(Metadata::default())
            }
            fn visit_f64<E>(self, _: f64) -> Result<Metadata, E> {
                Ok(Metadata::default())
            }
            fn visit_unit<E>(self) -> Result<Metadata, E> {
                Ok(Metadata::default())
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(serde::Deserialize)]
struct Notebook {
    #[serde(default)]
    cells: Vec<Cell>,
    // nbformat 3 kept its cells in worksheets.
    #[serde(default)]
    worksheets: Vec<Sheet>,
    #[serde(default)]
    metadata: Option<Metadata>,
}

/// The language a notebook's metadata says its kernel runs: Python where it says none, None for
/// a kernel in a language frds does not read.
fn kernel_language(meta: Option<&Metadata>) -> Option<Language> {
    let Some(m) = meta else { return Some(Language::Python) };
    let field = |v: &Option<serde_json::Value>, key: &str| v.as_ref().and_then(|v| v.get(key)).and_then(|s| s.as_str()).map(str::to_string).filter(|s| !s.trim().is_empty());
    match field(&m.kernelspec, "language").or_else(|| field(&m.language_info, "name")) {
        Some(s) => language_named(&s),
        // A kernel's name says its language only sometimes (`ir`, `julia-1.10`; not `myenv`).
        None => Some(field(&m.kernelspec, "name").and_then(|n| language_named(&n)).unwrap_or(Language::Python)),
    }
}

/// What a cell magic on a cell's first line makes of the cell: the language its code is in, or
/// None to pass the cell over (a shell's or a web page's, text written to a file).
fn cell_language(magic: &str, kernel: Option<Language>) -> Option<Language> {
    let (word, _) = split_word(magic);
    match word.to_ascii_lowercase().as_str() {
        // Timed or captured code is in the kernel's language.
        "time" | "timeit" | "capture" | "prun" | "debug" => kernel,
        w => language_named(w),
    }
}

/// A notebook's code cells as one script, each headed `# In[n]:` as Jupyter exports them, and,
/// with `parts`, each language's code. None when the text is not a notebook's JSON. Outputs,
/// however large, are passed over without being kept.
pub(super) fn notebook(json: &str, parts: bool) -> Option<Parts> {
    let nb: Notebook = serde_json::from_str(json.trim_start_matches('\u{feff}')).ok()?;
    let kernel = kernel_language(nb.metadata.as_ref());
    let mut code = String::new();
    let mut b = Builder::new();
    let cells = nb.cells.iter().chain(nb.worksheets.iter().flat_map(|w| &w.cells)).filter(|c| c.cell_type == "code");
    for (n, cell) in cells.enumerate() {
        code.push_str(&format!("# In[{}]:\n", n + 1));
        b.next();
        let start = code.len();
        match cell.source.as_ref().or(cell.input.as_ref()) {
            Some(Source::One(s)) => code.push_str(s),
            Some(Source::Lines(lines)) => lines.iter().for_each(|l| code.push_str(l)),
            None => {}
        }
        if !code.ends_with('\n') {
            code.push('\n');
        }
        if parts {
            b.start();
            let mut lang = kernel;
            for (i, line) in code[start..].split_inclusive('\n').enumerate() {
                let magic = (i == 0).then(|| line.trim_start().strip_prefix("%%")).flatten();
                if let Some(magic) = magic {
                    lang = cell_language(magic, kernel);
                    let (word, rest) = split_word(magic);
                    if matches!(word, "writefile" | "file") {
                        if let Some(target) = words(rest).find(|w| !w.starts_with('-')) {
                            b.named(Access::Write, target);
                        }
                    }
                } else if let Some(l) = lang {
                    b.code(l, line);
                }
                b.next();
            }
        } else {
            b.line += code[start..].matches('\n').count() as u32;
        }
        code.push('\n');
        b.next();
    }
    Some(b.finish(code, kernel))
}

/// A Quarto or R Markdown document's code chunks (```` ```{r} ````, ```` ```{python} ````,
/// ```` ```{stata, echo=FALSE} ````...), each in its language. Prose, code shown but not run
/// (a fence without braces, or ```` ```{{r}} ````) and chunk options (`#| label: x`) are passed over.
pub(super) fn document(src: &str) -> Parts {
    let mut b = Builder::new();
    // The open fence's length, and the language of its chunk if it is one frds reads.
    let mut fence: Option<(usize, Option<Language>)> = None;
    for line in src.split_inclusive('\n') {
        let t = line.trim_start().trim_end_matches(['\n', '\r']);
        let ticks = t.len() - t.trim_start_matches('`').len();
        match fence {
            Some((n, _)) if ticks >= n && t[ticks..].trim().is_empty() => fence = None,
            Some((_, Some(lang))) if !t.starts_with("#|") => b.code(lang, line),
            Some(_) => {}
            None if ticks >= 3 => {
                let info = t[ticks..].trim_start();
                let lang = info.strip_prefix('{').and_then(|i| {
                    let name: String = i.trim_start().chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                    language_named(&name).filter(|_| !name.is_empty())
                });
                b.start();
                fence = Some((ticks, lang));
            }
            None => {}
        }
        b.next();
    }
    b.finish(src.to_string(), None)
}

/// What a Quarto or R Markdown document renders to: a file of its name in each format its header
/// asks for (`format: pdf`, `output: word_document`, or several under `format:`), HTML where it
/// names none. A format frds does not know makes no link rather than a guessed one. The link is on
/// the line that names the formats.
pub(super) fn rendered(src: &str, stem: &str) -> Vec<FileRef> {
    let mut exts: Vec<&str> = Vec::new();
    let mut named = false;
    let mut at = 1;
    let mut lines = src.trim_start_matches('\u{feff}').lines().enumerate();
    if lines.next().is_some_and(|(_, l)| l.trim_end() == "---") {
        // Inside the key that names the formats: the indent of its first entry, once seen.
        let mut within: Option<Option<usize>> = None;
        for (i, line) in lines {
            let t = line.trim_end();
            if t == "---" || t == "..." {
                break;
            }
            let indent = line.len() - line.trim_start().len();
            if t.trim().is_empty() || t.trim_start().starts_with('#') {
                continue;
            }
            if indent == 0 {
                within = None;
                let Some((key, value)) = t.split_once(':') else { continue };
                if !matches!(key.trim(), "format" | "output") {
                    continue;
                }
                at = i as u32 + 1;
                named = true;
                let value = unquote(value.split(" #").next().unwrap_or(value).trim());
                if value.is_empty() {
                    within = Some(None);
                } else {
                    // `[html, pdf]` and `html` alike.
                    for v in value.trim_matches(['[', ']']).split(',') {
                        exts.extend(format_ext(v));
                    }
                }
            } else if let Some(first) = within.as_mut() {
                let level = *first.get_or_insert(indent);
                if indent == level {
                    let entry = t.trim_start().trim_start_matches("- ");
                    // `pdf: default`, `html:` and `bookdown::pdf_document2:` alike.
                    let name = entry.split_once(": ").map_or(entry, |(k, _)| k).trim_end_matches(':');
                    exts.extend(format_ext(name));
                }
            }
        }
    }
    if !named {
        exts.push("html");
    }
    let mut seen = std::collections::HashSet::new();
    exts.into_iter()
        .filter(|e| seen.insert(*e))
        .map(|e| FileRef { access: Access::Write, line: at, target: format!("{stem}.{e}"), base: None, partial: false })
        .collect()
}

/// The extension of the file a Quarto format or R Markdown output makes: `pdf`, `html`,
/// `bookdown::pdf_document2`, `word_document`, `revealjs`.
fn format_ext(name: &str) -> Option<&'static str> {
    let full = unquote(name.trim()).to_ascii_lowercase();
    let n = full.rsplit("::").next().unwrap_or(&full);
    // rticles' journal templates, and Tufte's handouts and books, are PDFs.
    let pdf = full.starts_with("rticles::") || matches!(n, "tufte_handout" | "tufte_book");
    Some(if pdf || n.contains("pdf") || n.contains("beamer") || n.contains("typst") {
        "pdf"
    } else if n.contains("word") || n.contains("docx") {
        "docx"
    } else if n.contains("powerpoint") || n.contains("pptx") {
        "pptx"
    } else if n.contains("odt") {
        "odt"
    } else if n == "html_notebook" {
        "nb.html"
    } else if ["html", "revealjs", "ioslides", "slidy", "xaringan", "dashboard", "moon_reader"].iter().any(|k| n.contains(k)) {
        "html"
    } else if n.contains("epub") {
        "epub"
    } else if n == "ipynb" {
        "ipynb"
    } else if n.contains("rtf") {
        "rtf"
    } else if n == "latex" {
        "tex"
    } else if ["gfm", "md_document", "github_document", "commonmark", "markdown"].iter().any(|k| n.contains(k)) {
        "md"
    } else {
        return None;
    })
}

#[cfg(test)]
mod tests {
    use super::super::{extract, made_by, notebook_code, Access, FileRef, Language};
    use std::path::Path;

    /// A notebook of the given kernel language (None: no metadata) and cells.
    fn nb(language: Option<&str>, cells: &[&str]) -> String {
        let cells: Vec<serde_json::Value> = cells.iter().map(|c| serde_json::json!({"cell_type": "code", "source": c, "outputs": []})).collect();
        let mut v = serde_json::json!({"cells": cells, "nbformat": 4});
        if let Some(l) = language {
            v["metadata"] = serde_json::json!({"kernelspec": {"name": "k", "language": l}, "widgets": {"state": {"a": [1, 2, 3]}}});
        }
        v.to_string()
    }

    fn targets(refs: &[FileRef]) -> Vec<(&str, Access)> {
        refs.iter().map(|r| (r.target.as_str(), r.access)).collect()
    }

    /// Each link's line, in the text shown for the file, holds its target's name.
    fn lines_agree(shown: &str, refs: &[FileRef]) {
        for r in refs {
            let line = shown.lines().nth(r.line as usize - 1).unwrap_or_default();
            let name = r.target.rsplit('/').next().unwrap();
            let stem = name.split('.').next().unwrap();
            assert!(line.contains(stem), "line {} is {line:?}, not of {}", r.line, r.target);
        }
    }

    #[test]
    fn an_r_notebook_is_read_as_r() {
        let src = nb(Some("R"), &["library(haven)\nd <- read_dta(\"firms.dta\")\n", "write.csv(d, \"out/firms.csv\")"]);
        let refs = extract(Language::Notebook, &src);
        assert_eq!(targets(&refs), [("firms.dta", Access::Read), ("out/firms.csv", Access::Write)]);
        lines_agree(&notebook_code(&src), &refs);
    }

    #[test]
    fn a_stata_notebook_is_read_as_stata() {
        // language_info, as stata_kernel writes it; its `%` magics are not Stata.
        let src = serde_json::json!({
            "metadata": {"kernelspec": {"name": "stata"}, "language_info": {"name": "stata"}},
            "cells": [{"cell_type": "code", "source": "%set graph_format svg\nglobal root \"C:/proj\"\nuse \"$root/raw/crsp.dta\", clear"},
                      {"cell_type": "code", "source": ["save \"$root/clean/crsp\", replace\n"]}]
        })
        .to_string();
        let refs = extract(Language::Notebook, &src);
        assert_eq!(targets(&refs), [("C:/proj/raw/crsp.dta", Access::Read), ("C:/proj/clean/crsp.dta", Access::Write)]);
        lines_agree(&notebook_code(&src), &refs);
        assert!(refs.iter().all(|r| !r.target.contains("svg")));
    }

    #[test]
    fn cell_magics_switch_the_language_and_line_magics_make_no_links() {
        let src = nb(
            Some("python"),
            &[
                "%matplotlib inline\n%load_ext rpy2.ipython\n!pip install pandas==2.1\n!python -c \"import pandas as pd; pd.read_csv('junk.csv')\"\nimport pandas as pd",
                "%%stata\nuse \"panel.dta\", clear\nsave \"panel_clean.dta\", replace",
                "%%R -i df -o out\nout <- read.csv(\"r_in.csv\")\nsaveRDS(out, \"r_out.rds\")",
                "%run prepare.py\n%run -i 'steps/second step.py' --year 2020\n!python3 build.py --fast\n%time df = pd.read_csv(\"timed.csv\")",
                "%%time\ndf.to_parquet(\"timed.parquet\")",
                "%%bash\ncat > never.csv\n",
                "%%writefile helper.py\nimport pandas as pd\npd.read_csv('inside_written.csv')",
                "%%capture\ndf.to_csv('captured.csv')",
            ],
        );
        let refs = extract(Language::Notebook, &src);
        let got = targets(&refs);
        for want in [
            ("panel.dta", Access::Read),
            ("panel_clean.dta", Access::Write),
            ("r_in.csv", Access::Read),
            ("r_out.rds", Access::Write),
            ("prepare.py", Access::Read),
            ("steps/second step.py", Access::Read),
            ("build.py", Access::Read),
            ("timed.csv", Access::Read),
            ("timed.parquet", Access::Write),
            ("helper.py", Access::Write),
            ("captured.csv", Access::Write),
        ] {
            assert!(got.contains(&want), "{want:?} not in {got:?}");
        }
        for junk in ["junk.csv", "never.csv", "inside_written.csv", "inline", "pandas==2.1", "rpy2.ipython"] {
            assert!(got.iter().all(|(t, _)| !t.contains(junk)), "{junk} in {got:?}");
        }
        lines_agree(&notebook_code(&src), &refs);
    }

    #[test]
    fn the_shown_text_is_the_cells_as_they_are() {
        let src = nb(Some("python"), &["%%stata\nuse a", "x = 1"]);
        assert_eq!(notebook_code(&src), "# In[1]:\n%%stata\nuse a\n\n# In[2]:\nx = 1\n\n");
        // A kernel in a language frds does not read: its cells name nothing.
        let js = nb(Some("javascript"), &["fs.readFileSync('a.csv')"]);
        assert!(extract(Language::Notebook, &js).is_empty());
        // A kernel named only, for its environment: Python, as Jupyter's default is; named for its language, that.
        let env = r#"{"metadata":{"kernelspec":{"name":"myenv"}},"cells":[{"cell_type":"code","source":"pd.read_csv('c.csv')"}]}"#;
        assert_eq!(extract(Language::Notebook, env)[0].target, "c.csv");
        let ir = r#"{"metadata":{"kernelspec":{"name":"ir"}},"cells":[{"cell_type":"code","source":"d <- readRDS('d.rds')"}]}"#;
        assert_eq!(extract(Language::Notebook, ir)[0].target, "d.rds");
        // An odd kernelspec leaves the notebook readable.
        let odd = r#"{"metadata":{"kernelspec":{"language":5}},"cells":[{"cell_type":"code","source":"pd.read_csv('b.csv')"}]}"#;
        assert_eq!(extract(Language::Notebook, odd)[0].target, "b.csv");
    }

    #[test]
    fn a_wrapped_python_line_that_starts_with_percent_or_bang_is_code() {
        // `%` formatting and `!=` on a line that continues an open bracket are Python, not
        // IPython's magics, which start a statement only.
        let src = nb(
            Some("python"),
            &[
                "df = pd.read_csv(\n    \"data_%d.csv\"\n    % 2020)\nout = pd.read_parquet(\"after.parquet\")\nkeep = (df.a\n  !=0)\ndf.to_csv(\"after2.csv\")",
                "x = 1 + \\\n%matplotlib inline\n",
                "%matplotlib inline\n!pip install x\n%run next.py\npd.read_csv(\"last.csv\")",
            ],
        );
        let refs = extract(Language::Notebook, &src);
        let got = targets(&refs);
        for want in ["data_2020.csv", "after.parquet", "after2.csv", "next.py", "last.csv"] {
            assert!(got.iter().any(|(t, _)| *t == want), "{want} not in {got:?}");
        }
        assert!(got.iter().all(|(t, _)| !t.contains("pip") && !t.contains("inline")), "{got:?}");
        // A call over several lines is linked on its first, as in a script.
        let shown = notebook_code(&src);
        let wrapped = refs.iter().find(|r| r.target == "data_2020.csv").unwrap();
        assert_eq!(shown.lines().nth(wrapped.line as usize - 1), Some("df = pd.read_csv("));
        lines_agree(&shown, &refs.iter().filter(|r| r.target != "data_2020.csv").cloned().collect::<Vec<_>>());
        let parts = super::notebook(&src, true).unwrap();
        let py = &parts.parts.iter().find(|p| p.0 == Language::Python).unwrap().1;
        assert!(py.contains("  !=0)") && py.contains("    % 2020)"), "{py}");
        // A bracket in a string or a comment leaves no statement open; one in a triple-quoted string neither.
        let quoted = nb(Some("python"), &["s = \"(\"  # (\nq = '''\n(\n'''\n%matplotlib inline\npd.read_csv(\"q.csv\")"]);
        assert_eq!(targets(&extract(Language::Notebook, &quoted)), [("q.csv", Access::Read)]);
        let qpy = super::notebook(&quoted, true).unwrap().parts.remove(0).1;
        assert!(!qpy.contains("matplotlib"), "{qpy}");
    }

    #[test]
    fn a_notebook_whose_metadata_is_not_an_object_is_read() {
        for meta in ["[]", "\"x\"", "null", "3", "{\"widgets\":{\"state\":[1,{\"a\":2}]},\"kernelspec\":\"odd\"}"] {
            let src = format!(r#"{{"metadata":{meta},"cells":[{{"cell_type":"code","source":"pd.read_csv('m.csv')"}}]}}"#);
            assert!(super::super::notebook_cells(&src).is_some(), "{meta}");
            assert_eq!(targets(&extract(Language::Notebook, &src)), [("m.csv", Access::Read)], "{meta}");
        }
    }

    #[test]
    fn a_document_renders_only_to_the_formats_it_names() {
        let made = |src: &str| targets(&made_by(Language::Quarto, Path::new("x.qmd"), src)).into_iter().map(|(t, _)| t.to_string()).collect::<Vec<_>>();
        assert_eq!(made("---\noutput: rticles::elsevier_article\n---\n"), ["x.pdf"]);
        assert_eq!(made("---\noutput:\n  tufte::tufte_handout: default\n---\n"), ["x.pdf"]);
        assert_eq!(made("---\noutput:\n  tufte::tufte_book: default\n---\n"), ["x.pdf"]);
        assert_eq!(made("---\noutput: tufte::tufte_html\n---\n"), ["x.html"]);
        assert_eq!(made("---\nformat: epub\n---\n"), ["x.epub"]);
        assert_eq!(made("---\nformat: ipynb\n---\n"), ["x.ipynb"]);
        assert_eq!(made("---\noutput: rtf_document\n---\n"), ["x.rtf"]);
        // A format frds does not know is not guessed at.
        assert!(made("---\nformat: jats\n---\n").is_empty());
        assert!(made("---\noutput: mypkg::my_format\n---\n").is_empty());
        // With no format or output named, HTML.
        assert_eq!(made("---\ntitle: t\n---\n"), ["x.html"]);
    }

    #[test]
    fn a_julia_notebook_with_an_sql_cell() {
        let src = nb(Some("julia"), &["]add CSV\n;ls data\nusing CSV, DataFrames\nx = [1,\n  2\n]\ndf = CSV.read(\"j.csv\", DataFrame)", "%%sql\nCREATE TABLE t AS SELECT * FROM read_csv('s.csv')"]);
        let refs = extract(Language::Notebook, &src);
        assert_eq!(targets(&refs), [("j.csv", Access::Read), ("s.csv", Access::Read)]);
        lines_agree(&notebook_code(&src), &refs);
        // The `]` closing the array is Julia's code, kept in its part.
        let parts = super::notebook(&src, true).unwrap();
        let julia = &parts.parts.iter().find(|p| p.0 == Language::Julia).unwrap().1;
        assert_eq!(julia.lines().nth(6), Some("]"));
        assert!(!julia.contains("add CSV") && !julia.contains("ls data"));
    }

    const QMD: &str = "---\ntitle: \"Returns\"\nformat:\n  html:\n    toc: true\n  pdf: default\n---\n\n\
        We read the data with `read_csv(\"no.csv\")`, as below; read_csv(\"no.csv\") in prose is not code.\n\n\
        ```{r}\n#| label: load\nd <- read.csv(\"raw/returns.csv\")\n```\n\n\
        ```python\npd.read_csv(\"shown_only.csv\")\n```\n\n\
        ```{python}\n#| echo: false\nimport pandas as pd\nm = pd.read_parquet(\"raw/market.parquet\")\nm.to_csv(\"out/market.csv\")\n```\n\n\
        ````markdown\n```{r}\nread.csv(\"example.csv\")\n```\n````\n\n\
        ```{stata}\nuse \"raw/panel.dta\", clear\n```\n";

    #[test]
    fn a_quarto_document_reads_each_chunk_in_its_language() {
        let refs = extract(Language::Quarto, QMD);
        assert_eq!(
            targets(&refs),
            [("raw/returns.csv", Access::Read), ("raw/market.parquet", Access::Read), ("out/market.csv", Access::Write), ("raw/panel.dta", Access::Read)]
        );
        lines_agree(QMD, &refs);
        // It renders to the formats its header names, on the line that names them.
        let made = made_by(Language::Quarto, Path::new("C:/p/paper.qmd"), QMD);
        assert_eq!(targets(&made), [("paper.html", Access::Write), ("paper.pdf", Access::Write)]);
        assert_eq!(made[0].line, 3);
    }

    #[test]
    fn an_r_markdown_document_with_chunk_labels() {
        let rmd = "---\ntitle: x\noutput:\n  bookdown::pdf_document2:\n    toc: true\n---\n\
            ```{r setup, include=FALSE}\nknitr::opts_chunk$set(echo = TRUE)\n```\n\
            ```{r load-data, echo=FALSE}\nd <- readRDS(\"data/d.rds\")\n```\n\
            ``` {r, fig.width=7}\nggsave(\"figs/f1.png\")\n```\n\
            Inline `r nrow(read.csv(\"inline.csv\"))` rows.\r\n\
            ```{sql, connection=con}\nSELECT * FROM read_parquet('data/x.parquet')\n```\n";
        let refs = extract(Language::Quarto, rmd);
        assert_eq!(targets(&refs), [("data/d.rds", Access::Read), ("figs/f1.png", Access::Write), ("data/x.parquet", Access::Read)]);
        lines_agree(rmd, &refs);
        assert_eq!(targets(&made_by(Language::Quarto, Path::new("a.Rmd"), rmd)), [("a.pdf", Access::Write)]);
        // With no format named, HTML; Word and inline formats as their files.
        assert_eq!(targets(&made_by(Language::Quarto, Path::new("b.Rmd"), "# x\n")), [("b.html", Access::Write)]);
        assert_eq!(targets(&made_by(Language::Quarto, Path::new("c.Rmd"), "---\noutput: word_document\n---\n")), [("c.docx", Access::Write)]);
        assert_eq!(targets(&made_by(Language::Quarto, Path::new("d.qmd"), "---\nformat: [revealjs, pptx]\n---\n")), [("d.html", Access::Write), ("d.pptx", Access::Write)]);
        assert_eq!(targets(&made_by(Language::Quarto, Path::new("e.qmd"), "---\nformat:\n  - pdf\n  - docx\n---\n")), [("e.pdf", Access::Write), ("e.docx", Access::Write)]);
    }

    /// Across a project: a notebook's Stata cell gets the globals a config do-file sets, and its
    /// Python cells the names a module of the project gives.
    #[test]
    fn a_project_reads_notebooks_and_documents_with_its_scripts() {
        use super::super::project::{resolve, Project};
        use std::path::PathBuf;
        let root = Path::new("C:/p");
        let files: Vec<PathBuf> = ["C:/p/config.do", "C:/p/paths.py", "C:/p/analysis.ipynb", "C:/p/report.qmd"].iter().map(PathBuf::from).collect();
        let notebook = nb(Some("python"), &["from paths import RAW\nimport pandas as pd\ndf = pd.read_csv(RAW + \"/a.csv\")", "%%stata\ndo config.do\nuse \"$data/b.dta\""]);
        let read = move |p: &Path| -> Option<String> {
            Some(match p.file_name()?.to_str()? {
                "config.do" => "global data \"C:/p/data\"\n".into(),
                "paths.py" => "RAW = \"C:/p/raw\"\n".into(),
                "analysis.ipynb" => notebook.clone(),
                "report.qmd" => "---\nformat: docx\n---\n```{r}\nx <- read.csv(\"out/t.csv\")\n```\n".into(),
                _ => return None,
            })
        };
        let p = Project::new(root, &files, &read);
        let out = resolve(&p, None);
        let of = |name: &str| out.iter().find(|(f, _)| f.ends_with(name)).map(|(_, r)| r.iter().map(|r| r.target.clone()).collect::<Vec<_>>()).unwrap_or_default();
        let nb_refs = of("analysis.ipynb");
        assert!(nb_refs.contains(&"C:/p/raw/a.csv".to_string()), "{nb_refs:?}");
        assert!(nb_refs.contains(&"C:/p/data/b.dta".to_string()), "{nb_refs:?}");
        let qmd = of("report.qmd");
        assert!(qmd.contains(&"out/t.csv".to_string()) && qmd.contains(&"report.docx".to_string()), "{qmd:?}");
    }
}
