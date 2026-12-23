//! Each file read into blocks: lines of code, paragraphs of prose, and the
//! parts of a Word document (headings, list items, table cells, footnotes).
//! What is compared is what a reader sees, so markup that does not show
//! (Word's runs, revision ids, a rewrapped LaTeX paragraph) is not in it.

use std::collections::HashMap;
use std::io::Read;

use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;
use serde::Serialize;

/// Files that can be compared with one another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Family {
    /// Scripts and other text, compared by line.
    Code,
    /// LaTeX sources, compared by paragraph.
    Tex,
    /// Word documents.
    Docx,
    /// Datasets, compared by their columns and rows (`data`).
    Data,
}

const CODE: &[&str] = &[
    "do", "ado", "py", "r", "sql", "ipynb", "jl", "sas", "m", "sh", "ps1", "md", "txt", "bib", "json", "yaml", "yml", "toml", "log", "rmd", "qmd",
    "js", "ts", "c", "cpp", "h", "java", "go", "rs", "bat", "cfg", "ini", "xml", "html", "css",
];

/// Datasets: what frds opens as data. CSV and TSV are data, and can be compared as text too.
pub const DATA: &[&str] = &[
    "csv", "tsv", "tab", "parquet", "pq", "jsonl", "ndjson", "dta", "sav", "zsav", "xlsx", "xlsm", "xls", "xlsb", "ods", "feather", "arrow", "ipc", "sas7bdat", "xpt", "xport", "rds", "rdata", "rda",
];

/// The family of a file by its extension, if it is one that can be compared.
pub fn family(ext: &str) -> Option<Family> {
    let e = ext.to_ascii_lowercase();
    match e.as_str() {
        "tex" | "sty" | "cls" => Some(Family::Tex),
        "docx" | "docm" => Some(Family::Docx),
        _ if CODE.contains(&e.as_str()) => Some(Family::Code),
        _ if DATA.contains(&e.as_str()) => Some(Family::Data),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Kind {
    Line,
    Paragraph,
    Heading { level: u8 },
    Item,
    Cell { table: u32, row: u32, col: u32 },
    Footnote { n: u32 },
    Endnote { n: u32 },
    /// A LaTeX comment line, which can be hidden.
    Comment,
    /// A comment on a Word document (Review ▸ New Comment), which can be hidden.
    Remark { n: u32 },
}

/// Bold or italic over part of a block's text (byte offsets).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Mark {
    pub start: usize,
    pub end: usize,
    pub bold: bool,
    pub italic: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Block {
    #[serde(flatten)]
    pub kind: Kind,
    pub text: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub marks: Vec<Mark>,
}

impl Block {
    fn new(kind: Kind, text: String) -> Block {
        Block { kind, text, marks: Vec::new() }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Doc {
    pub blocks: Vec<Block>,
    /// A Word document with tracked changes, read as it now reads.
    pub tracked: bool,
}

/// A script or text file: its lines, whatever their endings.
pub fn read_code(text: &str) -> Doc {
    let mut blocks: Vec<Block> = text.split('\n').map(|l| Block::new(Kind::Line, l.strip_suffix('\r').unwrap_or(l).to_string())).collect();
    if text.ends_with('\n') || text.is_empty() {
        blocks.pop();
    }
    Doc { blocks, tracked: false }
}

/// Environments whose lines are compared one by one, as code is.
const LINE_ENVS: &[&str] = &[
    "tabular", "tabular*", "tabularx", "longtable", "array", "align", "align*", "equation", "equation*", "eqnarray", "eqnarray*", "gather", "gather*", "multline",
    "multline*", "verbatim", "lstlisting", "minted", "figure", "figure*", "table", "table*", "tikzpicture", "algorithmic", "algorithm", "split", "cases",
];

fn heading_level(cmd: &str) -> Option<u8> {
    Some(match cmd {
        "part" | "chapter" | "section" | "title" => 1,
        "subsection" => 2,
        "subsubsection" => 3,
        "paragraph" | "subparagraph" => 4,
        _ => return None,
    })
}

/// The command a line starts with, without its star: `\section*{..}` is `section`.
fn leading_command(line: &str) -> Option<&str> {
    let rest = line.strip_prefix('\\')?;
    let end = rest.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(rest.len());
    (end > 0).then(|| &rest[..end])
}

/// The environment `\begin{x}` or `\end{x}` names.
fn environment(line: &str, which: &str) -> Option<String> {
    let rest = line.strip_prefix(which)?.trim_start().strip_prefix('{')?;
    Some(rest[..rest.find('}')?].to_string())
}

/// Commands that define others: a `\begin` in what they define opens nothing here.
const DEFINING: &[&str] = &["newcommand", "renewcommand", "providecommand", "DeclareRobustCommand", "newenvironment", "renewenvironment", "def"];

/// The environments open after `line`, which may open and close several.
fn track(envs: &mut Vec<String>, line: &str) {
    let mut rest = line;
    while let Some(at) = rest.find('\\') {
        rest = &rest[at..];
        let verbatim = envs.last().is_some_and(|e| VERBATIM.contains(&e.as_str()));
        if let Some(e) = environment(rest, "\\end") {
            // One left open inside it is closed too; in verbatim text only its own end counts.
            if let Some(k) = envs.iter().rposition(|x| *x == e).filter(|&k| !verbatim || k + 1 == envs.len()) {
                envs.truncate(k);
            }
        } else if let Some(e) = environment(rest, "\\begin").filter(|_| !verbatim) {
            envs.push(e);
        }
        // Past the backslash and what it escapes: after a line break (two backslashes) comes text.
        rest = &rest[1..];
        rest = &rest[rest.chars().next().map_or(0, char::len_utf8)..];
    }
}

/// A line without its comment: from the first `%` not escaped as `\%`.
fn strip_comment(line: &str) -> &str {
    let b = line.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        if c == b'%' && b[..i].iter().rev().take_while(|&&x| x == b'\\').count() % 2 == 0 {
            return line[..i].trim_end();
        }
    }
    line
}

/// Environments whose `%` is text, not a comment.
const VERBATIM: &[&str] = &["verbatim", "verbatim*", "lstlisting", "minted", "Verbatim"];

/// A LaTeX source: paragraphs joined so rewrapping is not a change, each
/// heading and list item a block of its own, and the lines of tables, maths
/// and figures one by one.
pub fn read_tex(text: &str) -> Doc {
    read_tex_as(text, false)
}

/// A LaTeX source with its comments left out, whole lines and the ends of lines.
pub fn read_tex_without_comments(text: &str) -> Doc {
    read_tex_as(text, true)
}

fn read_tex_as(text: &str, hide: bool) -> Doc {
    let mut blocks = Vec::new();
    let mut open: Option<Block> = None;
    let mut envs: Vec<String> = Vec::new();
    let flush = |open: &mut Option<Block>, blocks: &mut Vec<Block>| {
        if let Some(b) = open.take() {
            if !b.text.is_empty() {
                blocks.push(b);
            }
        }
    };
    for raw in text.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw).trim();
        let verbatim = envs.last().is_some_and(|e| VERBATIM.contains(&e.as_str()));
        let line = if hide && !verbatim {
            // A comment line does not end a paragraph in LaTeX, so it goes without a trace.
            if line.starts_with('%') {
                continue;
            }
            strip_comment(line)
        } else {
            line
        };
        let by_line = envs.iter().any(|e| LINE_ENVS.contains(&e.as_str()));
        if !leading_command(line).is_some_and(|c| DEFINING.contains(&c)) {
            track(&mut envs, if verbatim { line } else { strip_comment(line) });
        }
        if by_line {
            flush(&mut open, &mut blocks);
            if !line.is_empty() {
                blocks.push(Block::new(Kind::Line, line.to_string()));
            }
            continue;
        }
        if line.is_empty() {
            flush(&mut open, &mut blocks);
            continue;
        }
        if line.starts_with('%') {
            flush(&mut open, &mut blocks);
            blocks.push(Block::new(Kind::Comment, line.to_string()));
            continue;
        }
        let cmd = leading_command(line);
        if let Some(level) = cmd.and_then(heading_level) {
            flush(&mut open, &mut blocks);
            blocks.push(Block::new(Kind::Heading { level }, line.to_string()));
            continue;
        }
        if cmd == Some("begin") || cmd == Some("end") {
            flush(&mut open, &mut blocks);
            blocks.push(Block::new(Kind::Line, line.to_string()));
            continue;
        }
        if cmd == Some("item") {
            flush(&mut open, &mut blocks);
            open = Some(Block::new(Kind::Item, line.to_string()));
            continue;
        }
        match &mut open {
            Some(b) => {
                b.text.push(' ');
                b.text.push_str(line);
            }
            None => open = Some(Block::new(Kind::Paragraph, line.to_string())),
        }
    }
    flush(&mut open, &mut blocks);
    Doc { blocks, tracked: false }
}

fn attr(e: &BytesStart, name: &[u8]) -> Option<String> {
    e.attributes().flatten().find(|a| a.key.as_ref() == name).map(|a| String::from_utf8_lossy(&a.value).into_owned())
}

/// A toggle such as `<w:b/>` is on unless its value says off.
fn on(e: &BytesStart) -> bool {
    !matches!(attr(e, b"w:val").as_deref(), Some("0" | "false" | "off" | "none"))
}

/// Paragraph styles that are headings, by id, with their level.
fn heading_styles(xml: &str) -> HashMap<String, u8> {
    let mut out = HashMap::new();
    let mut r = Reader::from_str(xml);
    let mut id: Option<String> = None;
    let mut level: Option<u8> = None;
    loop {
        match r.read_event() {
            Ok(Event::Start(e)) | Ok(Event::Empty(e)) => match e.name().as_ref() {
                b"w:style" => {
                    id = (attr(&e, b"w:type").as_deref() == Some("paragraph")).then(|| attr(&e, b"w:styleId")).flatten();
                    level = None;
                }
                b"w:name" if id.is_some() => {
                    let name = attr(&e, b"w:val").unwrap_or_default().to_ascii_lowercase();
                    if name == "title" {
                        level = Some(1);
                    } else if let Some(n) = name.strip_prefix("heading ").and_then(|n| n.trim().parse::<u8>().ok()) {
                        level = Some(n);
                    }
                }
                b"w:outlineLvl" if id.is_some() && level.is_none() => {
                    level = attr(&e, b"w:val").and_then(|v| v.parse::<u8>().ok()).filter(|v| *v < 9).map(|v| v + 1);
                }
                _ => {}
            },
            Ok(Event::End(e)) if e.name().as_ref() == b"w:style" => {
                if let (Some(i), Some(l)) = (id.take(), level.take()) {
                    out.insert(i, l);
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    out
}

/// A paragraph being read.
#[derive(Default)]
struct Para {
    text: String,
    marks: Vec<Mark>,
    style: Option<String>,
    outline: Option<u8>,
    list: bool,
    /// A drop cap: the first letter of the next paragraph, in a frame of its own.
    drop_cap: bool,
}

impl Para {
    fn push(&mut self, s: &str, bold: bool, italic: bool) {
        let start = self.text.len();
        self.text.push_str(s);
        if !(bold || italic) {
            return;
        }
        if let Some(m) = self.marks.last_mut().filter(|m| m.end == start && m.bold == bold && m.italic == italic) {
            m.end = self.text.len();
        } else {
            self.marks.push(Mark { start, end: self.text.len(), bold, italic });
        }
    }
}

/// Where a part's paragraphs go.
#[derive(Clone, Copy)]
enum Part {
    Body,
    Footnote(u32),
    Endnote(u32),
    Remark(u32),
}

/// One part of a Word document (the body, the footnotes, the endnotes or the comments) read into blocks.
fn read_part(xml: &str, part: Part, headings: &HashMap<String, u8>, doc: &mut Doc) {
    let mut r = Reader::from_str(xml);
    let mut paras: Vec<Para> = Vec::new();
    let (mut bold, mut italic, mut in_rpr, mut vanish) = (false, false, false, false);
    let mut deleted = 0usize;
    let mut text_open = false;
    // Tables: (table number, row, column), and the cell's paragraphs so far.
    let mut tables: Vec<(u32, u32, u32)> = Vec::new();
    let mut table_count = 0u32;
    let mut cell: Option<Block> = None;
    // Footnotes and endnotes: the one being read, and whether it is a separator.
    let mut note: Option<Part> = None;
    let mut skip_note = false;
    // A drop cap's letter, held for the paragraph it begins.
    let mut held: Option<Para> = None;

    fn finish(p: Para, part: Part, headings: &HashMap<String, u8>, cell: &mut Option<Block>, blocks: &mut Vec<Block>) {
        let trimmed = p.text.trim_end();
        if trimmed.trim_start().is_empty() {
            return;
        }
        let mut marks = p.marks;
        for m in &mut marks {
            m.end = m.end.min(trimmed.len());
        }
        marks.retain(|m| m.start < m.end);
        if let Some(c) = cell {
            // A cell's paragraphs are one block.
            let shift = if c.text.is_empty() { 0 } else { c.text.len() + 1 };
            if shift > 0 {
                c.text.push('\n');
            }
            c.text.push_str(trimmed);
            c.marks.extend(marks.into_iter().map(|m| Mark { start: m.start + shift, end: m.end + shift, ..m }));
            return;
        }
        let kind = match part {
            Part::Footnote(n) => Kind::Footnote { n },
            Part::Endnote(n) => Kind::Endnote { n },
            Part::Remark(n) => Kind::Remark { n },
            Part::Body => {
                let level = p.style.as_ref().and_then(|s| headings.get(s).copied()).or(p.outline);
                match level {
                    Some(level) => Kind::Heading { level },
                    None if p.list => Kind::Item,
                    None => Kind::Paragraph,
                }
            }
        };
        blocks.push(Block { kind, text: trimmed.to_string(), marks });
    }

    // Elements nested this deep, and the depth of one whose content is skipped:
    // a text box's fallback copy (`mc:Fallback`, the same text again) and
    // formatting as it was before a tracked change (`w:pPrChange`, `w:rPrChange`).
    let mut depth = 0usize;
    let mut skip_at: Option<usize> = None;
    let mut in_run = 0usize;
    while let Ok(ev) = r.read_event() {
        if let Some(at) = skip_at {
            match &ev {
                Event::Start(_) => depth += 1,
                Event::End(_) => {
                    depth -= 1;
                    if depth < at {
                        skip_at = None;
                    }
                }
                Event::Eof => break,
                _ => {}
            }
            continue;
        }
        match ev {
            Event::Start(ref e) | Event::Empty(ref e) => {
                let empty = matches!(ev, Event::Empty(_));
                if !empty {
                    depth += 1;
                }
                match e.name().as_ref() {
                    b"mc:Fallback" | b"w:pPrChange" | b"w:rPrChange" if !empty => {
                        doc.tracked |= e.name().as_ref() != b"mc:Fallback";
                        skip_at = Some(depth);
                    }
                    b"w:comment" if !empty => {
                        let n = attr(e, b"w:id").and_then(|v| v.parse::<i64>().ok()).unwrap_or(0).max(0) as u32;
                        skip_note = false;
                        note = Some(Part::Remark(n));
                    }
                    b"w:framePr" => {
                        if let Some(p) = paras.last_mut() {
                            p.drop_cap = matches!(attr(e, b"w:dropCap").as_deref(), Some("drop" | "margin"));
                        }
                    }
                    // A hyphen that does not break a line reads as a hyphen; a soft hyphen does not show.
                    b"w:noBreakHyphen" if in_run > 0 && deleted == 0 => {
                        if let Some(p) = paras.last_mut() {
                            p.push("-", bold, italic);
                        }
                    }
                    b"w:footnote" | b"w:endnote" if !empty => {
                        let n = attr(e, b"w:id").and_then(|v| v.parse::<i64>().ok()).unwrap_or(0).max(0) as u32;
                        skip_note = attr(e, b"w:type").is_some_and(|t| t != "normal");
                        note = Some(if e.name().as_ref() == b"w:footnote" { Part::Footnote(n) } else { Part::Endnote(n) });
                    }
                    b"w:p" if !empty => paras.push(Para::default()),
                    b"w:pStyle" => {
                        if let Some(p) = paras.last_mut() {
                            p.style = attr(e, b"w:val");
                        }
                    }
                    b"w:outlineLvl" => {
                        if let Some(p) = paras.last_mut() {
                            p.outline = attr(e, b"w:val").and_then(|v| v.parse::<u8>().ok()).filter(|v| *v < 9).map(|v| v + 1);
                        }
                    }
                    b"w:numPr" => {
                        if let Some(p) = paras.last_mut() {
                            p.list = true;
                        }
                    }
                    b"w:r" | b"m:r" if !empty => {
                        in_run += 1;
                        (bold, italic, vanish) = (false, false, false);
                    }
                    b"w:rPr" if !empty => in_rpr = true,
                    b"w:b" if in_rpr => bold = on(e),
                    b"w:i" if in_rpr => italic = on(e),
                    b"w:vanish" if in_rpr => vanish = on(e),
                    b"w:ins" | b"w:moveTo" => doc.tracked = true,
                    b"w:del" | b"w:moveFrom" if !empty => {
                        doc.tracked = true;
                        deleted += 1;
                    }
                    // Text, and an equation's text.
                    b"w:t" | b"m:t" if !empty => text_open = true,
                    // A tab or a break in the text, not a tab stop of the paragraph's.
                    b"w:tab" if in_run > 0 && !in_rpr && deleted == 0 => {
                        if let Some(p) = paras.last_mut() {
                            p.push("\t", false, false);
                        }
                    }
                    b"w:br" | b"w:cr" if in_run > 0 && deleted == 0 => {
                        if let Some(p) = paras.last_mut() {
                            p.push(" ", false, false);
                        }
                    }
                    b"w:footnoteReference" | b"w:endnoteReference" if deleted == 0 => {
                        let n = attr(e, b"w:id").unwrap_or_default();
                        let mark = if e.name().as_ref() == b"w:footnoteReference" { format!("[^{n}]") } else { format!("[^e{n}]") };
                        if let Some(p) = paras.last_mut() {
                            p.push(&mark, false, false);
                        }
                    }
                    b"w:tbl" if !empty => {
                        table_count += 1;
                        tables.push((table_count, 0, 0));
                    }
                    b"w:tr" if !empty => {
                        if let Some(t) = tables.last_mut() {
                            t.1 += 1;
                            t.2 = 0;
                        }
                    }
                    b"w:tc" if !empty => {
                        let top = tables.len() == 1;
                        if let Some(t) = tables.last_mut() {
                            t.2 += 1;
                            if top {
                                cell = Some(Block::new(Kind::Cell { table: t.0, row: t.1, col: t.2 }, String::new()));
                            }
                        }
                    }
                    _ => {}
                }
            }
            Event::Text(t) if text_open && deleted == 0 && !vanish => {
                let s = t.decode().map(|c| c.into_owned()).unwrap_or_default();
                if let Some(p) = paras.last_mut() {
                    p.push(&s, bold, italic);
                }
            }
            Event::GeneralRef(g) if text_open && deleted == 0 && !vanish => {
                let name = String::from_utf8_lossy(&g).into_owned();
                let s = match name.as_str() {
                    "amp" => "&".to_string(),
                    "lt" => "<".to_string(),
                    "gt" => ">".to_string(),
                    "quot" => "\"".to_string(),
                    "apos" => "'".to_string(),
                    _ => g.resolve_char_ref().ok().flatten().map(String::from).unwrap_or_default(),
                };
                if let Some(p) = paras.last_mut() {
                    p.push(&s, bold, italic);
                }
            }
            Event::End(e) => {
                depth = depth.saturating_sub(1);
                match e.name().as_ref() {
                b"w:t" | b"m:t" => text_open = false,
                b"w:r" | b"m:r" => in_run = in_run.saturating_sub(1),
                b"w:rPr" => in_rpr = false,
                b"w:del" | b"w:moveFrom" => deleted = deleted.saturating_sub(1),
                b"w:p" => {
                    if let Some(mut p) = paras.pop() {
                        if p.drop_cap {
                            held = Some(p);
                        } else {
                            if let Some(h) = held.take() {
                                let shift = h.text.len();
                                p.text.insert_str(0, &h.text);
                                p.marks = h.marks.into_iter().chain(p.marks.into_iter().map(|m| Mark { start: m.start + shift, end: m.end + shift, ..m })).collect();
                            }
                            if !skip_note {
                                finish(p, note.unwrap_or(part), headings, &mut cell, &mut doc.blocks);
                            }
                        }
                    }
                }
                b"w:tc" => {
                    if tables.len() == 1 {
                        if let Some(c) = cell.take() {
                            if !c.text.is_empty() {
                                doc.blocks.push(c);
                            }
                        }
                    }
                }
                b"w:tbl" => {
                    tables.pop();
                }
                b"w:footnote" | b"w:endnote" | b"w:comment" => {
                    note = None;
                    skip_note = false;
                }
                _ => {}
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
}

fn zip_text(z: &mut zip::ZipArchive<std::io::Cursor<&[u8]>>, name: &str) -> Option<String> {
    let mut f = z.by_name(name).ok()?;
    let mut s = String::new();
    f.read_to_string(&mut s).ok()?;
    Some(s)
}

/// A Word document: the body, then footnotes, endnotes and comments.
pub fn read_docx(bytes: &[u8]) -> Result<Doc, String> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|_| "not a Word document (.docx)".to_string())?;
    // The document is where the package says it is, most often word/document.xml.
    let main = zip_text(&mut z, "_rels/.rels").and_then(|r| relation(&r, "officeDocument", "")).unwrap_or_else(|| "word/document.xml".to_string());
    let body = zip_text(&mut z, &main).ok_or_else(|| "not a Word document (.docx): it has no text".to_string())?;
    // Its other parts are where its own relations say, or in the usual places.
    let (dir, file) = main.rsplit_once('/').unwrap_or(("", main.as_str()));
    let rels = zip_text(&mut z, &format!("{}{}_rels/{file}.rels", dir, if dir.is_empty() { "" } else { "/" }));
    let mut part = |kind: &str, usual: &str| {
        let at = rels.as_deref().and_then(|r| relation(r, kind, dir)).unwrap_or_else(|| format!("word/{usual}"));
        zip_text(&mut z, &at)
    };
    let headings = part("styles", "styles.xml").map(|s| heading_styles(&s)).unwrap_or_default();
    let mut doc = Doc::default();
    read_part(&body, Part::Body, &headings, &mut doc);
    if let Some(x) = part("footnotes", "footnotes.xml") {
        read_part(&x, Part::Footnote(0), &headings, &mut doc);
    }
    if let Some(x) = part("endnotes", "endnotes.xml") {
        read_part(&x, Part::Endnote(0), &headings, &mut doc);
    }
    if let Some(x) = part("comments", "comments.xml") {
        read_part(&x, Part::Remark(0), &headings, &mut doc);
    }
    Ok(doc)
}

/// The part a relations file points to for a kind of relation (its type's last word), as a path in the package.
fn relation(rels: &str, kind: &str, dir: &str) -> Option<String> {
    let mut r = Reader::from_str(rels);
    while let Ok(ev) = r.read_event() {
        match ev {
            Event::Start(e) | Event::Empty(e) if e.name().as_ref() == b"Relationship" => {
                let ty = attr(&e, b"Type").unwrap_or_default();
                if ty.rsplit('/').next() == Some(kind) && attr(&e, b"TargetMode").as_deref() != Some("External") {
                    let target = attr(&e, b"Target")?;
                    // Absolute in the package, or relative to the part whose relations these are.
                    let mut parts: Vec<&str> = if let Some(abs) = target.strip_prefix('/') {
                        abs.split('/').collect()
                    } else {
                        dir.split('/').filter(|s| !s.is_empty()).chain(target.split('/')).collect()
                    };
                    let mut out: Vec<&str> = Vec::new();
                    for p in parts.drain(..) {
                        match p {
                            ".." => {
                                out.pop();
                            }
                            "." | "" => {}
                            p => out.push(p),
                        }
                    }
                    return Some(out.join("/"));
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;

    /// A .docx made of a body (the inside of `<w:body>`), and optional styles and footnotes.
    pub(crate) fn docx(body: &str, footnotes: Option<&str>) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut z = zip::ZipWriter::new(std::io::Cursor::new(&mut buf));
            let o = zip::write::SimpleFileOptions::default();
            let ns = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main""#;
            z.start_file("word/document.xml", o).unwrap();
            write!(z, r#"<?xml version="1.0"?><w:document {ns}><w:body>{body}</w:body></w:document>"#).unwrap();
            z.start_file("word/styles.xml", o).unwrap();
            write!(
                z,
                r#"<w:styles {ns}><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style><w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/></w:style></w:styles>"#
            )
            .unwrap();
            if let Some(f) = footnotes {
                z.start_file("word/footnotes.xml", o).unwrap();
                write!(
                    z,
                    r#"<w:footnotes {ns}><w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>{f}</w:footnotes>"#
                )
                .unwrap();
            }
            z.finish().unwrap();
        }
        buf
    }

    fn texts(d: &Doc) -> Vec<&str> {
        d.blocks.iter().map(|b| b.text.as_str()).collect()
    }

    #[test]
    fn code_crlf_same_as_lf() {
        assert_eq!(read_code("a\r\nb\r\n"), read_code("a\nb\n"));
        assert_eq!(texts(&read_code("a\nb")), ["a", "b"]);
        assert!(read_code("").blocks.is_empty());
    }

    #[test]
    fn tex_rewrapped_joins_lines() {
        let a = read_tex("We study firms\nand their cash.\n\nNext one.\n");
        let b = read_tex("We study firms and\ntheir cash.\n\nNext one.\n");
        assert_eq!(texts(&a), ["We study firms and their cash.", "Next one."]);
        assert_eq!(a, b);
    }

    #[test]
    fn tex_splits_at_sections_and_items() {
        let d = read_tex("\\section{Intro}\nText here\ngoes on.\n\\begin{itemize}\n\\item One\nmore\n\\item Two\n\\end{itemize}\n\\begin{tabular}{ll}\na & b \\\\\nc & d \\\\\n\\end{tabular}\n");
        let kinds: Vec<&Kind> = d.blocks.iter().map(|b| &b.kind).collect();
        assert_eq!(texts(&d), ["\\section{Intro}", "Text here goes on.", "\\begin{itemize}", "\\item One more", "\\item Two", "\\end{itemize}", "\\begin{tabular}{ll}", "a & b \\\\", "c & d \\\\", "\\end{tabular}"]);
        assert_eq!(kinds[0], &Kind::Heading { level: 1 });
        assert_eq!(kinds[3], &Kind::Item);
        assert_eq!(kinds[7], &Kind::Line);
    }

    #[test]
    fn tex_environments_closed_on_the_line_they_open_do_not_stay_open() {
        let after = "\n\nText that\nwraps.\n";
        for (what, tex) in [
            ("one line", "\\begin{equation} x \\end{equation}"),
            ("closed after a rule", "\\begin{table}\n\\begin{tabular}{l}\na \\\\\n\\bottomrule\\end{tabular}\n\\end{table}"),
            ("a macro", "\\newcommand{\\be}{\\begin{equation}}"),
            ("in a comment", "a % \\begin{equation}"),
        ] {
            let d = read_tex(&format!("{tex}{after}"));
            assert_eq!(texts(&d).last(), Some(&"Text that wraps."), "{what}");
        }
        // One opened within a line of text is read line by line until it ends.
        assert_eq!(texts(&read_tex("So \\begin{align}\na\nb\n\\end{align}\nand on\nit goes")), ["So \\begin{align}", "a", "b", "\\end{align}", "and on it goes"]);
    }

    #[test]
    fn tex_comments_hidden_whole_and_inline() {
        let d = read_tex_without_comments("We study firms % TODO cite\n% a whole line\nand their 5\\% cash.\n");
        assert_eq!(texts(&d), ["We study firms and their 5\\% cash."]);
        // Verbatim text keeps its %.
        let v = read_tex_without_comments("\\begin{verbatim}\nx % y\n\\end{verbatim}\n");
        assert_eq!(texts(&v), ["\\begin{verbatim}", "x % y", "\\end{verbatim}"]);
    }

    #[test]
    fn tex_comment_lines_are_comment_blocks() {
        let d = read_tex("Text\n% a note\nmore text\n");
        assert_eq!(texts(&d), ["Text", "% a note", "more text"]);
        assert_eq!(d.blocks[1].kind, Kind::Comment);
    }

    #[test]
    fn docx_runs_and_rsids_read_as_one_paragraph() {
        let a = docx(r#"<w:p><w:r><w:t>Cash holdings rose.</w:t></w:r></w:p>"#, None);
        let b = docx(
            r#"<w:p w:rsidR="00AB12"><w:r w:rsidRPr="0011"><w:t xml:space="preserve">Cash </w:t></w:r><w:proofErr w:type="spellStart"/><w:r><w:t>holdings</w:t></w:r><w:proofErr w:type="spellEnd"/><w:r w:rsidR="99"><w:t xml:space="preserve"> rose.</w:t></w:r></w:p>"#,
            None,
        );
        assert_eq!(read_docx(&a).unwrap(), read_docx(&b).unwrap());
        assert_eq!(texts(&read_docx(&a).unwrap()), ["Cash holdings rose."]);
    }

    #[test]
    fn docx_tracked_changes_read_as_now() {
        let d = read_docx(&docx(r#"<w:p><w:r><w:t xml:space="preserve">Firms </w:t></w:r><w:del w:id="1" w:author="A"><w:r><w:delText>often </w:delText></w:r></w:del><w:ins w:id="2" w:author="A"><w:r><w:t xml:space="preserve">rarely </w:t></w:r></w:ins><w:r><w:t>save.</w:t></w:r></w:p>"#, None)).unwrap();
        assert_eq!(texts(&d), ["Firms rarely save."]);
        assert!(d.tracked);
    }

    #[test]
    fn docx_headings_tables_footnotes() {
        let body = r#"<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Data</w:t></w:r></w:p>
<w:p><w:r><w:t xml:space="preserve">We use </w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t>CRSP</w:t></w:r><w:r><w:t>.</w:t></w:r><w:r><w:footnoteReference w:id="1"/></w:r></w:p>
<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>An item &amp; more</w:t></w:r></w:p>
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Mean</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>0.12</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"#;
        let notes = r#"<w:footnote w:id="1"><w:p><w:r><w:t>From WRDS.</w:t></w:r></w:p></w:footnote>"#;
        let d = read_docx(&docx(body, Some(notes))).unwrap();
        assert_eq!(texts(&d), ["Data", "We use CRSP.[^1]", "An item & more", "Mean", "0.12", "From WRDS."]);
        assert_eq!(d.blocks[0].kind, Kind::Heading { level: 1 });
        assert_eq!(d.blocks[1].marks, [Mark { start: 7, end: 11, bold: true, italic: false }]);
        assert_eq!(d.blocks[2].kind, Kind::Item);
        assert_eq!(d.blocks[4].kind, Kind::Cell { table: 1, row: 1, col: 2 });
        assert_eq!(d.blocks[5].kind, Kind::Footnote { n: 1 });
        assert!(!d.tracked);
    }

    #[test]
    fn docx_real_word_structure() {
        // A tab stop of the paragraph is not text; a tab in the text is.
        let stops = |pos: &str| docx(&format!(r#"<w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="{pos}"/></w:tabs></w:pPr><w:r><w:t>A</w:t></w:r><w:r><w:tab/></w:r><w:r><w:t>B</w:t></w:r></w:p>"#), None);
        assert_eq!(read_docx(&stops("720")).unwrap(), read_docx(&stops("1440")).unwrap());
        assert_eq!(texts(&read_docx(&stops("720")).unwrap()), ["A\tB"]);
        // An equation's text is read.
        let eq = |x: &str| docx(&format!(r#"<w:p><w:r><w:t xml:space="preserve">So </w:t></w:r><m:oMath xmlns:m="m"><m:r><m:t>{x}</m:t></m:r></m:oMath></w:p>"#), None);
        assert_eq!(texts(&read_docx(&eq("y=a+b")).unwrap()), ["So y=a+b"]);
        // A text box's text once, not again from its fallback.
        let boxed = r#"<w:p><w:r><mc:AlternateContent xmlns:mc="mc"><mc:Choice Requires="wps"><w:drawing><w:txbxContent><w:p><w:r><w:t>Boxed</w:t></w:r></w:p></w:txbxContent></w:drawing></mc:Choice><mc:Fallback><w:pict><w:txbxContent><w:p><w:r><w:t>Boxed</w:t></w:r></w:p></w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r><w:r><w:t>After</w:t></w:r></w:p>"#;
        assert_eq!(texts(&read_docx(&docx(boxed, None)).unwrap()), ["Boxed", "After"]);
        // Formatting before a tracked change does not overwrite the current one.
        let changed = r#"<w:p><w:pPr><w:pStyle w:val="Heading1"/><w:pPrChange w:id="1"><w:pPr><w:pStyle w:val="Normal"/></w:pPr></w:pPrChange></w:pPr><w:r><w:rPr><w:b/><w:rPrChange w:id="2"><w:rPr><w:b w:val="0"/></w:rPr></w:rPrChange></w:rPr><w:t>Data</w:t></w:r></w:p>"#;
        let d = read_docx(&docx(changed, None)).unwrap();
        assert_eq!(d.blocks[0].kind, Kind::Heading { level: 1 });
        assert!(d.blocks[0].marks[0].bold);
        assert!(d.tracked);
    }

    #[test]
    fn docx_comments_drop_caps_and_hyphens() {
        let mut buf = Vec::new();
        {
            let mut z = zip::ZipWriter::new(std::io::Cursor::new(&mut buf));
            let o = zip::write::SimpleFileOptions::default();
            let ns = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main""#;
            z.start_file("word/document.xml", o).unwrap();
            write!(z, r#"<w:document {ns}><w:body><w:p><w:pPr><w:framePr w:dropCap="drop" w:lines="3"/></w:pPr><w:r><w:t>D</w:t></w:r></w:p><w:p><w:r><w:t>rop cap and a non</w:t></w:r><w:r><w:noBreakHyphen/><w:t>breaking</w:t><w:softHyphen/><w:t>word.</w:t></w:r><w:commentRangeStart w:id="0"/></w:p></w:body></w:document>"#).unwrap();
            z.start_file("word/comments.xml", o).unwrap();
            write!(z, r#"<w:comments {ns}><w:comment w:id="0" w:author="A"><w:p><w:r><w:t>Check this.</w:t></w:r></w:p></w:comment></w:comments>"#).unwrap();
            z.finish().unwrap();
        }
        let d = read_docx(&buf).unwrap();
        assert_eq!(texts(&d), ["Drop cap and a non-breakingword.", "Check this."]);
        assert_eq!(d.blocks[1].kind, Kind::Remark { n: 0 });
    }

    #[test]
    fn docx_not_a_zip_is_an_error() {
        assert!(read_docx(b"\xD0\xCF\x11\xE0 an old .doc").is_err());
    }

    #[test]
    fn families() {
        assert_eq!(family("DO"), Some(Family::Code));
        assert_eq!(family("tex"), Some(Family::Tex));
        assert_eq!(family("docx"), Some(Family::Docx));
        assert_eq!(family("dta"), Some(Family::Data));
        assert_eq!(family("CSV"), Some(Family::Data));
        assert_eq!(family("pdf"), None);
    }
}
