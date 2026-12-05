//! A PDF's text with its layout: lines with their font size, whether they
//! are bold, and where they are, in reading order.
//!
//! Read with PDFium, chosen over `pdf-extract` by a bake-off on 40 journal
//! articles: both found text in the same papers and took about 0.05–0.08 s
//! each, but PDFium tells bold type (how journals set most section headings)
//! and placed characters well enough that a short line naming the data
//! section was found in 29 papers against 24.
//!
//! Two columns are read one after the other, not across; a line spanning
//! both (a section heading, a table, the title) keeps its place between.
//! Running heads and feet, repeated on many pages, and page numbers are left
//! out.

use std::collections::HashMap;
use std::path::Path;

use pdfium_render::prelude::*;

/// One line of text.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    /// 1-based.
    pub page: u32,
    pub text: String,
    /// The usual size of its letters, in points.
    pub size: f32,
    /// Most of its letters are bold.
    pub bold: bool,
    /// Left and right edges and baseline, in points from the page's bottom left.
    pub x0: f32,
    pub x1: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Default)]
pub struct Pages {
    pub lines: Vec<Line>,
    pub pages: u32,
    /// No text layer: a scan.
    pub scanned: bool,
}

/// PDFium, bound to its library (bundled with frds).
pub fn bind(library: &Path) -> Result<Pdfium, String> {
    Pdfium::bind_to_library(library).map(Pdfium::new).map_err(|e| format!("PDFium could not be loaded from {}: {e}", library.display()))
}

/// A character as placed on a page.
#[derive(Debug, Clone)]
struct Char {
    c: char,
    x0: f32,
    x1: f32,
    y: f32,
    size: f32,
    bold: bool,
}

fn is_bold(ch: &PdfPageTextChar) -> bool {
    let name = ch.font_name().to_lowercase();
    name.contains("bold") || name.contains("semibold") || name.contains("heavy") || name.contains("black") || name.ends_with(",b") || name.contains("-bd") || ch.font_is_bold_reenforced()
        || matches!(ch.font_weight(), Some(PdfFontWeight::Weight600 | PdfFontWeight::Weight700Bold | PdfFontWeight::Weight800 | PdfFontWeight::Weight900))
}

/// The text of a PDF's first `most_pages` pages, as lines in reading order.
pub fn read_pdf(pdfium: &Pdfium, bytes: &[u8], most_pages: u32) -> Result<Pages, String> {
    let doc = pdfium.load_pdf_from_byte_slice(bytes, None).map_err(|e| format!("not a PDF frds can read: {e}"))?;
    let mut lines = Vec::new();
    let mut pages = 0;
    let mut letters = 0usize;
    let mut heights = Vec::new();
    for (i, page) in doc.pages().iter().enumerate().take(most_pages as usize) {
        pages += 1;
        let width = page.width().value;
        let height = page.height().value;
        heights.push(height);
        let Ok(text) = page.text() else { continue };
        let mut chars = Vec::new();
        for ch in text.chars().iter() {
            let Some(s) = ch.unicode_string() else { continue };
            let Some(c) = s.chars().next() else { continue };
            if c.is_control() && c != '\t' {
                continue;
            }
            // Text set at an angle (a publisher's watermark running up the margin) is not the paper's.
            if ch.angle_degrees().is_ok_and(|d| {
                let d = d.rem_euclid(360.0);
                d > 2.0 && d < 358.0
            }) {
                continue;
            }
            let Ok(b) = ch.loose_bounds() else { continue };
            let size = ch.scaled_font_size().value;
            if !c.is_whitespace() {
                letters += 1;
            }
            // Spaces are worked out from the gaps between letters: PDFium's own put some inside words ("W e", "c overs").
            if c.is_whitespace() {
                continue;
            }
            chars.push(Char { c, x0: b.left().value, x1: b.right().value, y: b.bottom().value, size, bold: is_bold(&ch) });
        }
        lines.extend(page_lines(i as u32 + 1, &chars, width, height));
    }
    // A scan has next to no letters; a short page of text has a hundred or more.
    let scanned = pages > 0 && letters < 50 * pages.min(3) as usize;
    let mut out = Pages { lines, pages, scanned };
    drop_running(&mut out, |p| heights.get(p as usize - 1).copied().unwrap_or(792.0));
    Ok(out)
}

/// The same as [`read_pdf`], with pdf-inspector (pure Rust, on lopdf) reading the PDF instead of PDFium: its
/// positioned text runs are split into characters spread across each run's width, then read into lines as
/// PDFium's are. For comparing the two readers (the `inspector` feature).
#[cfg(feature = "inspector")]
pub fn read_inspector(bytes: &[u8], most_pages: u32) -> Result<Pages, String> {
    let mut opts = pdf_inspector::PositionOptions::default();
    // A heavy font counts as bold, as PDFium's weight does.
    opts.bold_from_weight = std::env::var("FRDS_LIT_WEIGHT_BOLD").map_or(true, |v| v != "0");
    // Only the pages read (pdf-inspector counts from 1).
    let only: std::collections::HashSet<u32> = (1..=most_pages).collect();
    let items = pdf_inspector::extract_text_with_positions_mem_with_options(bytes, Some(&only), opts).map_err(|e| format!("not a PDF frds can read: {e}"))?;
    let pages = items.iter().map(|i| i.page).max().unwrap_or(0).min(most_pages);
    let mut lines = Vec::new();
    let mut letters = 0usize;
    let mut heights = Vec::new();
    for page in 1..=pages {
        let on: Vec<&pdf_inspector::TextItem> = items.iter().filter(|i| i.page == page).collect();
        // The page's size is not given; its text's extent stands in (columns are found from its middle).
        let width = on.iter().map(|i| i.x + i.width).fold(0.0f32, f32::max).max(612.0);
        let height = on.iter().map(|i| i.y + i.height).fold(0.0f32, f32::max).max(792.0);
        heights.push(height);
        let mut chars = Vec::new();
        for i in on {
            // Text set at an angle (a publisher's watermark running up the margin) is not the paper's.
            let d = i.rotation.rem_euclid(360.0);
            if d > 2.0 && d < 358.0 {
                continue;
            }
            let cs: Vec<char> = i.text.chars().filter(|c| !c.is_control() || *c == '\t').collect();
            if cs.is_empty() {
                continue;
            }
            let step = i.width / cs.len() as f32;
            for (k, c) in cs.iter().enumerate() {
                if c.is_whitespace() {
                    continue;
                }
                letters += 1;
                let x0 = i.x + step * k as f32;
                chars.push(Char { c: *c, x0, x1: x0 + step, y: i.y, size: i.font_size, bold: i.is_bold });
            }
        }
        lines.extend(page_lines(page, &chars, width, height));
    }
    let scanned = pages > 0 && letters < 50 * pages.min(3) as usize;
    let mut out = Pages { lines, pages, scanned };
    drop_running(&mut out, |p| heights.get(p as usize - 1).copied().unwrap_or(792.0));
    Ok(out)
}

/// pdf-inspector's own layout: its Markdown, page by page (its reading order across columns, its headings),
/// as lines. A heading (`#`) or a line all in bold is a bold line a size up; tables' rows are kept as text.
#[cfg(feature = "inspector")]
pub fn read_markdown(bytes: &[u8], most_pages: u32) -> Result<Pages, String> {
    let r = pdf_inspector::extract_pages_markdown_mem(bytes, None).map_err(|e| format!("not a PDF frds can read: {e}"))?;
    let mut lines = Vec::new();
    let mut letters = 0usize;
    let pages = (r.pages.len() as u32).min(most_pages);
    for (i, p) in r.pages.iter().take(most_pages as usize).enumerate() {
        let page = i as u32 + 1;
        for raw in p.markdown.lines() {
            let t = raw.trim();
            if t.is_empty() || t.starts_with("<!--") || t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ')) {
                continue;
            }
            let hashes = t.chars().take_while(|c| *c == '#').count();
            let (text, heading) = if hashes > 0 { (t[hashes..].trim().to_string(), true) } else { (t.to_string(), false) };
            let all_bold = text.starts_with("**") && text.ends_with("**") && text.len() > 4;
            let text = text.replace("**", "").replace("__", "").replace('|', " ");
            let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
            letters += text.chars().filter(|c| c.is_alphanumeric()).count();
            let (size, bold) = if heading { (12.0 - (hashes.min(4) as f32 - 1.0) * 0.5, true) } else if all_bold { (10.0, true) } else { (10.0, false) };
            lines.push(Line { page, text: normalise(&text), size, bold, x0: 0.0, x1: 0.0, y: 0.0 });
        }
    }
    let scanned = pages > 0 && letters < 50 * pages.min(3) as usize;
    Ok(Pages { lines, pages, scanned })
}

/// A page's characters as fragments of lines (split where a gap is wider
/// than a column gutter), then ordered: two columns one after the other.
fn page_lines(page: u32, chars: &[Char], width: f32, _height: f32) -> Vec<Line> {
    // Characters with the same baseline, near enough.
    let mut rows: Vec<Vec<&Char>> = Vec::new();
    let mut sorted: Vec<&Char> = chars.iter().collect();
    sorted.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x0.total_cmp(&b.x0)));
    for c in sorted {
        let tol = (c.size * 0.35).max(1.0);
        match rows.iter_mut().rev().take(3).find(|r| (r[0].y - c.y).abs() <= tol) {
            Some(r) => r.push(c),
            None => rows.push(vec![c]),
        }
    }
    let mut frags = Vec::new();
    for mut row in rows {
        row.sort_by(|a, b| a.x0.total_cmp(&b.x0));
        let mut cur: Vec<&Char> = Vec::new();
        for c in row {
            if let Some(last) = cur.last() {
                // A gap wider than about two letters' worth starts another fragment (a column gutter).
                if c.x0 - last.x1 > last.size.max(c.size).max(4.0) * 1.6 && !c.c.is_whitespace() {
                    frags.push(line_of(page, &cur));
                    cur.clear();
                }
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            frags.push(line_of(page, &cur));
        }
    }
    frags.retain(|l| !l.text.trim().is_empty());
    order(frags, width)
}

fn line_of(page: u32, cs: &[&Char]) -> Line {
    let mut text = String::new();
    let mut last: Option<&Char> = None;
    for c in cs {
        if let Some(l) = last {
            let gap = c.x0 - l.x1;
            if gap > l.size.max(1.0) * 0.15 && !text.ends_with(' ') && !c.c.is_whitespace() {
                text.push(' ');
            }
        }
        if !(c.c.is_whitespace() && text.ends_with(' ')) {
            text.push(if c.c.is_whitespace() { ' ' } else { c.c });
        }
        last = Some(c);
    }
    let mut sizes: Vec<f32> = cs.iter().filter(|c| !c.c.is_whitespace()).map(|c| c.size).collect();
    sizes.sort_by(|a, b| a.total_cmp(b));
    let size = sizes.get(sizes.len() / 2).copied().unwrap_or(0.0);
    let letters = cs.iter().filter(|c| !c.c.is_whitespace()).count().max(1);
    let bold = cs.iter().filter(|c| c.bold).count() * 2 > letters;
    Line { page, text: normalise(text.trim()), size, bold, x0: cs.first().map(|c| c.x0).unwrap_or(0.0), x1: cs.last().map(|c| c.x1).unwrap_or(0.0), y: cs.first().map(|c| c.y).unwrap_or(0.0) }
}

/// Reading order: one column top to bottom; with two, the left column then
/// the right, each up to the next line spanning both, which keeps its place.
fn order(mut frags: Vec<Line>, width: f32) -> Vec<Line> {
    frags.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x0.total_cmp(&b.x0)));
    let mid = width / 2.0;
    let gutter = width * 0.04;
    let left = |l: &Line| l.x1 <= mid + gutter;
    let right = |l: &Line| l.x0 >= mid - gutter;
    let lefts = frags.iter().filter(|l| left(l) && !right(l)).count();
    let rights = frags.iter().filter(|l| right(l) && !left(l)).count();
    if lefts < 5 || rights < 5 || (lefts + rights) * 10 < frags.len() * 5 {
        return frags;
    }
    let mut out = Vec::with_capacity(frags.len());
    let (mut l, mut r) = (Vec::new(), Vec::new());
    for f in frags {
        if left(&f) && !right(&f) {
            l.push(f);
        } else if right(&f) && !left(&f) {
            r.push(f);
        } else {
            out.append(&mut l);
            out.append(&mut r);
            out.push(f);
        }
    }
    out.append(&mut l);
    out.append(&mut r);
    out
}

/// Running heads and feet (the same text near the top or bottom of many
/// pages, page numbers aside) and lone page numbers are left out.
fn drop_running(p: &mut Pages, height_of: impl Fn(u32) -> f32) {
    if p.pages < 3 {
        return;
    }
    let mut heights: HashMap<u32, f32> = HashMap::new();
    let key = |t: &str| t.chars().filter(|c| !c.is_ascii_digit()).collect::<String>().trim().to_lowercase();
    let mut seen: HashMap<String, std::collections::HashSet<u32>> = HashMap::new();
    for l in &p.lines {
        let h = *heights.entry(l.page).or_insert_with(|| height_of(l.page));
        if l.y > h * 0.9 || l.y < h * 0.08 {
            seen.entry(key(&l.text)).or_default().insert(l.page);
        }
    }
    let pages = p.pages;
    p.lines.retain(|l| {
        let h = heights.get(&l.page).copied().unwrap_or(792.0);
        let edge = l.y > h * 0.9 || l.y < h * 0.08;
        if !edge {
            return true;
        }
        let k = key(&l.text);
        let number = l.text.trim().chars().all(|c| c.is_ascii_digit() || c.is_whitespace()) && !l.text.trim().is_empty();
        let repeated = !k.is_empty() && seen.get(&k).is_some_and(|s| s.len() * 10 >= pages as usize * 3 && s.len() >= 3);
        !(number || repeated)
    });
}

/// Text as compared: ligatures spelled out, soft hyphens gone, quotes and
/// dashes made plain, and letters spaced one by one ("W e m a n u a l l y")
/// joined again.
pub fn normalise(s: &str) -> String {
    let mut t = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            'ﬁ' => t.push_str("fi"),
            'ﬂ' => t.push_str("fl"),
            'ﬀ' => t.push_str("ff"),
            'ﬃ' => t.push_str("ffi"),
            'ﬄ' => t.push_str("ffl"),
            'ﬅ' | 'ﬆ' => t.push_str("st"),
            '\u{00AD}' => {}
            '\u{2018}' | '\u{2019}' | '\u{2032}' => t.push('\''),
            '\u{201C}' | '\u{201D}' => t.push('"'),
            '\u{2010}' | '\u{2011}' | '\u{2212}' => t.push('-'),
            '\u{00A0}' | '\u{2009}' | '\u{202F}' => t.push(' '),
            c => t.push(c),
        }
    }
    join_spaced(&t)
}

/// Five or more single letters in a row, each followed by one space, are one word.
fn join_spaced(s: &str) -> String {
    let words: Vec<&str> = s.split(' ').collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let mut j = i;
        while j < words.len() && words[j].chars().count() == 1 && words[j].chars().all(char::is_alphabetic) {
            j += 1;
        }
        if j - i >= 5 {
            out.push(words[i..j].concat());
            i = j;
        } else {
            out.push(words[i].to_string());
            i += 1;
        }
    }
    out.join(" ")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// PDFium for tests: `FRDS_PDFIUM`, or the copy `scripts/fetch-pdfium.mjs` puts in the app's folder.
    pub(crate) fn pdfium() -> Option<Pdfium> {
        let path = std::env::var("FRDS_PDFIUM").map(std::path::PathBuf::from).unwrap_or_else(|_| {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src-tauri/pdfium");
            ["pdfium.dll", "libpdfium.dylib", "libpdfium.so"].iter().map(|n| dir.join(n)).find(|p| p.exists()).unwrap_or(dir)
        });
        match bind(&path) {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("skipped: {e} (run node scripts/fetch-pdfium.mjs)");
                None
            }
        }
    }

    /// A run of text on a test page: x, y, size, bold, text.
    pub(crate) type Run<'a> = (f32, f32, f32, bool, &'a str);

    /// A PDF made of pages of text runs.
    pub(crate) fn pdf(pages: &[Vec<Run>]) -> Vec<u8> {
        use lopdf::content::{Content, Operation};
        use lopdf::{dictionary, Document, Object, Stream};
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let regular = doc.add_object(dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" });
        let bold = doc.add_object(dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica-Bold" });
        let resources = doc.add_object(dictionary! { "Font" => dictionary! { "F1" => regular, "F2" => bold } });
        let mut kids = Vec::new();
        for runs in pages {
            let mut ops = Vec::new();
            for (x, y, size, b, text) in runs {
                ops.push(Operation::new("BT", vec![]));
                ops.push(Operation::new("Tf", vec![Object::Name(if *b { b"F2".to_vec() } else { b"F1".to_vec() }), (*size).into()]));
                ops.push(Operation::new("Td", vec![(*x).into(), (*y).into()]));
                ops.push(Operation::new("Tj", vec![Object::string_literal(*text)]));
                ops.push(Operation::new("ET", vec![]));
            }
            let content = doc.add_object(Stream::new(dictionary! {}, Content { operations: ops }.encode().unwrap()));
            let page = doc.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id, "Contents" => content, "Resources" => resources, "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()] });
            kids.push(page.into());
        }
        let count = kids.len() as i64;
        doc.objects.insert(pages_id, Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => kids, "Count" => count }));
        let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog);
        let mut out = Vec::new();
        doc.save_to(&mut out).unwrap();
        out
    }

    fn texts(p: &Pages) -> Vec<&str> {
        p.lines.iter().map(|l| l.text.as_str()).collect()
    }

    #[test]
    fn sizes_bold_and_two_columns_in_order() {
        let Some(lib) = pdfium() else { return };
        let mut page = vec![(150.0, 740.0, 16.0, true, "A Title Across the Page"), (72.0, 700.0, 10.0, true, "2. Data")];
        for (i, y) in (0..8).map(|i| (i, 680.0 - i as f32 * 14.0)) {
            page.push((72.0, y, 10.0, false, ["left one", "left two", "left three", "left four", "left five", "left six", "left seven", "left eight"][i]));
            page.push((320.0, y, 10.0, false, ["right one", "right two", "right three", "right four", "right five", "right six", "right seven", "right eight"][i]));
        }
        let p = read_pdf(&lib, &pdf(&[page]), 80).unwrap();
        let t = texts(&p);
        assert_eq!(t[0], "A Title Across the Page");
        assert!(p.lines[0].size > 15.0 && p.lines[0].bold);
        let data = p.lines.iter().find(|l| l.text == "2. Data").unwrap();
        assert!(data.bold && (data.size - 10.0).abs() < 0.5);
        let at = |s: &str| t.iter().position(|x| *x == s).unwrap();
        assert!(at("left eight") < at("right one"), "the left column is read before the right: {t:?}");
        assert!(!p.scanned);
    }

    #[test]
    fn running_heads_and_page_numbers_go() {
        let Some(lib) = pdfium() else { return };
        let page = |n: &'static str| vec![(72.0, 760.0, 8.0, false, "Journal of Finance, Vol. 1"), (72.0, 600.0, 10.0, false, "Body text here that stays."), (300.0, 30.0, 8.0, false, n)];
        let p = read_pdf(&lib, &pdf(&[page("1"), page("2"), page("3"), page("4")]), 80).unwrap();
        assert!(texts(&p).iter().all(|t| *t == "Body text here that stays."), "{:?}", texts(&p));
    }

    #[test]
    fn a_page_without_text_is_a_scan() {
        let Some(lib) = pdfium() else { return };
        let p = read_pdf(&lib, &pdf(&[vec![(72.0, 700.0, 10.0, false, "x")]]), 80).unwrap();
        assert!(p.scanned);
    }

    #[test]
    fn normalising() {
        assert_eq!(normalise("ﬁrms ﬂow\u{00AD}ing “data” – ok"), "firms flowing \"data\" – ok");
        assert_eq!(normalise("W e m a n u a l l y match"), "Wemanually match");
        assert_eq!(normalise("a b c data"), "a b c data");
    }
}
