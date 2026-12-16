//! A PDF's text with its layout: lines with their font size, whether they
//! are bold, and where they are, in reading order.
//!
//! Read with pdf-inspector (pure Rust, on lopdf): its positioned text runs
//! are split into characters spread across each run's width, then read into
//! lines here. It reads about 40% faster than PDFium did and its text served
//! a model as well; it leaves out an old scan's invisible OCR layer, so such a
//! paper reads as having no text.
//!
//! Two columns are read one after the other, not across; a line spanning
//! both (a section heading, a table, the title) keeps its place between. The
//! columns are parted where the page has an empty strip down its middle,
//! wherever that falls. Running heads and feet, repeated on many pages, and
//! page numbers are left out.
//!
//! As a layout reader would, it tells what each line is: the body, a
//! footnote (small type at the foot of a column, from a line that starts
//! with its mark), or a row of a table (cells mostly numbers, kept as one
//! line with its cells parted by " | "); and where a paragraph ends (a line
//! stopping well short of its column's right edge). A footnote's mark raised
//! after a word ("returns¹²") is left out; R² keeps its 2.

use std::collections::HashMap;

/// What a line is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kind {
    #[default]
    Body,
    /// Small type at the foot of a column, beginning with a footnote's mark.
    Foot,
    /// A row of a table: its cells, mostly numbers, parted by " | ".
    Table,
}

/// One line of text.
#[derive(Debug, Clone, PartialEq, Default)]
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
    pub kind: Kind,
    /// A paragraph (or a footnote) ends with it.
    pub ends: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Pages {
    pub lines: Vec<Line>,
    pub pages: u32,
    /// No text layer: a scan.
    pub scanned: bool,
    /// Read from a scan's invisible OCR layer.
    pub ocr: bool,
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

/// The text of a PDF's first `most_pages` pages, as lines in reading order. A scan whose text is
/// an invisible layer laid over its images (as OCR software leaves it) is read by that layer.
pub fn read_pdf(bytes: &[u8], most_pages: u32) -> Result<Pages, String> {
    let (first, letters) = read_shown(bytes, most_pages)?;
    // A paper has tens of thousands of letters; a scan next to none, past a cover page of text (a
    // repository's) or a few pages with text of their own.
    if letters >= 3000 {
        return Ok(first);
    }
    match shown_hidden(bytes).map(|b| read_shown(&b, most_pages)) {
        Some(Ok((p, more))) if more >= 3000 && more > letters * 2 => Ok(Pages { ocr: true, ..p }),
        _ => Ok(first),
    }
}

/// The PDF with its invisible text (rendering mode 3, or 7: clipping only) shown, when it has any.
fn shown_hidden(bytes: &[u8]) -> Option<Vec<u8>> {
    use lopdf::content::Content;
    use lopdf::{Document, Object};
    let mut doc = Document::load_mem(bytes).ok()?;
    doc.decompress();
    let mut streams: Vec<lopdf::ObjectId> = doc.get_pages().values().flat_map(|&p| doc.get_page_contents(p)).collect();
    streams.extend(doc.objects.iter().filter(|(_, o)| matches!(o, Object::Stream(s) if s.dict.get(b"Subtype").and_then(|t| t.as_name()).is_ok_and(|n| n == b"Form"))).map(|(id, _)| *id));
    let mut changed = false;
    for id in streams {
        let Ok(Object::Stream(stream)) = doc.get_object_mut(id) else { continue };
        let Ok(mut content) = Content::decode(&stream.content) else { continue };
        let mut here = false;
        for op in content.operations.iter_mut().filter(|o| o.operator == "Tr") {
            if let Some(mode) = op.operands.first().and_then(|m| m.as_i64().ok()).filter(|m| *m == 3 || *m == 7) {
                op.operands = vec![Object::Integer(if mode == 3 { 0 } else { 4 })];
                here = true;
            }
        }
        if here {
            if let Ok(encoded) = content.encode() {
                stream.set_plain_content(encoded);
                changed = true;
            }
        }
    }
    if !changed {
        return None;
    }
    let mut out = Vec::new();
    doc.save_to(&mut out).ok()?;
    Some(out)
}

/// The text pdf-inspector shows, and how many letters it has.
fn read_shown(bytes: &[u8], most_pages: u32) -> Result<(Pages, usize), String> {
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
    // A scan has next to no letters (pdf-inspector gives a page with none no runs at all); a short page of text has a hundred or more.
    let scanned = letters < 50 * pages.clamp(1, 3) as usize;
    let mut out = Pages { lines, pages, scanned, ocr: false };
    drop_running(&mut out, |p| heights.get(p as usize - 1).copied().unwrap_or(792.0));
    let body = body_size(&out.lines);
    for page in out.lines.chunk_by_mut(|a, b| a.page == b.page) {
        mark_feet(page, body);
        mark_ends(page);
    }
    Ok((out, letters))
}

/// The body's type size: the size most of the text is set in.
pub fn body_size(lines: &[Line]) -> f32 {
    let mut by: HashMap<i32, usize> = HashMap::new();
    for l in lines {
        *by.entry((l.size * 2.0).round() as i32).or_default() += l.text.len();
    }
    by.into_iter().max_by_key(|e| (e.1, e.0)).map(|e| e.0 as f32 / 2.0).unwrap_or(10.0)
}

fn overlaps(a: &Line, b: &Line) -> bool {
    a.x0 < b.x1 && b.x0 < a.x1
}

/// A footnote begins with its mark: "1", "12", "*", "†".
fn starts_with_mark(t: &str) -> bool {
    let t = t.trim_start();
    let mark: String = t.chars().take_while(|c| c.is_ascii_digit() || matches!(c, '*' | '†' | '‡' | '§' | '¶')).collect();
    let n = mark.chars().count();
    if n == 0 || n > 3 || (n > 2 && mark.chars().all(|c| c.is_ascii_digit())) {
        return false;
    }
    let rest = t[mark.len()..].trim_start();
    rest.chars().next().is_some_and(|c| c.is_alphabetic() || matches!(c, '(' | '"' | '\'' | '['))
}

/// Footnotes: small type with nothing in the body's type below it in its column, from the
/// highest line of that run that begins with a footnote's mark down.
fn mark_feet(ls: &mut [Line], body: f32) {
    let n = ls.len();
    let small = |l: &Line| l.kind == Kind::Body && l.size < body * 0.9 && l.size >= body * 0.45;
    let cand: Vec<bool> = (0..n).map(|i| small(&ls[i]) && !ls.iter().any(|m| m.y < ls[i].y - 1.0 && overlaps(m, &ls[i]) && m.size >= body * 0.9)).collect();
    // The nearest line above, in the same column.
    let above = |i: usize| (0..n).filter(|&j| ls[j].y > ls[i].y + 0.5 && overlaps(&ls[j], &ls[i])).min_by(|&a, &b| ls[a].y.total_cmp(&ls[b].y));
    let mut seen = vec![false; n];
    let mut order: Vec<usize> = (0..n).filter(|&i| cand[i]).collect();
    order.sort_by(|&a, &b| ls[a].y.total_cmp(&ls[b].y));
    let mut feet = Vec::new();
    for i in order {
        if seen[i] {
            continue;
        }
        let mut run = vec![i];
        seen[i] = true;
        let mut cur = i;
        while let Some(a) = above(cur) {
            // A wide gap parts the footnotes from small type above them (an abstract on the first page).
            if !cand[a] || seen[a] || ls[a].y - ls[cur].y > 2.2 * ls[a].size.max(ls[cur].size) {
                break;
            }
            seen[a] = true;
            run.push(a);
            cur = a;
        }
        if let Some(top) = run.iter().rposition(|&k| starts_with_mark(&ls[k].text)) {
            feet.extend_from_slice(&run[..=top]);
        }
    }
    for &i in &feet {
        ls[i].kind = Kind::Foot;
    }
}

/// Where paragraphs end: a line of the body stopping well short of its column's right edge (the
/// edge most of its column's lines reach), unless it breaks a word; a footnote's last line; a row
/// of a table.
fn mark_ends(ls: &mut [Line]) {
    let n = ls.len();
    let mut ends = vec![false; n];
    for i in 0..n {
        let l = &ls[i];
        ends[i] = match l.kind {
            Kind::Table => true,
            Kind::Foot => ls[i + 1..].iter().find(|m| m.kind == Kind::Foot).is_none_or(|m| starts_with_mark(&m.text)) || ls.get(i + 1).is_some_and(|m| m.kind != Kind::Foot),
            Kind::Body => {
                let width = |m: &Line| m.x1 - m.x0;
                let mut edges: Vec<f32> = ls
                    .iter()
                    .filter(|m| m.kind == Kind::Body && (m.size - l.size).abs() < 1.0 && m.text.split_whitespace().count() >= 5 && overlaps(m, l))
                    .filter(|m| (m.x1.min(l.x1) - m.x0.max(l.x0)) >= 0.5 * width(m).min(width(l)))
                    .map(|m| m.x1)
                    .collect();
                // The next line of the body, as read: a sentence running on starts it in lower case.
                let next = ls[i + 1..].iter().find(|m| m.kind == Kind::Body);
                let next_starts = next.is_some_and(|m| m.text.chars().next().is_some_and(|c| c.is_uppercase() || c.is_ascii_digit() || matches!(c, '(' | '[' | '•' | '-' | '\u{2013}')));
                if edges.len() < 4 || !next_starts || l.text.ends_with('-') {
                    false
                } else {
                    edges.sort_by(|a, b| a.total_cmp(b));
                    let edge = edges[edges.len() * 9 / 10];
                    let left = ls.iter().filter(|m| m.kind == Kind::Body && overlaps(m, l)).map(|m| m.x0).fold(f32::INFINITY, f32::min);
                    // Ragged lines (a working paper set flush left) stop short by a word; a paragraph's
                    // end without a full stop (a caption, an item of a list) stops shorter still.
                    let stops = l.text.ends_with(['.', '?', '!', ':', ')', '"']);
                    l.x1 < edge - 3.0 * l.size.max(4.0) && (stops || l.x1 < edge - 0.4 * (edge - left))
                }
            }
        };
    }
    for (l, e) in ls.iter_mut().zip(ends) {
        l.ends = e;
    }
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
    for r in rows.iter_mut() {
        r.sort_by(|a, b| a.x0.total_cmp(&b.x0));
    }
    lower_marks(&mut rows);
    let mut frags = Vec::new();
    for row in rows {
        let row = without_raised(row);
        let mut parts = Vec::new();
        let mut cur: Vec<&Char> = Vec::new();
        for c in row {
            if let Some(last) = cur.last() {
                // A gap wider than about two letters' worth starts another fragment (a column gutter).
                if c.x0 - last.x1 > last.size.max(c.size).max(4.0) * 1.6 && !c.c.is_whitespace() {
                    parts.push(line_of(page, &cur));
                    cur.clear();
                }
            }
            cur.push(c);
        }
        if !cur.is_empty() {
            parts.push(line_of(page, &cur));
        }
        parts.retain(|l| !l.text.trim().is_empty());
        frags.extend(table_row(parts));
    }
    order(frags, width)
}

/// A footnote's mark, or a list of them.
fn is_mark(c: char) -> bool {
    c.is_ascii_digit() || matches!(c, '*' | '†' | '‡' | '§' | '¶' | ',')
}

/// A raised mark after this is a footnote's: after a word of two letters or more, or after
/// punctuation; not after a lone letter (R², x²) or a number (10⁶).
fn mark_follows(prev: char, before: Option<char>) -> bool {
    (prev.is_alphabetic() && before.is_some_and(char::is_alphabetic)) || matches!(prev, '.' | ',' | ';' | ':' | ')' | '\'' | '"' | '\u{2019}' | '\u{201D}')
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// A row's usual letter size and its baseline (that of its full-size letters).
fn row_base(row: &[&Char]) -> (f32, f32) {
    let size = median(row.iter().filter(|c| !c.c.is_whitespace()).map(|c| c.size).collect());
    let base = median(row.iter().filter(|c| !c.c.is_whitespace() && c.size >= size * 0.9).map(|c| c.y).collect());
    (size, base)
}

/// Footnotes' marks raised on a row of their own: one right after a word is dropped; one
/// starting a line (a footnote's own) is put on that line.
fn lower_marks(rows: &mut Vec<Vec<&Char>>) {
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut drops: Vec<(usize, usize)> = Vec::new();
    for k in 0..rows.len() {
        let r = &rows[k];
        if r.is_empty() || !r.iter().all(|c| c.c.is_whitespace() || is_mark(c.c)) {
            continue;
        }
        let y = median(r.iter().map(|c| c.y).collect());
        let small = r.iter().map(|c| c.size).fold(0.0f32, f32::max);
        let Some(j) = (k + 1..rows.len().min(k + 4)).find(|&j| {
            let (s, base) = row_base(&rows[j]);
            small <= s * 0.8 && y - base >= 0.1 * s && y - base <= 0.8 * s && r.iter().any(|c| rows[j].iter().any(|d| (d.x0 - c.x1).abs() < s || (c.x0 - d.x1).abs() < s))
        }) else {
            continue;
        };
        let (s, _) = row_base(&rows[j]);
        let below = &rows[j];
        // What the mark before did, while the marks run on ("12", "1,2").
        let mut last: Option<(f32, bool)> = None;
        for (ci, c) in r.iter().enumerate() {
            if c.c.is_whitespace() {
                last = None;
                continue;
            }
            if let Some((_, dropped)) = last.filter(|(x1, _)| c.x0 - x1 < 0.5 * s) {
                if dropped {
                    drops.push((k, ci));
                } else {
                    moves.push((k, ci, j));
                }
                last = Some((c.x1, dropped));
                continue;
            }
            let left = below.iter().rposition(|d| !d.c.is_whitespace() && d.x1 <= c.x0 + 0.3 * s);
            let touching = left.filter(|&p| c.x0 - below[p].x1 < 0.5 * s);
            if let Some(p) = touching {
                let before = p.checked_sub(1).map(|q| below[q].c).filter(|b| !b.is_whitespace());
                if mark_follows(below[p].c, before) {
                    drops.push((k, ci));
                    last = Some((c.x1, true));
                } else {
                    // R², x²: kept, on the line it belongs to.
                    moves.push((k, ci, j));
                    last = Some((c.x1, false));
                }
            } else if below.iter().any(|d| d.x0 >= c.x1 - 0.3 * s && d.x0 - c.x1 < 0.6 * s) {
                moves.push((k, ci, j));
                last = Some((c.x1, false));
            } else {
                last = None;
            }
        }
    }
    let mut gone: std::collections::HashSet<(usize, usize)> = drops.into_iter().collect();
    let mut adds: Vec<(usize, &Char)> = Vec::new();
    for (k, ci, j) in moves {
        gone.insert((k, ci));
        adds.push((j, rows[k][ci]));
    }
    for (k, r) in rows.iter_mut().enumerate() {
        let mut ci = 0;
        r.retain(|_| {
            let keep = !gone.contains(&(k, ci));
            ci += 1;
            keep
        });
    }
    for (j, c) in adds {
        rows[j].push(c);
        rows[j].sort_by(|a, b| a.x0.total_cmp(&b.x0));
    }
    rows.retain(|r| !r.is_empty());
}

/// A row without the footnotes' marks raised in it.
fn without_raised(row: Vec<&Char>) -> Vec<&Char> {
    let (size, base) = row_base(&row);
    let raised = |c: &Char| is_mark(c.c) && c.size <= size * 0.8 && c.y - base >= 0.2 * size;
    let mut out: Vec<&Char> = Vec::with_capacity(row.len());
    let mut dropping = false;
    for c in row {
        if raised(c) {
            let prev = out.iter().rev().find(|p| !p.c.is_whitespace());
            let follows = prev.is_some_and(|p| {
                let at = out.iter().rposition(|q| std::ptr::eq(*q, *p)).unwrap_or(0);
                let before = at.checked_sub(1).map(|b| out[b].c).filter(|b| !b.is_whitespace());
                mark_follows(p.c, before) && c.x0 - p.x1 < size * 0.6
            });
            if dropping || follows {
                dropping = true;
                continue;
            }
        } else {
            dropping = false;
        }
        out.push(c);
    }
    out
}

/// A cell of a table: a number, a share, a standard error in brackets, stars.
fn numeric(t: &str) -> bool {
    t.chars().any(|c| c.is_ascii_digit()) && t.chars().all(|c| c.is_ascii_digit() || ",.-+()[]%$*".contains(c) || c == '\u{2212}')
}

/// The fragments of one row: a row of a table (three cells or more, two of them numbers or more)
/// made one line with its cells parted by " | "; a line of mostly numbers marked a table's.
fn table_row(parts: Vec<Line>) -> Vec<Line> {
    let words = |l: &Line| l.text.split_whitespace().count();
    let figures = |l: &Line| {
        let t: Vec<&str> = l.text.split_whitespace().collect();
        let n = t.iter().filter(|w| numeric(w)).count();
        (n, t.len())
    };
    let is_num = |l: &Line| {
        let (n, all) = figures(l);
        n * 5 >= all * 3
    };
    let cells: Vec<usize> = (0..parts.len()).filter(|&i| words(&parts[i]) <= 8).collect();
    if cells.len() >= 3 && cells.iter().filter(|&&i| is_num(&parts[i])).count() >= 2 {
        let mut row = parts[cells[0]].clone();
        row.text = cells.iter().map(|&i| parts[i].text.as_str()).collect::<Vec<_>>().join(" | ");
        row.x1 = parts[*cells.last().unwrap()].x1;
        row.bold = cells.iter().all(|&i| parts[i].bold);
        row.kind = Kind::Table;
        let mut out: Vec<Line> = parts.into_iter().enumerate().filter(|(i, _)| !cells.contains(i)).map(|(_, l)| l).collect();
        out.push(row);
        return out;
    }
    parts
        .into_iter()
        .map(|mut l| {
            let (n, all) = figures(&l);
            if n >= 4 && n * 10 >= all * 7 {
                l.kind = Kind::Table;
            }
            l
        })
        .collect()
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
    let y = row_base(cs).1;
    Line { page, text: normalise(text.trim()), size, bold, x0: cs.first().map(|c| c.x0).unwrap_or(0.0), x1: cs.last().map(|c| c.x1).unwrap_or(0.0), y, ..Line::default() }
}

/// Reading order: one column top to bottom; with two, the left column then
/// the right, each up to the next line spanning both, which keeps its place.
fn order(mut frags: Vec<Line>, width: f32) -> Vec<Line> {
    frags.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x0.total_cmp(&b.x0)));
    let (mid, gutter) = match strip(&frags) {
        Some(mid) => (mid, 2.0),
        None => (width / 2.0, width * 0.04),
    };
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

/// The middle of the widest empty strip down the middle of the text (its middle 30% to 70%), at
/// least 6 points wide, that no line narrower than 60% of the text crosses: where two columns part.
fn strip(frags: &[Line]) -> Option<f32> {
    let lo = frags.iter().map(|l| l.x0).fold(f32::INFINITY, f32::min);
    let hi = frags.iter().map(|l| l.x1).fold(0.0f32, f32::max);
    let span = hi - lo;
    if !(200.0..5000.0).contains(&span) {
        return None;
    }
    let mut cover = vec![0u32; span as usize + 2];
    for l in frags.iter().filter(|l| l.x1 - l.x0 < 0.6 * span) {
        for x in cover.iter_mut().take((l.x1 - lo).max(0.0) as usize + 1).skip((l.x0 - lo).max(0.0) as usize) {
            *x += 1;
        }
    }
    let (from, to) = ((0.3 * span) as usize, (0.7 * span) as usize);
    let mut best: Option<(usize, usize)> = None;
    let mut i = 0;
    while i < cover.len() {
        if cover[i] == 0 {
            let start = i;
            while i < cover.len() && cover[i] == 0 {
                i += 1;
            }
            let (len, centre) = (i - start, (start + i) / 2);
            if len >= 6 && (from..=to).contains(&centre) && best.is_none_or(|b| len > b.0) {
                best = Some((len, centre));
            }
        } else {
            i += 1;
        }
    }
    best.map(|(_, c)| lo + c as f32)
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
            // A footnote's mark set as a superscript letter after a word or punctuation ("2019 alone.¹");
            // R² and m² keep theirs.
            '¹' | '²' | '³' | '\u{2070}'..='\u{2079}' if {
                let mut back = t.chars().rev().skip_while(|c| matches!(c, '¹' | '²' | '³' | '\u{2070}'..='\u{2079}'));
                let prev = back.next();
                prev.is_some_and(|p| mark_follows(p, back.next()))
            } => {}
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
        let mut page = vec![(150.0, 740.0, 16.0, true, "A Title Across the Page"), (72.0, 700.0, 10.0, true, "2. Data")];
        for (i, y) in (0..8).map(|i| (i, 680.0 - i as f32 * 14.0)) {
            page.push((72.0, y, 10.0, false, ["left one", "left two", "left three", "left four", "left five", "left six", "left seven", "left eight"][i]));
            page.push((320.0, y, 10.0, false, ["right one", "right two", "right three", "right four", "right five", "right six", "right seven", "right eight"][i]));
        }
        let p = read_pdf(&pdf(&[page]), 80).unwrap();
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
        let page = |n: &'static str| vec![(72.0, 760.0, 8.0, false, "Journal of Finance, Vol. 1"), (72.0, 600.0, 10.0, false, "Body text here that stays."), (300.0, 30.0, 8.0, false, n)];
        let p = read_pdf(&pdf(&[page("1"), page("2"), page("3"), page("4")]), 80).unwrap();
        assert!(texts(&p).iter().all(|t| *t == "Body text here that stays."), "{:?}", texts(&p));
    }

    #[test]
    fn a_scans_hidden_ocr_layer_is_read() {
        use lopdf::content::{Content, Operation};
        use lopdf::{dictionary, Document, Object, Stream};
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font = doc.add_object(dictionary! { "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica" });
        let resources = doc.add_object(dictionary! { "Font" => dictionary! { "F1" => font } });
        let mut ops = Vec::new();
        for i in 0..40 {
            ops.push(Operation::new("BT", vec![]));
            ops.push(Operation::new("Tr", vec![3.into()]));
            ops.push(Operation::new("Tf", vec![Object::Name(b"F1".to_vec()), 10.into()]));
            ops.push(Operation::new("Td", vec![72.into(), (700 - i * 14).into()]));
            ops.push(Operation::new("Tj", vec![Object::string_literal("We obtain returns from CRSP for the firms here, and the accounting data from Compustat for all years.")]));
            ops.push(Operation::new("ET", vec![]));
        }
        let content = doc.add_object(Stream::new(dictionary! {}, Content { operations: ops }.encode().unwrap()));
        let page = doc.add_object(dictionary! { "Type" => "Page", "Parent" => pages_id, "Contents" => content, "Resources" => resources, "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()] });
        doc.objects.insert(pages_id, Object::Dictionary(dictionary! { "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1 }));
        let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        let p = read_pdf(&bytes, 80).unwrap();
        assert!(!p.scanned && p.ocr);
        assert_eq!(p.lines[0].text, "We obtain returns from CRSP for the firms here, and the accounting data from Compustat for all years.");
    }

    #[test]
    fn a_page_without_text_is_a_scan() {
        let p = read_pdf(&pdf(&[vec![(72.0, 700.0, 10.0, false, "x")]]), 80).unwrap();
        assert!(p.scanned);
    }

    /// Letters set one after another from x, 5 points apart at 10 points (scaled with the size).
    fn set(text: &str, x: f32, y: f32, size: f32) -> Vec<Char> {
        let step = size * 0.5;
        text.chars().enumerate().map(|(k, c)| Char { c, x0: x + step * k as f32, x1: x + step * (k + 1) as f32, y, size, bold: false }).collect()
    }

    fn line_texts(chars: Vec<Char>) -> Vec<String> {
        page_lines(1, &chars, 612.0, 792.0).into_iter().map(|l| l.text).collect()
    }

    #[test]
    fn a_footnotes_raised_mark_after_a_word_goes_and_r_squared_keeps_its_two() {
        for lift in [2.5, 4.0] {
            // "returns¹² and R² is" with the marks raised by `lift`: on the line's row, or on a row of their own.
            let mut cs = set("returns", 72.0, 700.0, 10.0);
            cs.extend(set("12", 107.0, 700.0 + lift, 6.0));
            cs.extend(set(" and R", 113.0, 700.0, 10.0));
            cs.extend(set("2", 143.0, 700.0 + lift, 6.0));
            cs.extend(set(" is", 146.0, 700.0, 10.0));
            assert_eq!(line_texts(cs), vec!["returns and R2 is"], "raised by {lift}");
        }
        // A footnote's own mark, raised before its first word, stays with it.
        let mut cs = set("3", 72.0, 104.0, 5.0);
        cs.extend(set("We thank the editor.", 75.0, 100.0, 8.0));
        assert_eq!(line_texts(cs), vec!["3We thank the editor."]);
        assert_eq!(normalise("in 2019 alone.¹ The R² rose"), "in 2019 alone. The R² rose");
    }

    #[test]
    fn a_tables_row_is_one_line_with_its_cells_parted() {
        let mut cs = set("Leverage", 72.0, 500.0, 9.0);
        cs.extend(set("0.231", 250.0, 500.0, 9.0));
        cs.extend(set("(0.045)", 350.0, 500.0, 9.0));
        cs.extend(set("1,204", 450.0, 500.0, 9.0));
        let ls = page_lines(1, &cs, 612.0, 792.0);
        assert_eq!(ls.len(), 1);
        assert_eq!((ls[0].text.as_str(), ls[0].kind), ("Leverage | 0.231 | (0.045) | 1,204", Kind::Table));
        // Two columns of the body side by side are not a table.
        let mut cs = set("We obtain the returns of all firms from", 72.0, 500.0, 10.0);
        cs.extend(set("the sample ends in 2010 and 2011 with", 320.0, 500.0, 10.0));
        assert!(page_lines(1, &cs, 612.0, 792.0).iter().all(|l| l.kind == Kind::Body));
    }

    #[test]
    fn columns_part_where_the_page_is_empty_down_its_middle() {
        // A wide left column and a narrow right one: the strip between them is not the page's middle.
        let mut cs = Vec::new();
        for i in 0..8 {
            let y = 700.0 - i as f32 * 14.0;
            cs.extend(set(&format!("left line {i} of the wide column"), 50.0, y, 10.0));
            cs.extend(set(&format!("right {i} narrow"), 400.0, y, 10.0));
        }
        let t = line_texts(cs);
        let at = |s: &str| t.iter().position(|x| x == s).unwrap();
        assert!(at("left line 7 of the wide column") < at("right 0 narrow"), "{t:?}");
    }

    /// A page of the body with a sentence running over to the next, and its footnotes.
    fn footnoted() -> Vec<u8> {
        let full = "the text of the paper runs on across the line to its edge here";
        let mut one: Vec<Run> = (0..6).map(|i| (72.0, 700.0 - i as f32 * 14.0, 10.0, false, full)).collect();
        one.push((72.0, 600.0, 10.0, false, "and we obtain the monthly returns of all the firms from the"));
        one.push((72.0, 110.0, 8.0, false, "1 We thank the editor and a referee."));
        one.push((72.0, 100.0, 8.0, false, "2 The data come from the CRSP monthly file and cover"));
        one.push((72.0, 90.0, 8.0, false, "the years 1990 to 2010."));
        let mut two: Vec<Run> = vec![(72.0, 700.0, 10.0, false, "CRSP monthly file. Then a new sentence starts here on page two.")];
        two.extend((0..5).map(|i| (72.0, 686.0 - i as f32 * 14.0, 10.0, false, full)));
        pdf(&[one, two])
    }

    #[test]
    fn footnotes_are_told_and_a_sentence_runs_on_past_them() {
        let p = read_pdf(&footnoted(), 80).unwrap();
        let feet: Vec<&str> = p.lines.iter().filter(|l| l.kind == Kind::Foot).map(|l| l.text.as_str()).collect();
        assert_eq!(feet, vec!["1 We thank the editor and a referee.", "2 The data come from the CRSP monthly file and cover", "the years 1990 to 2010."]);
        let ends: Vec<bool> = p.lines.iter().filter(|l| l.kind == Kind::Foot).map(|l| l.ends).collect();
        assert_eq!(ends, vec![true, false, true], "each footnote ends with its last line");
        let paper = crate::structure::structure(&p);
        let s: Vec<(&str, bool)> = paper.sentences.iter().map(|s| (s.text.as_str(), s.foot)).collect();
        let run_on = s.iter().position(|x| x.0.ends_with("the monthly returns of all the firms from the CRSP monthly file.")).expect("the sentence runs on to page two");
        let foot = s.iter().position(|x| x.0 == "2 The data come from the CRSP monthly file and cover the years 1990 to 2010.").expect("the footnote is whole");
        assert!(!s[run_on].1 && s[foot].1 && run_on < foot, "{s:?}");
        assert!(s.iter().any(|x| x.0.starts_with("Then a new sentence") && !x.1));
    }

    #[test]
    fn in_two_columns_a_footnote_at_the_foot_of_the_left_one_does_not_part_a_sentence() {
        let l = "left column text runs on to the edge";
        let r = "right column text runs on to its edge";
        let mut page: Vec<Run> = Vec::new();
        for i in 0..8 {
            let y = 700.0 - i as f32 * 14.0;
            page.push((72.0, y, 10.0, false, if i == 7 { "and the sample is drawn from the" } else { l }));
            page.push((320.0, y, 10.0, false, if i == 0 { "Compustat annual file. Next one." } else { r }));
        }
        page.push((72.0, 560.0, 8.0, false, "4 See the appendix for the data."));
        let p = read_pdf(&pdf(&[page]), 80).unwrap();
        assert_eq!(p.lines.iter().filter(|l| l.kind == Kind::Foot).count(), 1);
        let paper = crate::structure::structure(&p);
        assert!(paper.sentences.iter().any(|s| s.text.ends_with("and the sample is drawn from the Compustat annual file.") && !s.foot), "{:?}", paper.sentences);
        assert!(paper.sentences.iter().any(|s| s.text == "4 See the appendix for the data." && s.foot));
    }

    #[test]
    fn small_type_without_a_mark_is_not_a_footnote() {
        // An abstract in small type at the foot of the first page.
        let mut one: Vec<Run> = (0..6).map(|i| (72.0, 700.0 - i as f32 * 14.0, 10.0, false, "the body of the page runs across here to its edge")).collect();
        one.push((72.0, 200.0, 8.0, false, "Abstract We study how firms hold cash."));
        one.push((72.0, 190.0, 8.0, false, "Cash rises when credit is tight."));
        let p = read_pdf(&pdf(&[one]), 80).unwrap();
        assert!(p.lines.iter().all(|l| l.kind == Kind::Body));
    }

    #[test]
    fn a_caption_without_a_full_stop_ends_its_paragraph() {
        let full = "the text of the paper runs on across the line to its edge here";
        let mut page: Vec<Run> = (0..4).map(|i| (72.0, 700.0 - i as f32 * 14.0, 10.0, false, full)).collect();
        page.push((72.0, 644.0, 10.0, false, "the text of the paper runs on across the line to its edge, ending."));
        page.push((72.0, 600.0, 10.0, false, "Figure 1: Returns by year"));
        page.push((72.0, 586.0, 10.0, false, "The figure plots returns. It shows a rise across the line here"));
        page.push((72.0, 572.0, 10.0, false, "of returns that are"));
        page.push((72.0, 558.0, 10.0, false, "large and lasting."));
        let p = read_pdf(&pdf(&[page]), 80).unwrap();
        let ends = |t: &str| p.lines.iter().find(|l| l.text == t).unwrap().ends;
        assert!(ends("Figure 1: Returns by year"));
        assert!(!ends("of returns that are"), "a sentence running on in lower case is not parted");
        let paper = crate::structure::structure(&p);
        assert!(paper.sentences.iter().any(|s| s.text == "Figure 1: Returns by year"), "{:?}", paper.sentences);
    }

    #[test]
    fn normalising() {
        assert_eq!(normalise("ﬁrms ﬂow\u{00AD}ing “data” – ok"), "firms flowing \"data\" – ok");
        assert_eq!(normalise("W e m a n u a l l y match"), "Wemanually match");
        assert_eq!(normalise("a b c data"), "a b c data");
    }
}
