//! Two files' blocks compared: blocks matched first (unique ones anchor the
//! match), then changed blocks paired by how alike they are, then words
//! within each pair, and blocks deleted in one place and added nearly the
//! same elsewhere marked as moved.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use similar::{capture_diff_slices_deadline, get_diff_ratio, Algorithm, DiffOp};

use crate::read::{Block, Doc, Family, Kind};

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Options {
    pub ignore_space: bool,
    pub ignore_case: bool,
    /// Leave comments out: LaTeX's, and a Word document's comments.
    pub hide_comments: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Change {
    Same,
    /// The same text with other bold or italic: drawn, not counted.
    Format,
    Changed,
    Deleted,
    Added,
    Moved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SpanKind {
    Same,
    Deleted,
    Added,
}

/// Part of a block's text (byte offsets), the same on both sides or not.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub kind: SpanKind,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Row {
    pub left: Option<usize>,
    pub right: Option<usize>,
    pub change: Change,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub spans_left: Vec<Span>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub spans_right: Vec<Span>,
    /// For a moved block, the row at its other end.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moved: Option<usize>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Counts {
    pub changed: usize,
    pub added: usize,
    pub deleted: usize,
    pub moved: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Compared {
    pub family: Family,
    pub left: Vec<Block>,
    pub right: Vec<Block>,
    pub rows: Vec<Row>,
    pub counts: Counts,
    /// "tracked-left", "tracked-right", "large", "timeout".
    pub notes: Vec<&'static str>,
}

/// Text over this many bytes, on both sides together, is compared by block
/// only. The page is sent only what it draws, so this is about time alone,
/// which the deadline also bounds.
pub const LARGE: usize = 160 * 1024 * 1024;
/// Lines longer than this are not compared word by word.
const LONG_LINE: usize = 2_000;
/// How alike two blocks must be to be one block changed, and to be one block moved.
const PAIR: f32 = 0.5;
const MOVE: f32 = 0.8;
/// How far ahead a deleted block looks for the added block it became.
const WINDOW: usize = 20;
/// How long the whole comparison may take before it stops pairing blocks.
const BUDGET: Duration = Duration::from_secs(3);

/// Words, runs of spaces, and each other character, as byte ranges.
fn tokens(s: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let class = |c: char| if c.is_alphanumeric() || c == '_' { 1 } else if c.is_whitespace() { 2 } else { 3 };
        let k = class(c);
        let mut end = i + c.len_utf8();
        if k != 3 {
            while let Some(&(j, d)) = it.peek() {
                if class(d) != k {
                    break;
                }
                end = j + d.len_utf8();
                it.next();
            }
        }
        out.push((i, end));
    }
    out
}

fn token_key(t: &str, o: &Options) -> String {
    if o.ignore_space && t.chars().all(char::is_whitespace) {
        " ".to_string()
    } else if o.ignore_case {
        t.to_lowercase()
    } else {
        t.to_string()
    }
}

/// A block's text as it is compared.
fn block_key(b: &Block, o: &Options) -> String {
    let mut s = if o.ignore_space { b.text.split_whitespace().collect::<Vec<_>>().join(" ") } else { b.text.clone() };
    if o.ignore_case {
        s = s.to_lowercase();
    }
    s
}

/// The words of a text, for how alike two blocks are.
fn words(s: &str) -> Vec<&str> {
    tokens(s).into_iter().map(|(a, b)| &s[a..b]).filter(|t| !t.trim().is_empty()).collect()
}

/// A text's words as sorted hashes, to tell at once how many two texts share.
fn bag(s: &str) -> Vec<u64> {
    use std::hash::{Hash, Hasher};
    let mut v: Vec<u64> = words(s)
        .into_iter()
        .map(|w| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            w.hash(&mut h);
            h.finish()
        })
        .collect();
    v.sort_unstable();
    v
}

/// The share of words two bags have in common: never below how alike the
/// texts are in order, so a pair under a bar here is under it there too.
fn shared(a: &[u64], b: &[u64]) -> f32 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let (mut i, mut j, mut common) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                common += 1;
                i += 1;
                j += 1;
            }
        }
    }
    2.0 * common as f32 / (a.len() + b.len()) as f32
}

/// How alike two texts are, word by word in order; only worked out when their
/// words alone could reach `bar` (otherwise their share of words, under it).
fn alike_over(a: &str, b: &str, ba: &[u64], bb: &[u64], bar: f32, until: Instant) -> f32 {
    let s = shared(ba, bb);
    if s < bar {
        return s;
    }
    alike(a, b, until)
}

fn alike(a: &str, b: &str, until: Instant) -> f32 {
    let (wa, wb) = (words(a), words(b));
    if wa.is_empty() && wb.is_empty() {
        return 1.0;
    }
    let (la, lb) = (wa.len() as f32, wb.len() as f32);
    if la.min(lb) / la.max(lb) < PAIR / 2.0 {
        return 0.0;
    }
    let ops = capture_diff_slices_deadline(Algorithm::Myers, &wa, &wb, Some(until));
    get_diff_ratio(&ops, wa.len(), wb.len())
}

/// The spans of each side of a pair of texts.
fn spans(a: &str, b: &str, o: &Options, until: Instant) -> (Vec<Span>, Vec<Span>) {
    let (ta, tb) = (tokens(a), tokens(b));
    let ka: Vec<String> = ta.iter().map(|&(s, e)| token_key(&a[s..e], o)).collect();
    let kb: Vec<String> = tb.iter().map(|&(s, e)| token_key(&b[s..e], o)).collect();
    let ops = capture_diff_slices_deadline(Algorithm::Myers, &ka, &kb, Some(until));
    let (mut left, mut right) = (Vec::new(), Vec::new());
    let push = |v: &mut Vec<Span>, toks: &[(usize, usize)], from: usize, len: usize, kind: SpanKind| {
        if len == 0 {
            return;
        }
        let (start, end) = (toks[from].0, toks[from + len - 1].1);
        match v.last_mut() {
            Some(l) if l.kind == kind && l.end == start => l.end = end,
            _ => v.push(Span { start, end, kind }),
        }
    };
    for op in ops {
        match op {
            DiffOp::Equal { old_index, new_index, len } => {
                push(&mut left, &ta, old_index, len, SpanKind::Same);
                push(&mut right, &tb, new_index, len, SpanKind::Same);
            }
            DiffOp::Delete { old_index, old_len, .. } => push(&mut left, &ta, old_index, old_len, SpanKind::Deleted),
            DiffOp::Insert { new_index, new_len, .. } => push(&mut right, &tb, new_index, new_len, SpanKind::Added),
            DiffOp::Replace { old_index, old_len, new_index, new_len } => {
                push(&mut left, &ta, old_index, old_len, SpanKind::Deleted);
                push(&mut right, &tb, new_index, new_len, SpanKind::Added);
            }
        }
    }
    (absorb(left, a), absorb(right, b))
}

/// Spaces alone between two changes join them, so a changed phrase reads as one.
fn absorb(v: Vec<Span>, text: &str) -> Vec<Span> {
    let mut out: Vec<Span> = Vec::with_capacity(v.len());
    for i in 0..v.len() {
        let s = &v[i];
        let between = s.kind == SpanKind::Same
            && text[s.start..s.end].trim().is_empty()
            && i > 0
            && i + 1 < v.len()
            && v[i - 1].kind != SpanKind::Same
            && v[i + 1].kind == v[i - 1].kind;
        let kind = if between { v[i - 1].kind } else { s.kind };
        match out.last_mut() {
            Some(l) if l.kind == kind && l.end == s.start => l.end = s.end,
            _ => out.push(Span { start: s.start, end: s.end, kind }),
        }
    }
    out
}

fn row(left: Option<usize>, right: Option<usize>, change: Change) -> Row {
    Row { left, right, change, spans_left: Vec::new(), spans_right: Vec::new(), moved: None }
}

/// Whether a block is big enough to count as moved: not a brace or a blank line.
fn movable(key: &str, family: Family) -> bool {
    match family {
        Family::Code => key.chars().filter(|c| !c.is_whitespace()).count() >= 20,
        _ => words(key).len() >= 4,
    }
}

pub fn compare(a: &Doc, b: &Doc, family: Family, o: &Options) -> Compared {
    let start = Instant::now();
    let until = start + BUDGET;
    let keep = |d: &Doc| -> Vec<Block> { d.blocks.iter().filter(|x| !(o.hide_comments && matches!(x.kind, Kind::Comment | Kind::Remark { .. }))).cloned().collect() };
    let (left, right) = (keep(a), keep(b));
    let mut notes = Vec::new();
    if a.tracked {
        notes.push("tracked-left");
    }
    if b.tracked {
        notes.push("tracked-right");
    }
    let size: usize = left.iter().chain(&right).map(|x| x.text.len()).sum();
    let large = size > LARGE;
    if large {
        notes.push("large");
    }
    let ka: Vec<String> = left.iter().map(|x| block_key(x, o)).collect();
    let kb: Vec<String> = right.iter().map(|x| block_key(x, o)).collect();
    let ops = capture_diff_slices_deadline(Algorithm::Patience, &ka, &kb, Some(until));
    // Each block's words hashed when it is first paired, not before: most blocks never are.
    let bags_a: Vec<std::cell::OnceCell<Vec<u64>>> = (0..ka.len()).map(|_| std::cell::OnceCell::new()).collect();
    let bags_b: Vec<std::cell::OnceCell<Vec<u64>>> = (0..kb.len()).map(|_| std::cell::OnceCell::new()).collect();
    let bag_a = |i: usize| bags_a[i].get_or_init(|| bag(&ka[i]));
    let bag_b = |j: usize| bags_b[j].get_or_init(|| bag(&kb[j]));

    let mut rows: Vec<Row> = Vec::new();
    let mut timed_out = false;
    for op in ops {
        match op {
            DiffOp::Equal { old_index, new_index, len } => {
                for k in 0..len {
                    let (i, j) = (old_index + k, new_index + k);
                    let change = if left[i].text == right[j].text && left[i].marks != right[j].marks { Change::Format } else { Change::Same };
                    rows.push(row(Some(i), Some(j), change));
                }
            }
            DiffOp::Delete { old_index, old_len, .. } => rows.extend((old_index..old_index + old_len).map(|i| row(Some(i), None, Change::Deleted))),
            DiffOp::Insert { new_index, new_len, .. } => rows.extend((new_index..new_index + new_len).map(|j| row(None, Some(j), Change::Added))),
            DiffOp::Replace { old_index, old_len, new_index, new_len } => {
                // Each deleted block, in order, takes the most alike added block not far ahead.
                let mut j = new_index;
                let end = new_index + new_len;
                for i in old_index..old_index + old_len {
                    let over = Instant::now() > until;
                    timed_out |= over;
                    let best = if large || over {
                        None
                    } else {
                        (j..end.min(j + WINDOW))
                            .filter(|&k| left[i].kind == right[k].kind || (left[i].kind != Kind::Comment && right[k].kind != Kind::Comment))
                            .map(|k| (k, alike_over(&ka[i], &kb[k], bag_a(i), bag_b(k), PAIR, until)))
                            .filter(|&(_, r)| r >= PAIR)
                            .max_by(|x, y| x.1.total_cmp(&y.1).then(y.0.cmp(&x.0)))
                    };
                    match best {
                        Some((k, _)) => {
                            rows.extend((j..k).map(|jj| row(None, Some(jj), Change::Added)));
                            rows.push(row(Some(i), Some(k), Change::Changed));
                            j = k + 1;
                        }
                        None => rows.push(row(Some(i), None, Change::Deleted)),
                    }
                }
                rows.extend((j..end).map(|jj| row(None, Some(jj), Change::Added)));
            }
        }
    }

    // Moved: a deleted block added again elsewhere, the same or nearly.
    if !large {
        let deleted: Vec<usize> = rows.iter().enumerate().filter(|(_, r)| r.change == Change::Deleted).map(|(n, _)| n).collect();
        let mut added: HashMap<&str, Vec<usize>> = HashMap::new();
        let added_rows: Vec<usize> = rows.iter().enumerate().filter(|(_, r)| r.change == Change::Added).map(|(n, _)| n).collect();
        for &n in &added_rows {
            let k = kb[rows[n].right.unwrap()].as_str();
            if movable(k, family) {
                added.entry(k).or_default().push(n);
            }
        }
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        let mut taken = std::collections::HashSet::new();
        for &d in &deleted {
            let k = ka[rows[d].left.unwrap()].as_str();
            if !movable(k, family) {
                continue;
            }
            if let Some(n) = added.get_mut(k).and_then(|v| (!v.is_empty()).then(|| v.remove(0))) {
                taken.insert(n);
                pairs.push((d, n));
            }
        }
        let paired: std::collections::HashSet<usize> = pairs.iter().map(|p| p.0).collect();
        let rest_d: Vec<usize> = deleted.iter().copied().filter(|d| !paired.contains(d) && movable(&ka[rows[*d].left.unwrap()], family)).collect();
        let rest_a: Vec<usize> = added_rows.iter().copied().filter(|n| !taken.contains(n) && movable(&kb[rows[*n].right.unwrap()], family)).collect();
        if rest_d.len() * rest_a.len() <= 40_000 {
            for d in rest_d {
                if Instant::now() > until {
                    timed_out = true;
                    break;
                }
                let i = rows[d].left.unwrap();
                let best = rest_a.iter().filter(|n| !taken.contains(*n)).map(|&n| { let j = rows[n].right.unwrap(); (n, alike_over(&ka[i], &kb[j], bag_a(i), bag_b(j), MOVE, until)) }).filter(|&(_, r)| r >= MOVE).max_by(|x, y| x.1.total_cmp(&y.1));
                if let Some((n, _)) = best {
                    taken.insert(n);
                    pairs.push((d, n));
                }
            }
        }
        for (d, n) in pairs {
            let (i, j) = (rows[d].left.unwrap(), rows[n].right.unwrap());
            if left[i].text != right[j].text {
                let (sl, sr) = spans(&left[i].text, &right[j].text, o, until);
                rows[d].spans_left = sl;
                rows[n].spans_right = sr;
            }
            rows[d].change = Change::Moved;
            rows[d].moved = Some(n);
            rows[n].change = Change::Moved;
            rows[n].moved = Some(d);
        }
    }

    // Words within each changed block.
    for r in rows.iter_mut().filter(|r| r.change == Change::Changed) {
        let (x, y) = (&left[r.left.unwrap()].text, &right[r.right.unwrap()].text);
        if large || (family == Family::Code && x.len().max(y.len()) > LONG_LINE) {
            continue;
        }
        if Instant::now() > until {
            timed_out = true;
            break;
        }
        let (sl, sr) = spans(x, y, o, until);
        r.spans_left = sl;
        r.spans_right = sr;
    }
    if timed_out {
        notes.push("timeout");
    }

    let mut counts = Counts::default();
    for r in &rows {
        match r.change {
            Change::Changed => counts.changed += 1,
            Change::Added => counts.added += 1,
            Change::Deleted => counts.deleted += 1,
            Change::Moved if r.left.is_some() => counts.moved += 1,
            _ => {}
        }
    }
    Compared { family, left, right, rows, counts, notes }
}

/// One item of what the page draws: a row by its number, or a fold of rows `[from, to)`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Item {
    Row { i: usize, row: Row },
    Fold { fold: [usize; 2] },
}

/// What the page is sent: the rows of changes and a few either side, the
/// blocks they show, and folds for the unchanged rows between, so a large
/// file costs the page only what it draws.
#[derive(Debug, Clone, Serialize)]
pub struct View {
    pub family: Family,
    pub items: Vec<Item>,
    pub left: std::collections::BTreeMap<usize, Block>,
    pub right: std::collections::BTreeMap<usize, Block>,
    pub counts: Counts,
    pub notes: Vec<&'static str>,
    /// Rows in all.
    pub rows: usize,
}

fn is_change(r: &Row) -> bool {
    !matches!(r.change, Change::Same | Change::Format)
}

fn view_of(c: &Compared, items: Vec<Item>) -> View {
    let (mut left, mut right) = (std::collections::BTreeMap::new(), std::collections::BTreeMap::new());
    for it in &items {
        if let Item::Row { row, .. } = it {
            if let Some(i) = row.left {
                left.insert(i, c.left[i].clone());
            }
            if let Some(j) = row.right {
                right.insert(j, c.right[j].clone());
            }
        }
    }
    View { family: c.family, items, left, right, counts: c.counts, notes: c.notes.clone(), rows: c.rows.len() }
}

/// The comparison as the page first draws it: unchanged runs folded to
/// `context` rows either side of each change (all of a file folded when
/// nothing changed).
pub fn view(c: &Compared, context: usize) -> View {
    let n = c.rows.len();
    let mut items = Vec::new();
    let mut i = 0;
    while i < n {
        if is_change(&c.rows[i]) {
            items.push(Item::Row { i, row: c.rows[i].clone() });
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !is_change(&c.rows[j]) {
            j += 1;
        }
        let head = if i == 0 { 0 } else { context };
        let tail = if j == n { 0 } else { context };
        if j - i > head + tail + 1 {
            items.extend((i..i + head).map(|k| Item::Row { i: k, row: c.rows[k].clone() }));
            items.push(Item::Fold { fold: [i + head, j - tail] });
            items.extend((j - tail..j).map(|k| Item::Row { i: k, row: c.rows[k].clone() }));
        } else {
            items.extend((i..j).map(|k| Item::Row { i: k, row: c.rows[k].clone() }));
        }
        i = j;
    }
    view_of(c, items)
}

/// Rows `[from, to)` in full, to open a fold.
pub fn view_range(c: &Compared, from: usize, to: usize) -> View {
    let to = to.min(c.rows.len());
    view_of(c, (from.min(to)..to).map(|i| Item::Row { i, row: c.rows[i].clone() }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::{read_code, read_docx, read_tex, tests::docx};

    fn changes(c: &Compared) -> Vec<Change> {
        c.rows.iter().map(|r| r.change).filter(|c| *c != Change::Same).collect()
    }

    fn marked<'a>(c: &'a Compared, spans_of: impl Fn(&Row) -> (&Vec<Span>, Option<&'a Block>)) -> Vec<String> {
        let mut out = Vec::new();
        for r in &c.rows {
            let (sp, b) = spans_of(r);
            if let Some(b) = b {
                out.extend(sp.iter().filter(|s| s.kind != SpanKind::Same).map(|s| b.text[s.start..s.end].to_string()));
            }
        }
        out
    }

    fn deleted_words(c: &Compared) -> Vec<String> {
        marked(c, |r| (&r.spans_left, r.left.map(|i| &c.left[i])))
    }

    fn added_words(c: &Compared) -> Vec<String> {
        marked(c, |r| (&r.spans_right, r.right.map(|j| &c.right[j])))
    }

    const O: Options = Options { ignore_space: false, ignore_case: false, hide_comments: false };

    #[test]
    fn case1_tex_rewrapped_one_word_changed() {
        let a = read_tex("Intro.\n\nWe study the cash\nholdings of firms over time.\n\nEnd.\n");
        let b = read_tex("Intro.\n\nWe study the cash holdings\nof banks over time.\n\nEnd.\n");
        let c = compare(&a, &b, Family::Tex, &O);
        assert_eq!(changes(&c), [Change::Changed]);
        assert_eq!(deleted_words(&c), ["firms"]);
        assert_eq!(added_words(&c), ["banks"]);
        assert_eq!(c.counts, Counts { changed: 1, ..Default::default() });
    }

    #[test]
    fn case2_paragraph_moved() {
        let p1 = "The first paragraph says something about firms.";
        let p2 = "The second paragraph says something about banks.";
        let p3 = "The third paragraph says something about markets.";
        let a = read_tex(&format!("{p1}\n\n{p2}\n\n{p3}\n"));
        let b = read_tex(&format!("{p2}\n\n{p3}\n\n{p1}\n"));
        let c = compare(&a, &b, Family::Tex, &O);
        assert_eq!(changes(&c), [Change::Moved, Change::Moved]);
        assert_eq!(c.counts, Counts { moved: 1, ..Default::default() });
        let ends: Vec<usize> = c.rows.iter().enumerate().filter(|(_, r)| r.change == Change::Moved).map(|(n, _)| n).collect();
        assert_eq!(c.rows[ends[0]].moved, Some(ends[1]));
        assert_eq!(c.rows[ends[1]].moved, Some(ends[0]));
    }

    #[test]
    fn case3_paragraph_rewritten_is_deleted_and_added() {
        let a = read_tex("Keep.\n\nCash holdings rose sharply in the sample period.\n\nKeep too.\n");
        let b = read_tex("Keep.\n\nWe turn now to the leverage results reported below.\n\nKeep too.\n");
        let c = compare(&a, &b, Family::Tex, &O);
        assert_eq!(changes(&c), [Change::Deleted, Change::Added]);
    }

    #[test]
    fn case4_docx_split_runs_same_words_no_changes() {
        let a = docx(r#"<w:p><w:r><w:t>Cash holdings rose.</w:t></w:r></w:p><w:p><w:r><w:t>Second.</w:t></w:r></w:p>"#, None);
        let b = docx(r#"<w:p w:rsidR="1"><w:r><w:t xml:space="preserve">Cash </w:t></w:r><w:proofErr w:type="spellStart"/><w:r w:rsidR="2"><w:t>holdings rose.</w:t></w:r></w:p><w:p><w:r><w:t>Second.</w:t></w:r></w:p>"#, None);
        let c = compare(&read_docx(&a).unwrap(), &read_docx(&b).unwrap(), Family::Docx, &O);
        assert!(changes(&c).is_empty());
    }

    #[test]
    fn case5_docx_tracked_changes_noted() {
        let a = docx(r#"<w:p><w:r><w:t>Firms often save.</w:t></w:r></w:p>"#, None);
        let b = docx(r#"<w:p><w:r><w:t xml:space="preserve">Firms </w:t></w:r><w:del w:id="1"><w:r><w:delText>often </w:delText></w:r></w:del><w:ins w:id="2"><w:r><w:t xml:space="preserve">rarely </w:t></w:r></w:ins><w:r><w:t>save.</w:t></w:r></w:p>"#, None);
        let c = compare(&read_docx(&a).unwrap(), &read_docx(&b).unwrap(), Family::Docx, &O);
        assert_eq!(c.notes, ["tracked-right"]);
        assert_eq!(added_words(&c), ["rarely"]);
    }

    fn cell(t: &str) -> String {
        format!(r#"<w:tc><w:p><w:r><w:t>{t}</w:t></w:r></w:p></w:tc>"#)
    }

    fn table(rows: &[[&str; 2]]) -> String {
        let r: String = rows.iter().map(|r| format!("<w:tr>{}{}</w:tr>", cell(r[0]), cell(r[1]))).collect();
        format!("<w:tbl>{r}</w:tbl>")
    }

    #[test]
    fn case6_docx_table_row_inserted_and_cell_edited() {
        let a = docx(&table(&[["Variable", "Mean"], ["Cash", "0.12"], ["Leverage", "0.31"]]), None);
        let b = docx(&table(&[["Variable", "Mean"], ["Cash", "0.15"], ["Size", "6.20"], ["Leverage", "0.31"]]), None);
        let c = compare(&read_docx(&a).unwrap(), &read_docx(&b).unwrap(), Family::Docx, &O);
        // Cells follow one another; "0.12" became "0.15", and "Size", "6.20" were added.
        assert_eq!(c.counts.added, 2);
        assert_eq!(c.counts.changed + c.counts.deleted, 1);
        let added: Vec<&str> = c.rows.iter().filter(|r| r.change == Change::Added).map(|r| c.right[r.right.unwrap()].text.as_str()).collect();
        assert_eq!(added, ["Size", "6.20"]);
    }

    #[test]
    fn case7_footnote_changed() {
        let body = r#"<w:p><w:r><w:t>Text.</w:t></w:r><w:r><w:footnoteReference w:id="1"/></w:r></w:p>"#;
        let a = docx(body, Some(r#"<w:footnote w:id="1"><w:p><w:r><w:t>Data from WRDS in 2020.</w:t></w:r></w:p></w:footnote>"#));
        let b = docx(body, Some(r#"<w:footnote w:id="1"><w:p><w:r><w:t>Data from WRDS in 2024.</w:t></w:r></w:p></w:footnote>"#));
        let c = compare(&read_docx(&a).unwrap(), &read_docx(&b).unwrap(), Family::Docx, &O);
        assert_eq!(changes(&c), [Change::Changed]);
        assert_eq!(c.right[c.rows.iter().find(|r| r.change == Change::Changed).unwrap().right.unwrap()].kind, Kind::Footnote { n: 1 });
        assert_eq!(added_words(&c), ["2024"]);
    }

    #[test]
    fn case8_heading_renamed() {
        let h = |t: &str| format!(r#"<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>{t}</w:t></w:r></w:p><w:p><w:r><w:t>Body text stays.</w:t></w:r></w:p>"#);
        let c = compare(&read_docx(&docx(&h("Data and Sample"), None)).unwrap(), &read_docx(&docx(&h("Data and Methods"), None)).unwrap(), Family::Docx, &O);
        assert_eq!(changes(&c), [Change::Changed]);
        assert_eq!(c.left[c.rows[0].left.unwrap()].kind, Kind::Heading { level: 1 });
    }

    #[test]
    fn case9_script_line_inserted_edited_and_line_endings() {
        let a = read_code("use data, clear\r\ngen x = 1\r\nreg y x\r\nsave out, replace\r\n");
        let b = read_code("use data, clear\ngen x = 2\ndrop if missing(y)\nreg y x\nsave out, replace\n");
        let c = compare(&a, &b, Family::Code, &O);
        assert_eq!(changes(&c), [Change::Changed, Change::Added]);
        assert_eq!(deleted_words(&c), ["1"]);
        assert_eq!(added_words(&c), ["2"]);
    }

    #[test]
    fn view_folds_unchanged_runs_and_sends_only_their_ends() {
        let a: String = (0..1000).map(|i| format!("line {i}\n")).collect();
        let b = a.replace("line 500\n", "line 500 changed\n");
        let c = compare(&read_code(&a), &read_code(&b), Family::Code, &O);
        let v = view(&c, 3);
        assert_eq!(v.rows, 1000);
        assert_eq!(v.items.iter().filter(|i| matches!(i, Item::Fold { .. })).count(), 2);
        assert!(v.items.contains(&Item::Fold { fold: [0, 497] }));
        assert!(v.items.contains(&Item::Fold { fold: [504, 1000] }));
        assert_eq!(v.left.len(), 7);
        let r = view_range(&c, 0, 497);
        assert_eq!(r.items.len(), 497);
        assert_eq!(r.left.len(), 497);
        // Nothing changed: all of it folded.
        let same = view(&compare(&read_code(&a), &read_code(&a), Family::Code, &O), 3);
        assert_eq!(same.items, [Item::Fold { fold: [0, 1000] }]);
    }

    #[test]
    fn identical_files_have_no_changes() {
        let a = read_code("a\nb\n");
        let c = compare(&a, &a, Family::Code, &O);
        assert!(changes(&c).is_empty());
        assert_eq!(c.counts, Counts::default());
    }

    #[test]
    fn one_side_empty_is_all_added() {
        let c = compare(&read_code(""), &read_code("a\nb\n"), Family::Code, &O);
        assert_eq!(changes(&c), [Change::Added, Change::Added]);
    }

    #[test]
    fn ignore_case_and_space() {
        let a = read_code("gen  X = 1\n");
        let b = read_code("gen x = 1\n");
        assert_eq!(changes(&compare(&a, &b, Family::Code, &O)), [Change::Changed]);
        let o = Options { ignore_space: true, ignore_case: true, hide_comments: false };
        assert!(changes(&compare(&a, &b, Family::Code, &o)).is_empty());
    }

    #[test]
    fn hidden_comments_are_left_out() {
        let a = read_tex("Text.\n% old note\n");
        let b = read_tex("Text.\n% new note\n");
        assert_eq!(changes(&compare(&a, &b, Family::Tex, &O)).len(), 1);
        assert!(changes(&compare(&a, &b, Family::Tex, &Options { hide_comments: true, ..O })).is_empty());
    }

    #[test]
    fn bold_only_is_format_not_counted() {
        let a = docx(r#"<w:p><w:r><w:t>Cash rose.</w:t></w:r></w:p>"#, None);
        let b = docx(r#"<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Cash</w:t></w:r><w:r><w:t xml:space="preserve"> rose.</w:t></w:r></w:p>"#, None);
        let c = compare(&read_docx(&a).unwrap(), &read_docx(&b).unwrap(), Family::Docx, &O);
        assert_eq!(changes(&c), [Change::Format]);
        assert_eq!(c.counts, Counts::default());
    }

    /// Two 50-page papers (about 600 paragraphs of 80 words), a tenth of them edited.
    #[test]
    fn case10_two_long_papers_fast() {
        let para = |n: usize, w: &str| (0..80).map(|k| format!("w{}x{}{}", n % 97, k, if k == 40 { w } else { "" })).collect::<Vec<_>>().join(" ");
        let a: String = (0..600).map(|n| para(n, "") + "\n\n").collect();
        let b: String = (0..600).map(|n| para(n, if n % 10 == 0 { "edit" } else { "" }) + "\n\n").collect();
        let (a, b) = (read_tex(&a), read_tex(&b));
        let t = Instant::now();
        let c = compare(&a, &b, Family::Tex, &O);
        let took = t.elapsed();
        assert_eq!(c.counts.changed, 60);
        assert!(took < Duration::from_secs(if cfg!(debug_assertions) { 5 } else { 1 }), "{took:?}");
    }
}
