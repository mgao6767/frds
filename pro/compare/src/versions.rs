//! A file's other versions are the files whose names are alike once the
//! words people add to a copy are taken off: `paper_v3_final.docx`,
//! `paper (2).docx`, `paper 2.docx`, `paper_2024-03-01.docx`, `Copy of
//! paper.docx` and `paper_MG.docx` (a coauthor's initials) are all versions of
//! `paper`; `table_1.tex` and `table_2.tex` are not versions of each other.

use std::sync::OnceLock;

use regex::Regex;

/// Words that mark a copy rather than name the file.
const VERSION_WORDS: &[&str] = &[
    "final", "old", "new", "copy", "backup", "bak", "draft", "latest", "orig", "original", "revised", "rev", "edited", "edit", "updated", "update",
    "tracked", "comments", "comment", "current", "prev", "previous", "archive", "archived", "temp", "tmp", "submitted", "submission", "resubmission", "accepted",
];

fn is_version_word(w: &str, original: &str) -> bool {
    let l = w.to_ascii_lowercase();
    // A year or a date run together (2024, 20240301); a short number names a part, as in table_1.
    if VERSION_WORDS.contains(&l.as_str()) || (l.len() >= 4 && l.chars().all(|c| c.is_ascii_digit())) {
        return true;
    }
    // v2, v12, rev3, r4, version2, and dates run together (20240301).
    for p in ["v", "rev", "r", "version", "ver"] {
        if let Some(rest) = l.strip_prefix(p) {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit() || c == '.') {
                return true;
            }
        }
    }
    is_tag(original)
}

/// Two or three capitals: a coauthor's initials (`_MG`), or a part such as a country (`_US`).
fn is_tag(w: &str) -> bool {
    (2..=3).contains(&w.len()) && w.chars().all(|c| c.is_ascii_uppercase())
}

/// How alike two file names are as versions of one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Relation {
    /// The same stem, and one name's capitals tags are all in the other's
    /// (`paper` and `paper_MG_v2`): a version.
    Version,
    /// The same stem but other tags on each (`reg_US` and `reg_UK`, or two
    /// coauthors' copies `paper_MG` and `paper_AB`): perhaps a version.
    Similar,
}

pub fn relation(a: &str, b: &str) -> Option<Relation> {
    let (sa, ta) = parts(a);
    let (sb, tb) = parts(b);
    if sa != sb {
        return None;
    }
    let within = |x: &[String], y: &[String]| x.iter().all(|t| y.contains(t));
    Some(if within(&ta, &tb) || within(&tb, &ta) { Relation::Version } else { Relation::Similar })
}

/// A file name's stem, the same for all its versions.
pub fn stem(name: &str) -> String {
    parts(name).0
}

/// A file name's stem, and the capitals tags taken off it.
fn parts(name: &str) -> (String, Vec<String>) {
    let base = match name.rfind('.') {
        Some(d) if d > 0 => &name[..d],
        _ => name,
    };
    let lower = base.to_ascii_lowercase();
    let base = if lower.starts_with("copy of ") { &base[8..] } else { base };
    // Marks of a copy that hold numbers: dates, version numbers, "(2)", and a number after a space ("paper 2").
    static MARKS: OnceLock<Regex> = OnceLock::new();
    let marks = MARKS.get_or_init(|| {
        Regex::new(r"(?i)\d{4}[-_.]?\d{1,2}[-_.]?\d{1,2}|\d{1,2}[-_.]\d{1,2}[-_.]\d{2,4}|(^|[_\- .])(v|ver|version|rev|r)\s?\d+(\.\d+)*\b|\(\d+\)| \d{1,3}$").unwrap()
    });
    let cleaned = marks.replace_all(base, " ");
    let base = cleaned.as_ref();
    let words: Vec<&str> = base.split(['_', '-', ' ', '.', '(', ')', '[', ']']).filter(|w| !w.is_empty()).collect();
    let tags: Vec<String> = words.iter().skip(1).filter(|w| is_tag(w)).map(|w| w.to_string()).collect();
    let kept: Vec<String> = words.iter().enumerate().filter(|(i, w)| *i == 0 || !is_version_word(w, w)).map(|(_, w)| w.to_ascii_lowercase()).collect();
    // The first word counts as a version word only when others are left.
    let kept: Vec<String> = if kept.len() > 1 && is_version_word(&kept[0], words[0]) { kept[1..].to_vec() } else { kept };
    let s = kept.join("_");
    (if s.is_empty() { lower } else { s }, tags)
}

#[cfg(test)]
mod tests {
    use super::stem;

    #[test]
    fn tags_tell_versions_from_similar_names() {
        use super::{relation, Relation};
        assert_eq!(relation("paper.docx", "paper_MG.docx"), Some(Relation::Version));
        assert_eq!(relation("paper_MG.docx", "paper_MG_v2.docx"), Some(Relation::Version));
        assert_eq!(relation("reg_US.do", "reg_UK.do"), Some(Relation::Similar));
        assert_eq!(relation("paper_MG.docx", "paper_AB.docx"), Some(Relation::Similar));
        assert_eq!(relation("tables.do", "figures.do"), None);
    }

    #[test]
    fn versions_share_a_stem() {
        for n in ["paper 2.docx", "paper_v1.2.docx", "paper_10-03-2024.docx", "paper.docx", "paper_v3_final.docx", "paper (2).docx", "paper_2024-03-01.docx", "paper_old.docx", "paper_MG.docx", "Copy of paper.docx", "paper - Copy.docx", "Paper-v2.1.docx", "old_paper.docx"] {
            assert_eq!(stem(n), "paper", "{n}");
        }
        assert_eq!(stem("clean_data.do"), "clean_data");
        assert_eq!(stem("clean_data_v2.do"), "clean_data");
        assert_ne!(stem("tables.do"), stem("figures.do"));
        assert_ne!(stem("table_1.tex"), stem("table_2.tex"));
        assert_eq!(stem("main.tex"), "main");
    }
}
