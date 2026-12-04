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
    // A coauthor's initials: two or three capitals.
    (2..=3).contains(&original.len()) && original.chars().all(|c| c.is_ascii_uppercase())
}

/// A file name's stem, the same for all its versions.
pub fn stem(name: &str) -> String {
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
    let kept: Vec<String> = words.iter().enumerate().filter(|(i, w)| *i == 0 || !is_version_word(w, w)).map(|(_, w)| w.to_ascii_lowercase()).collect();
    // The first word counts as a version word only when others are left.
    let kept: Vec<String> = if kept.len() > 1 && is_version_word(&kept[0], words[0]) { kept[1..].to_vec() } else { kept };
    let s = kept.join("_");
    if s.is_empty() {
        lower
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::stem;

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
