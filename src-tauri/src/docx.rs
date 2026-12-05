//! The words of a Word document (.docx), for search: its body, footnotes and
//! endnotes, a line to a paragraph, with tracked changes read as the document
//! now reads (deleted text is left out).

use std::io::Read;
use std::path::Path;

use quick_xml::events::Event;
use quick_xml::Reader;

/// Word documents' extensions (macro-enabled and templates are the same format).
pub const EXTENSIONS: &[&str] = &["docx", "docm", "dotx"];

pub fn is_word(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

/// No part is unpacked past this, so a small file that inflates hugely
/// (a zip bomb) costs no more than a large document.
const MAX_PART: u64 = 64 << 20;

const PARTS: &[&str] = &["word/document.xml", "word/footnotes.xml", "word/endnotes.xml"];

pub fn text(path: &Path) -> Result<String, String> {
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("not a Word document: {e}"))?;
    let mut out = String::new();
    for part in PARTS {
        let Ok(entry) = zip.by_name(part) else {
            if *part == "word/document.xml" {
                return Err("not a Word document: no word/document.xml".into());
            }
            continue;
        };
        let mut xml = Vec::new();
        entry.take(MAX_PART).read_to_end(&mut xml).map_err(|e| e.to_string())?;
        paragraphs(&xml, &mut out);
    }
    Ok(out)
}

/// Append the text of `<w:t>` runs, a line to a paragraph, a tab or break as a space.
fn paragraphs(xml: &[u8], out: &mut String) {
    let mut r = Reader::from_reader(xml);
    let mut buf = Vec::new();
    let mut in_text = false;
    let mut line = String::new();
    loop {
        match r.read_event_into(&mut buf) {
            Ok(Event::Start(e)) if e.local_name().as_ref() == b"t" => in_text = true,
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                b"t" => in_text = false,
                b"p" => {
                    let l = line.trim();
                    if !l.is_empty() {
                        out.push_str(l);
                        out.push('\n');
                    }
                    line.clear();
                }
                _ => {}
            },
            Ok(Event::Empty(e)) if matches!(e.local_name().as_ref(), b"tab" | b"br" | b"cr") => line.push(' '),
            Ok(Event::Text(t)) if in_text => {
                if let Ok(s) = t.decode() {
                    line.push_str(&quick_xml::escape::unescape(&s).map(|c| c.into_owned()).unwrap_or_else(|_| s.into_owned()));
                }
            }
            Ok(Event::GeneralRef(g)) if in_text => {
                if let Ok(name) = g.decode() {
                    let entity = format!("&{name};");
                    if let Ok(c) = quick_xml::escape::unescape(&entity) {
                        line.push_str(&c);
                    }
                }
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    let l = line.trim();
    if !l.is_empty() {
        out.push_str(l);
        out.push('\n');
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;

    const NS: &str = r#"xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main""#;

    pub(crate) fn write_docx(path: &Path, body: &str, footnotes: Option<&str>) {
        let mut z = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        z.start_file("word/document.xml", o).unwrap();
        write!(z, r#"<?xml version="1.0"?><w:document {NS}><w:body>{body}</w:body></w:document>"#).unwrap();
        if let Some(f) = footnotes {
            z.start_file("word/footnotes.xml", o).unwrap();
            write!(z, r#"<?xml version="1.0"?><w:footnotes {NS}>{f}</w:footnotes>"#).unwrap();
        }
        z.finish().unwrap();
    }

    #[test]
    fn reads_paragraphs_footnotes_and_changes_as_they_now_read() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("draft.docx");
        write_docx(
            &p,
            concat!(
                r#"<w:p><w:r><w:t xml:space="preserve">We study how </w:t></w:r><w:r><w:t>firms hold cash</w:t></w:r></w:p>"#,
                r#"<w:p><w:r><w:t>Returns &amp; leverage</w:t><w:tab/><w:t>1980</w:t></w:r></w:p>"#,
                r#"<w:p><w:del><w:r><w:delText>old words</w:delText></w:r></w:del><w:ins><w:r><w:t>new words</w:t></w:r></w:ins></w:p>"#,
                r#"<w:tbl><w:tr><w:tc><w:p><w:r><w:t>beta</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"#,
            ),
            Some(r#"<w:footnote w:id="1"><w:p><w:r><w:t>Compustat annual.</w:t></w:r></w:p></w:footnote>"#),
        );
        assert_eq!(text(&p).unwrap(), "We study how firms hold cash\nReturns & leverage 1980\nnew words\nbeta\nCompustat annual.\n");
    }

    #[test]
    fn a_file_that_is_not_a_word_document_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("notes.docx");
        std::fs::write(&p, b"not a zip").unwrap();
        assert!(text(&p).unwrap_err().starts_with("not a Word document"));
    }
}
