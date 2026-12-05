//! frds Pro's Literature: what data the papers in a project's literature
//! folders use, read from their PDFs by rules. A PDF is read into lines with
//! their layout (`text`), its structure found (`structure`), and its
//! findings (`findings`) from a catalogue of databases and patterns
//! (`catalogue`); a dataset is matched to the database it comes from
//! (`datasets`).

pub mod catalogue;
pub mod findings;
pub mod structure;
pub mod text;
pub mod datasets;
pub mod model;

pub use findings::{Confidence, DatabaseFinding, Evidence, Findings, Period, Use, Valued, Variable};
pub use text::bind;

/// Pages read at most: a paper's data section is never later.
pub const MOST_PAGES: u32 = 80;
/// Bumped when what is found changes, so papers already read are read again.
pub const VERSION: u32 = 4;

/// What a paper says about its data, from its PDF's bytes.
pub fn analyse(pdfium: &pdfium_render::prelude::Pdfium, bytes: &[u8]) -> Result<Analysis, String> {
    analyse_pages(text::read_pdf(pdfium, bytes, MOST_PAGES)?)
}

/// What a paper says about its data, from its text already read.
pub fn analyse_pages(pages: text::Pages) -> Result<Analysis, String> {
    if pages.scanned {
        return Ok(Analysis { scanned: true, pages: pages.pages, findings: None });
    }
    let paper = structure::structure(&pages);
    Ok(Analysis { scanned: false, pages: pages.pages, findings: Some(findings::findings(&paper)) })
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Analysis {
    /// No text layer: nothing found.
    pub scanned: bool,
    pub pages: u32,
    pub findings: Option<Findings>,
}

#[cfg(test)]
mod audit;
