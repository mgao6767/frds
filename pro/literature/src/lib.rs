//! frds Pro's Literature: what data the papers in a project's literature
//! folders use, read from their PDFs by rules. A PDF is read into lines with
//! their layout (`text`), its structure found (`structure`), and its
//! findings (`findings`) from a catalogue of databases and patterns
//! (`catalogue`); a dataset is matched to the database it comes from
//! (`datasets`).

pub mod card;
pub mod catalogue;
pub mod library;
pub mod lookup;
pub mod findings;
pub mod structure;
pub mod text;
pub mod datasets;
pub mod model;
pub mod distil;

pub use findings::{Confidence, DatabaseFinding, Evidence, Findings, Use, Valued, Variable};

/// Pages read at most: a paper's data section is never later.
pub const MOST_PAGES: u32 = 80;
/// Bumped when what is found changes, so papers already read are read again.
pub const VERSION: u32 = 7;

/// What a paper says about its data, from its PDF's bytes.
pub fn analyse(bytes: &[u8]) -> Result<Analysis, String> {
    analyse_pages(text::read_pdf(bytes, MOST_PAGES)?)
}

/// What a paper says about its data, from its text already read.
pub fn analyse_pages(pages: text::Pages) -> Result<Analysis, String> {
    analyse_with_text(pages).map(|(a, _)| a)
}

/// What a paper says, and its text (its sentences, references left out) for searching it.
pub fn analyse_with_text(pages: text::Pages) -> Result<(Analysis, String), String> {
    if pages.scanned {
        return Ok((Analysis { scanned: true, pages: pages.pages, findings: None, card: None }, String::new()));
    }
    let paper = structure::structure(&pages);
    let text = paper.sentences.iter().filter(|s| s.region != structure::Region::References).map(|s| s.text.as_str()).collect::<Vec<_>>().join("\n");
    let card = card::card(&pages, &paper);
    Ok((Analysis { scanned: false, pages: pages.pages, findings: Some(findings::findings(&paper)), card: Some(card) }, text))
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Analysis {
    /// No text layer: nothing found.
    pub scanned: bool,
    pub pages: u32,
    pub findings: Option<Findings>,
    /// The paper's card: its abstract, question, design, instrument, findings and conclusion.
    #[serde(default)]
    pub card: Option<card::Card>,
}

#[cfg(test)]
mod audit;
