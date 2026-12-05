//! frds Pro's Literature: what data the papers in a project's literature
//! folders use, read from their PDFs by rules. A PDF is read into lines with
//! their layout (`text`), its structure found (`structure`), and its
//! findings (`findings`) from a catalogue of databases and patterns
//! (`catalogue`); a dataset is matched to the database it comes from
//! (`datasets`).

pub mod structure;
pub mod text;
