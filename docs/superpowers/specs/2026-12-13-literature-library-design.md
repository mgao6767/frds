# Literature library (frds Pro)

## Why

Literature today reads the PDFs in the open project's literature folders and
says what data each uses. Researchers keep one body of literature across
projects and want it to be a library: every paper once, searchable, with
lists, tags and notes, a card per paper (summary, data, method, instrument,
findings), and records for papers they have no PDF of. phds.io does this on
the web for a curated corpus; frds does it on this computer for the papers
the user already has. Nothing is hosted or prebuilt; frds never fetches or
sends a PDF.

What no other tool does, and frds already can: link a paper to the data and
code on the user's computer (the database a dataset comes from and the
papers that use it).

## Goals

- One library across projects: every literature folder of every project,
  plus records imported from BibTeX or found by lookup. The open project is a
  filter, not a boundary.
- A paper is a record; PDFs are copies of it. Moving or renaming a PDF keeps
  its notes, lists and card.
- Fast search on this computer (Tantivy): words, phrases, `author:`,
  `title:`, `year:2010-2020`, `doi:`, `tag:`, `list:`, `db:` (a database it
  uses), `design:` (DiD, IV …), with facets and highlighted matches. Full text
  of the PDFs is searched too.
- Lists (ordered, a note per paper), tags, and a Markdown note per paper.
- Lookups, when the user asks: phds.io, Crossref and, with the user's own
  key, OpenAlex, for a DOI, the published details and the abstract. What is
  sent is shown first. The user's own contact email goes to Crossref only if
  they enter one.
- A card per paper built from the paper by rules, each value with its
  sentence and page: the abstract; the question; data (today's findings);
  the design (DiD, IV, RDD, event study, synthetic control, matching, panel
  fixed effects) with the sentence that says so; the instrument; findings;
  the conclusion's opening.
- Search by meaning: a small embedding model run with llama.cpp on this
  computer, over abstracts and card sentences, mixed with word search.
- Export: a list as BibTeX, and the library as Markdown notes (one per paper
  and one per list, database and design) into a new folder the user picks.

## Non-goals and anti-goals

- No PDF fetching, ever (no Unpaywall, no shadow libraries).
- Nothing sent anywhere without the user asking, and never the PDF's text.
  A hosted model stays the user's choice, as today.
- No Semantic Scholar (non-commercial data, unshareable key).
- Model-written fields only after a measured sample says they help (stage 2
  measured worse than rules on Match; Literature's own audit decides).
- The library never writes into a project; exports are new files only.

## Decisions

**Truth and derived.** Records, copies, lists, tags, notes and the user's
edits are the user's work: `papers.sqlite` in the app's data folder (roaming),
additive migrations only. The search index (`literature-index/`, Tantivy),
lookup cache and embeddings are derived: the local data folder, rebuilt
from the records when their schema changes. Literature's findings stay keyed
by path as today (`literature.sqlite`); a copy row links a path to its paper.

**Identity.** A copy is a PDF's path with its size and time. Its paper is
found in order: a DOI read from the PDF's own metadata or first page (kept
as unverified until a lookup confirms it), the file's SHA-256 (not for
cloud-only files, which frds does not download), then title and year. Two
copies with one DOI or one hash are one paper; a moved file (same hash) keeps
its paper. The user can merge two papers and split a copy off.

**Placement.** Pure logic (keys, query rewriting, BibTeX, cards, lookups'
parsing and agreement) in `pro/literature`; the app's side (stores, Tantivy,
HTTP with `ureq`, commands `pro_library_*`, each checking the licence) in
`src-tauri/src/literature/`; the page in the Literature plugin with its own
words in English and Chinese. Tantivy's folder is created through `own` and
opened on first use, never at start.

**Lookups.** Per paper or for papers picked, in a queue that resumes; one
request a second. A title hit is taken only when title, year and first
author agree; otherwise it is offered to confirm. A lookup never overwrites
what the user typed. Misses are kept so they are not asked again.

**phds code.** The user's own MIT crates on phds's Rust branch are copied in
where they fit (normalising names and DOIs, Crossref and OpenAlex records,
BibTeX through hayagriva), with `ureq` for HTTP.

## The page

Literature's page gains a Library view beside Papers and Grid: a search box
over the library, facets (year, journal, database, design, tag, list,
with or without a PDF), the results with matches marked, and a paper's
detail: its record (editable), its copies, its card with each sentence's
page (a click shows it in the PDF), tags, lists and note. The project filter
switches between this project's papers and all.

## Slices

1. Records, identity, library-wide papers, Tantivy search, BibTeX import.
2. Lists, tags, notes; BibTeX and Markdown export.
3. Lookups.
4. Cards by rules.
5. Search by meaning.
6. Model-written fields: only after a measured sample.

Tests use made-up records and papers and no network.
