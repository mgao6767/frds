# Compare: two versions of a file, side by side (frds Pro)

## Why

Researchers keep versions as copies, not commits: `paper_v3_final.docx`,
`main_old.tex`, `clean_data (2).do`, a `backup/` folder, a coauthor's
emailed copy. Git's diff is no help there, and Word's Compare, latexdiff
and WinMerge each cover one kind of file and live outside frds. Compare
shows what changed between any two versions of a script, a LaTeX source
or a Word document, in frds, as well as those tools do for the wording.

It is a **viewer**: reading what changed is the job. Copying a block back
from the other side, merging, or editing are not.

## Goals

- Any two files of a kind compared: scripts and other text (`.do`, `.ado`,
  `.py`, `.r`, `.sql`, `.jl`, `.sas`, `.m`, `.sh`, `.md`, `.txt`, `.csv`
  under a size limit, `.bib`), `.tex`, `.docx`, and `.ipynb` (as its code,
  as previews show it).
- As good as the established tools on what they show:
  - scripts: as WinMerge / git diff: lines matched, and inside a changed
    line the changed characters or words marked;
  - prose (`.tex`, `.docx`, `.md`): as Word's Compare and latexdiff on
    wording: paragraphs matched, and inside a changed paragraph the changed
    words marked, so a reflowed or rewrapped paragraph is not shown as all
    new; a moved paragraph shown as moved, not deleted and added.
- Word documents read for what is written in them: paragraphs, headings,
  lists, tables (cell by cell), footnotes and endnotes, and bold/italic
  marks. Text already in tracked changes is read as the document now
  reads (insertions kept, deletions dropped), and the page says the file
  has tracked changes.
- Two views: side by side, and one column (deletions red and struck,
  additions green). Next/previous change, a count of changes, unchanged
  stretches folded with a few lines of context, and a toggle to ignore
  whitespace and letter case.
- Picking the pair:
  - **Compare with…** on any file (context menu in the side bar and the
    folder list, and the tab's menu). It lists that file's likely other
    versions first, then lets you pick any file.
  - Likely versions: same kind, names alike once version words and marks
    are taken off (`v2`, `final`, `old`, `copy`, `backup`, `(2)`, dates,
    initials after `_`), found in the same folder, a `backup`/`old`/
    `archive`/`versions` folder beside or above it, or anywhere in the
    project index; newest first. Identical copies (the index's duplicates)
    are said to be identical, not listed as versions to compare.
- Older on the left, newer on the right by modified time, with a swap
  button.
- Fast: two 50-page papers or two 5,000-line scripts compared in well
  under a second; large inputs (over about 5 MB of text) are compared
  with a time limit, falling back to line-level only, and the page says so.

## Non-goals

- How the documents look: fonts, spacing, page layout, images, equations
  as rendered. (A rendered Word view may come later on top of this.)
- PDF comparison. Running TeX or Word. Comparing three or more files.
- Merging, copying a change across, editing either side, or writing
  anything to either file.
- `.doc` (the old binary Word format), `.pptx`, `.xlsx`. Datasets are not
  compared here.

## Anti-goals

- Changing, locking or touching either file in any way (read only; a
  cloud-only file is not downloaded without the usual ask).
- A Word comparison that shows a whole document as changed because of
  internal markup (Word splits text into runs, rsid marks, spell-check
  marks). The text compared is what a reader sees.
- A `.tex` comparison that shows a whole paragraph as changed because it
  was rewrapped.

## Constraints

- Pro: ships with frds and loads only with a Pro licence key, like Data
  check. Source-available under `pro/LICENSE`.
- Rust does the reading and the comparison; TypeScript draws it. No
  outside programs; works the same on Windows, macOS and Linux.
- New Rust dependencies only where a careful one exists: a zip reader
  for `.docx` and an XML reader (`zip`, `quick-xml`). The diff itself may
  use `similar` (Myers / patience, line and word level) or be written
  here; builder's call.
- The plugin host today offers dataset panels and dataset pages only.
  Compare needs a page for a pair of files and a file menu entry, so the
  host gains a new contribution point (a file page and a file command),
  usable by any plugin.

## Approaches

1. **Compare the text, with each format's structure (chosen).** Rust turns
   each file into blocks (lines for code; paragraphs, headings, list items,
   table cells, footnotes for prose), matches blocks, then words within
   changed blocks. Covers wording, code and numbers in every format with
   nothing installed. Does not show formatting or layout changes.
2. **Show each document as it looks, with changes marked** (Word to HTML
   with styles; latexdiff-style PDF). Closer to the page, much more work;
   needs TeX for `.tex`, fails when a marked change breaks compiling, and
   lining up rendered pages is fragile. Not chosen; a Word rendered view
   could later sit on top of 1.
3. **Run Word's Compare and latexdiff.** Needs Word or TeX installed,
   Windows-only for Word, and the result opens outside frds. Dropped.

The user picked 1.

## The design

**Reading (Rust, `pro/compare` or a module of `pro/engine`; builder's call).**
Each file becomes a list of blocks, each with a kind (line, paragraph,
heading level n, list item, table cell at row/column, footnote n, code
cell n) and its text with inline marks (bold, italic) as spans.

- Text and code: lines. Line endings and a trailing newline do not count
  as changes.
- `.tex`: paragraphs, split at blank lines and at sectioning commands
  (`\section`, `\subsection`, `\paragraph`, `\begin`/`\end` of
  environments, `\item`); a paragraph's lines are joined so rewrapping is
  not a change. Comments (`%` to end of line) are kept as text but marked,
  so a "hide comments" toggle can drop them. The source is shown, not
  rendered.
- `.docx`: `word/document.xml`, `footnotes.xml`, `endnotes.xml`. Runs
  joined into the paragraph's text; headings from the paragraph style
  (`Heading n` / `Title` and their outline level); lists from numbering;
  tables as cells in order; `w:ins` text kept and `w:del` text dropped;
  fields shown by their result. The document's main body comes first,
  then footnotes, then endnotes.
- `.ipynb`: code cells, as previews show notebooks.

**Comparing.** Blocks matched first (patience or histogram diff on block
text, so unique paragraphs anchor the match), then changed blocks paired
by similarity (a replaced paragraph that is mostly the same text is a
changed paragraph, not one deleted and one added), then words (prose) or
characters within words (code) inside each pair. A block deleted in one
place and added, nearly the same, elsewhere is marked moved, both ends
linked. Ignoring whitespace and case are options of the comparison.

**What the page is told.** One result: both files' names, times and kinds;
the blocks of each side, aligned into rows (both, left only, right only),
each row's word-level spans (same, deleted, added) and moved links; counts
of changed, added, deleted and moved blocks; notes (tracked changes found,
truncated, timed out to line level).

**The page (TypeScript, `pro/plugins/compare`).** A tab named
`a.docx ↔ b.docx`. Toolbar: side by side / one column, previous / next
change and the count, ignore whitespace, ignore case, hide comments
(`.tex`), swap sides. Rows scroll together; unchanged runs fold to three
lines either side with "show n unchanged". Headings and table cells keep
a light mark of what they are (a heading's size, a cell's row and column)
so a Word comparison reads as a document. Scripts use the app's code
highlighters on both sides.

**Choosing files.** "Compare with…" opens a short picker: likely versions
(as in Goals) with each one's folder and modified time, then a search over
the project's files of the same kind, then "Browse…". A file may be
outside the project.

## Calls made in writing this (check these)

- **Same kind only** (the user's choice): `.tex` with `.tex`, `.docx` with
  `.docx`, a script or text file with another script or text file. The
  picker's search and Browse… offer only files of that family. Comparing
  across prose formats (`.tex` against `.docx`) may come later.

- **Bold/italic only changes are not changes.** The comparison is of the
  text. Marks are drawn on each side, and a word whose marks alone differ
  gets a faint underline, but it is not counted or stepped to.
- **No multi-select in this work.** The side bar and folder list select one
  file today; adding ctrl/shift selection changes the free app. Compare
  opens from "Compare with…" (side bar, folder list, tab menu) only.
  "Select two and Compare" is dropped from Goals for now.
- **Done means these cases pass**, each a synthetic file pair made in the
  tests, with the expected rows written out:
  1. a `.tex` paragraph rewrapped, one word changed: one changed block, one
     word marked;
  2. a paragraph moved (any format): marked moved at both ends, no add or
     delete;
  3. a paragraph mostly rewritten (under the pairing threshold): one
     deleted, one added;
  4. a `.docx` whose text is split into different runs, rsids and
     spell-check marks between versions, same words: no changes;
  5. a `.docx` with tracked insertions and deletions: read as it now
     reads, and the note shown;
  6. a table row inserted and a cell edited in `.docx`: one added row's
     cells, one changed cell;
  7. footnote text changed: one changed footnote block;
  8. a heading renamed: one changed heading;
  9. a script with a line inserted, a line edited (characters marked),
     and line endings changed from CRLF to LF: one added, one changed,
     nothing else;
  10. two 50-page papers compared in under a second (release build).

## Left to the builder

- Whether the comparison lives in `pro/engine` or its own crate.
- `similar` or an own diff; the exact similarity threshold for pairing
  changed blocks and for "moved".
- The host's new contribution point names and shapes.
- Colours and spacing, within the app's existing themes.
- Test files: synthetic only (made in the tests), never the user's.
