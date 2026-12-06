# Measures

## Why

frds began as a Python package of measures for financial research, and the app until now reads a project without offering anything to build with. A researcher starting a project asks what can be made from the data in hand and how exactly it is defined; one in the middle of a project asks whether a variable is built the way the literature builds it. Code for a ratio is quick to write, by hand or by a language model, and easy to get subtly wrong: the wrong lag, a division by zero left as infinity, a duplicate firm-year. A book of definitions that have been checked is worth having because someone chose and verified them.

## What it is (frds Pro)

A reference book, read-only like the rest of frds: it shows code to copy and writes nothing to the project.

- **Measures page** (toolbar). The book by area, with a search over names, fields and authors, and a switch to show only what the project's data can make. Each entry is marked when a dataset of the project has all its fields, and half marked when one lacks some.
- **An entry.** Its definition drawn as a formula; its fields with what each is and, for a chosen file, the file's own name for each; variants in use; the file the code is written for (one of the project's, or none in particular); the code in Stata, SAS, R, Python and SQL with a Copy button; what to take care with; sources; and whether the code was run on real data.
- **A dataset's Measures tab.** The database the file comes from, the measures it can make, each opening in place with its code for this file, and those it lacks columns for.

## Decisions

- **Copy, not build.** frds never writes a file. Building datasets would make it a different product, and lineage would stop being a record of the researcher's own work.
- **Entries are plain files**, one a measure (`pro/measures/entries/*.toml`), put into the plugin when it is built. A newer plugin folder replaces the shipped one, so the book updates without a new frds.
- **One formula, five languages.** A measure that is arithmetic over a table's fields is given as a formula in a small language (`+ - * /`, `lag`, `coalesce`, `log`, `abs`), and its code in every language is written from it. This is what lets the code use the file's own column names, and what makes Stata code trustworthy without Stata to run it. Where the languages differ, the generator settles it: division by zero and the logarithm of zero or less are missing; an earlier period is found by its period, not by counting rows back; numbers are kept in double precision.
- **No comparisons in the language.** Stata treats a missing value as larger than any number, SAS as smaller, the others as unknown. A measure that needs a comparison, a loop or a regression is a recipe, with its code written out by hand in each language.
- **The engine is in the plugin** (TypeScript), not in Rust, so that entries and generators ship together and update together. The app's side is two commands that say which datasets come from which database, from the index, using Literature's catalogue. No dataset is opened.
- **Run on real data.** A harness runs every entry's code in SAS, R, Python and SQL (DuckDB) on real Compustat and CRSP files and compares results row against row. The record of a run carries a mark of the code that was run; the page shows the record only while the code is the same.
- **A dataset serves a measure when it is the measure's table**, as Literature's catalogue recognises it (CRSP's monthly file, not its daily one). A file recognised only by its columns cannot be told monthly from daily.
- **No statistics from licensed data in the book.** An entry may give the bounds its definition leads one to expect; on real data a few values fall outside them (negative amounts), which the page says are worth a look. Typical values (a median, a usual range) are left out until they can come from a published table.
- **Citations are checked** against a catalogue of the journals before they go in; a DOI is given only when confirmed.

## What real data taught

- Compustat's firm and fiscal year do not pick out one record even among the standard records: a firm that changes its fiscal year end has two in one year. The code keeps the later before looking back a year, in every language.
- CRSP's returns carry SAS's special missing values (.B, .C), which are letters to anything that reads an export.
- WRDS's CRSP file names its columns in capitals and Compustat's in lower case: code has to take the file's names.

## What made-up data taught

Real CRSP has no month missing inside a stock's life, so it could not show that looking back by rows is wrong: with a month missing, the row two back is three months back, and the first versions in Python, R and SAS gave a missing value though the month wanted was there. Stata (`L2.`) and SQL (a range window) were right. A second harness runs the code on made-up files with a year and a month missing, and an earlier period is now found by its period in every language. The same harness runs the lines that load a file, which the first never did: a CSV's dates and a firm's code have to be read as what they are.

## Approaches considered

1. **A plugin with its own formula language (chosen).** More to build once; every entry after is a few lines, and the languages cannot drift apart.
2. **Code written by hand in each language for every entry.** Simple, but four or five snippets an entry to keep in step, Stata untestable here, and no way to use the file's column names beyond search and replace.
3. **An engine in Rust beside Literature's**, entries compiled into the app. Fits the other Pro plugins, but an entry could not change without a release.
4. **Build the measure in the app** (run the SQL, save a dataset). Rejected: frds writes nothing to a project.

## Not in this version

- Recognising a project's own variable as a measure, and saying how its definition differs.
- Checking a column's values against the measure (by running the standard definition beside it).
- Typical values.
- Tables beyond Compustat annual and CRSP monthly; measures across two tables (book-to-market with CRSP's market equity).
- Entries in other languages than English.
