# Match: a matching engine for firms

Status: decided, being built. December 2026. The engine's first version is in `crates/match`, with its bench in `crates/match/bench`.

## Decided with the owner

- **A feature of frds, and free.** Match is part of frds Lite, under the MIT licence. There is no separate command-line tool, no Python or Stata package, no second release. The engine is its own crate inside the repository so it can be tested alone; its only front end is frds.
- **Firms first.** People are out of scope for now.
- **Output is saved through frds's save dialog.** That is the agreed exception to frds writing nothing.
- **The firm as it appears in the files** is what gets matched. Group level only when the user supplies something that reveals ownership.
- **Nothing is assumed to be available.** The minimum is two files. No vendor data, no reference database, no download.
- **Column-role detection moves out of Pro into core**, free, so Match can use it.
- **A link table given as a helper is strong evidence, not truth.** It can be outvoted, and conflicts are flagged.
- **Agents reach Match over MCP in free frds.**
- **Match goes ahead.** The owner decided it is built whatever Phase 0 shows; the bench measures it and shows where to improve. The mark to beat stays: recall at 95% precision at least 5 points above both Jaro-Winkler on cleaned names and Splink.

## Why

Two datasets about firms rarely share an identifier. Patents name an assignee, a news feed names a company, a hand-collected list has what the source printed, and the researcher needs the other file's identifier.

What people do today: clean names with rules copied from an old do-file, run a string distance, keep pairs above a threshold someone chose, and have a research assistant read the rest. It takes weeks, cannot be rerun, and the paper rarely says how many links are wrong.

Names alone are also the wrong evidence. "First National Bank" exists in a hundred towns. Two similar names in different countries, industries or size classes are probably different firms. The data to say so is usually in the other columns, or in another file the researcher already has, unused because it is awkward: revenue in thousands on one side and millions on the other, SIC against NAICS, a link table keyed on a third identifier.

Wrong links are not harmless. The work on linked historical samples (Bailey, Cole, Henderson and Massey; Abramitzky, Boustan and co-authors) shows false matches correlate with sample characteristics and move estimates. A link table should come with an error rate.

## Verdict in short

- **Build the core, do not wrap Splink.** Splink is Python, and frds cannot ship a Python runtime. Its statistical model (Fellegi-Sunter, weights by EM) is small and well understood: a few hundred lines over DuckDB, which frds already bundles.
- **Differentiate on the domain, not the statistics**: firm names, firm attributes with units and years, helper files explored and put to use, an error rate for the paper, and a recipe that reruns. Output is plain files that Stata, SAS, R and Python all read.
- **Prove it before building it all.** Phase 0 is a bench against the baselines. If the pass mark above is not met, we stop or shrink.

## What the user gives

Three tiers. Each is optional beyond the first, and each adds evidence.

1. **Two files.** Each has a name column. That is enough.
2. **Extra columns in either file**: identifiers, place, industry, size, dates, anything. Used when they help.
3. **Helper files**: anything else the user thinks might help. A link table, a list of former names, an ownership table, an industry crosswalk, a third file sharing identifiers with both sides, a list of known matches. The engine works out what each is and how to use it.

A CRSP names file, a Compustat extract or a registry download are examples of what a user might bring. The engine knows none of them.

## Goals

1. Link two tables of firms (also banks, funds, institutions) without a shared identifier.
2. Generic: any two tables. No vendor schema in the engine.
3. Extra columns are optional evidence. Agreement raises the score, disagreement lowers it, missing does neither. How much each counts is learned from the data.
4. Helper files are explored, classified and used, with a report of what was found and how each was used.
5. Corresponding columns, their units, and each helper's role are detected, shown, and open to override.
6. Every score is explained, field by field, in words.
7. A score means something: a probability, checked against labels when there are any, with an estimated false match rate.
8. Uncertain pairs go to a review queue. Decisions are kept and improve the model.
9. One recipe file reruns the whole match and gives the same links.
10. Reads every format frds reads.
11. 1M × 1M names on a laptop in minutes.
12. Deterministic. No model needed for any of the above.

## Non-goals (for now)

- People (inventors, directors, executives).
- Guessing ownership. See Firm or group.
- Renames with no shared letters (Facebook to Meta). Strings cannot find these. A former-names helper can.
- Looking anything up on the internet. Bundled reference data beyond small rule files.
- Spark, clusters, hundreds of millions of rows. Use Splink.
- Deduplicating one file. Same machinery; it comes after linking two.
- User scripting or plugins inside the engine.
- A command-line tool or packages for other languages. A headless runner could come later; it is not planned.

## Anti-goals

- A link nobody can explain.
- A probability that is not one: a "0.97" that is right 80% of the time.
- A helper file trusted blindly, or used in a way the report does not state.
- A match that depends on clicks nobody recorded.
- Quietly dropping or merging rows to make links one-to-one.
- Anything sent off the machine without the user turning it on.
- A sample that cannot be reproduced with free frds and the saved files.

## The landscape

| Tool | Good at | Falls short here |
|---|---|---|
| **Splink** (Python, MIT) | Fellegi-Sunter with EM, fast on DuckDB, scales on Spark, good charts, large community, people data | Its docs say it is not designed for a single free-text column such as a company name. Term frequency works on whole values, and firm names rarely repeat whole. The user writes every comparison and blocking rule in Python. No firm knowledge, no units, no helper files, no review loop. Not reachable from Stata or SAS. |
| **dedupe** (Python) | Active learning from labels | Slow and memory hungry near a million rows; generic. |
| **recordlinkage** (Python), **reclin2** (R) | Toolkits to assemble a pipeline | Assembly required; no domain knowledge. |
| **fastLink** (R, GPL) | Fellegi-Sunter with a principled treatment of missing data | Built for people and voter files; R only. |
| **fedmatch** (R, Federal Reserve) | Closest in spirit: name cleaning for firms, tiers, scoring on several variables | Weights set by hand or by a regression on labels, scores every pair so it does not scale, R only. |
| **Zingg** (Spark, AGPL) | Active learning at scale | Needs Spark; licence. |
| **Stata `reclink2`, `matchit`, `strgroup`** | Where the audience lives | Hand-set weights, name only or nearly, a similarity not a probability, slow. |
| **Vendor link tables** | Ready links between a vendor's own datasets | Only those pairs, and only for subscribers. |
| **OpenRefine** | Interactive reconciliation | By hand, against a service, not a rerunnable batch. |
| **Published practice** (patent-to-firm matches, census bridges) | Shows what works: careful name standardisation, name histories, extra identifiers such as address and industry | Each is a one-off pipeline. The lessons are in no tool. |

**Where Splink wins and will keep winning:** maturity, validation by statistical agencies, people records, very large jobs, and a Python user who wants full control. We say so.

**What nobody does**, and so what we build:

1. Firm names understood as parts.
2. Firm attributes as evidence, with units, scale and year handled.
3. Mapping detected from the data itself.
4. **Helper files explored and used.** Every other tool takes two tables and stops.
5. Declared cardinality, enforced openly.
6. An error rate and a methods paragraph for the paper.
7. A recipe and a decisions file that rerun exactly, in a free tool.

## The model

### Entities

Each side is a table of entities with one or more name variants. A firm-year panel is collapsed first: one row per distinct (entity, name), with the first and last date seen. With no entity key, each distinct name with its attributes is an entity.

### Names

A name is read into parts, by rules and small rule files that ship inside the tool:

- **Distinctive words**: what is left ("Pacific", "Gas", "Electric").
- **Legal form**: Inc, Ltd, LLC, PLC, AG, GmbH, SA, NV, KK, Pty and so on, by jurisdiction.
- **Descriptors**: Holdings, Group, International, Industries, Bancorp, Trust.
- **Geography**: "of Delaware", "(UK)", "America".
- **Noise**: The, of, &/and, punctuation, case, accents, "formerly", "d/b/a".

Also: abbreviations (Intl, Mfg, Natl), initials joined ("J.P. Morgan", "JPMorgan"), words run together ("Wal Mart", "Walmart"), acronyms against initials ("IBM"), and transliteration to Latin letters.

Comparison is by words weighted by rarity, where rarity is counted in the two files themselves. Each word on one side is aligned to its best partner on the other (same, known abbreviation, small typo). A rare word matched counts for much; a common one ("National", "Services") for little; **a rare word left unmatched counts against**. That separates "Pacific Gas & Electric" from "Pacific Gas Transmission", which string distance scores as close.

The name gives three separate pieces of evidence, each explained on its own:

1. Distinctive words: exact, all aligned, mostly aligned, partly, not.
2. Legal form: same, compatible, in conflict, absent.
3. Descriptors and geography: same, one side has extra, in conflict.

### Firm or group

The engine cannot tell from names that two records belong to one group. "Alphabet Inc" and "Google LLC" share no word. "Tata Steel" and "Tata Motors" share one and are different firms. Ownership is a fact about the world, not about spelling.

So the default is the firm as written. "Acme Holdings" and "Acme Manufacturing (UK) Ltd" are two records; the differing words count mildly against their being the same.

Group level happens only when the user supplies ownership: a helper file with child and parent columns, or a parent column in one of the two files. Then the engine rolls each firm up to its top parent and can link at that level (see Helper files). Without it, the tool does not pretend.

### Other columns

Each mapped pair of columns is one comparison with a few levels. Missing on either side is always neutral.

| Kind | Levels | Care taken |
|---|---|---|
| **Identifier** | same, different | Recognised by shape and check digit where one exists (CUSIP, ISIN, LEI and the like); compared at the length both sides have; any shared code column works |
| **Size** | within 10%, within 2×, within 10×, beyond | Compared as a ratio after the unit offset between the files is removed (see Mapping); tolerance widens with the gap in years |
| **Industry** | same fine code, same broad group, different | Compared at the finest level both sides have; across schemes only with a crosswalk helper |
| **Place** | same city or postcode, same state, same country, different | Country and state names to codes; compared at the finest level both have |
| **Date** | same year, within a few, far | |
| **Other** | exact, or a text similarity | Any column the user maps |

Rare agreement counts more: the same four-digit industry code or small town says more than "California".

### Weights

Fellegi-Sunter. For each level of each comparison, `m` is how often true matches show it and `u` how often non-matches do. The weight is log2(m/u), in bits. A pair's score is the prior plus the sum of its weights.

- `u` from random pairs. `m` by EM over candidate pairs. No labels needed.
- This is what makes extra columns safely optional. If sizes often disagree among true matches (different years, consolidated against parent-only), EM learns a small penalty. If country almost never disagrees, a mismatch costs a lot. The user sets no weights, though the recipe can pin one.
- **Labels, when there are any**, enter EM as pairs of known class. They come from a shared identifier, a known-matches helper, or review.

Considered and not chosen for now: a boosted-tree classifier on the same features. It needs labels to start and its scores do not explain themselves. Fellegi-Sunter weights add up, and the sum is the explanation.

### Calibration

Fellegi-Sunter assumes the comparisons are independent given match status. They are not quite (a name can contain its city), so raw probabilities run overconfident. We say so and correct it:

- With labels, a monotone map (isotonic regression) from score to observed match rate, on labels held back from training.
- The output states which it is: *calibrated on 412 labels* or *not calibrated*.
- With two bare files and no review, the honest answer is *not calibrated*, and the tool says how many reviewed pairs would fix that.
- Only labels drawn at random within score bands feed error estimates. Labels chosen because they were uncertain train the model but would bias an error rate.

### Candidates

Never all pairs. Generators, their union scored:

1. **Shared rare word.** Each name keeps its few rarest distinctive words; pairs sharing one are candidates. Words in too many names are skipped unless combined with country or state.
2. **Character n-grams**, top few per name by weighted overlap, for typos and run-together words.
3. **Shared identifier**, when mapped.
4. **Helper files**: pairs a link table names, and names an alias list adds.

A cap of about 50 candidates a record keeps a 1M × 1M job near 50 million scored pairs. Where labels exist, the run reports how many true matches the candidates missed.

### Cardinality

The recipe says one-to-one, many-to-one or many-to-many. Many-to-one is usual (many messy names, one reference firm). One-to-one is solved as an assignment within each connected group of candidates. Each link carries its **margin**: how far ahead of the runner-up it was. A small margin sends the pair to review instead of quietly picking one.

### Time

When both sides have dates, a name is valid in a window and a link holds for the overlap, written as `link_from` and `link_to`. An event (a deal on a day, a patent in a year) is matched to the name in force then, with a mild penalty just outside the window because old names linger. Phase 3.

## Mapping, detected

Three sources of evidence, combined, then shown for confirmation:

1. **Column names**: a dictionary of common names and their variants (`company`, `firm_name`, `conm`, `sic`, `naics`, `state`, `zip`, `assets`, `sales`, `emp`, `year` and many more).
2. **Values**: shapes and checks. A code whose check digit verifies; four digits in an industry code's ranges; two-letter codes that are all states; long strings ending in "Inc" are names.
3. **Anchor pairs.** Names that match exactly and uniquely after cleaning are almost surely the same firm. Among them, which column of A agrees with which column of B far more often than among random pairs? Those correspond, whatever they are called. This needs nothing but the two files.

Anchors also give **units**. For two size columns, the median ratio across anchors is the offset. Near 1,000 or 1,000,000 it is reported as "thousands against millions". Otherwise (a currency, a different concept) the measured offset is used and shown. With too few anchors the user is asked.

Every proposed pair is listed with its kind, sample values side by side, the agreement rate among anchors, and the unit finding. Every line can be changed, removed or added. The confirmed mapping is written into the recipe; a rerun never detects again.

## Helper files

The user hands over any number of extra files with no explanation. The engine explores each, decides what it is, proposes how to use it, and reports. All by counting; no model.

### Step 1: how does it connect?

For every column of the helper against every column of A, B and the other helpers: what share of its distinct values appear there (after trimming, case folding, and stripping leading zeros; names after name cleaning)? High containment is a join. The result is a small graph: which helper columns reach which side, through which column, at what rate.

### Step 2: what is it?

Decided from the joins and the helper's shape (which columns are unique, one-to-one or many-to-many, name-like, dates, a yes/no column):

| Role | How it is recognised | How it is used |
|---|---|---|
| **Link table** | One column joins A, another joins B. Also a third file sharing an identifier with each side, and two helpers that chain (A to H1 to H2 to B, at most two hops) | Its pairs become candidates, and being linked by it is one more comparison, usually a heavy one. Not truth: see Step 3. |
| **Known matches** | As a link table with a yes/no column, or a link table the user marks as truth | Labels, negatives included. Part trains, part is held back to calibrate. |
| **Alias list** | A column joins one side's key or name; another is name-like; several names per firm; perhaps dates | Extra name variants for that firm, each generating candidates and compared. The explanation says which alias matched. |
| **Attribute lookup** | Joins one side by a key that is unique in the helper (or unique by key and date); carries other columns | Its columns are added to that side and go through Mapping like any other |
| **Hierarchy** | Two columns that both join the same side's key (child, parent), forming a tree | Each firm gets its top parent. Enables group level: a link to any member counts for the group, cardinality applies to groups, and the output carries both the firm and the group ids. |
| **Code crosswalk** | Two columns, each joining a category column on a different side (say an industry code of A and of B), neither a key | Translates one side's codes for the comparison. A code that maps to one counterpart agrees strongly; one that maps to many, weakly. |
| **Not understood** | No usable join | Reported and left out |

### Step 3: strong evidence, not truth

A link table made by someone's fuzzy match carries that match's errors, and the engine cannot know who made it. So:

- **Default `evidence`.** "Linked by the helper" is a comparison like any other. Its weight is learned: a table that agrees with the names and attributes earns a heavy weight (often worth more than the name), a sloppy one earns less.
- **It can be outvoted.** A given link whose names are unrelated and whose attributes conflict scores low despite the helper. It is not dropped silently: it is marked `conflict`, listed in the report, and put at the top of the review queue.
- **The user can change the trust**: `truth` (its links are accepted and used as labels) or `candidates` (it only proposes pairs).
- Join rates, duplicates, cycles in a hierarchy, date gaps: all counted and shown.

### Step 4: report, and override

```
links_2019.dta        link table, strong evidence (+11.4 bits)
  joins A.cusip8 (88% of A) and B.gvkey (94% of B); many-to-one; dated
  14,210 pairs: 13,912 upheld, 298 in conflict with name and place (listed, in review)
former_names.csv      alias list for B
  joins B.gvkey (61% of B); 1.8 names a firm
  added 9,300 name variants; 1,120 links found only through an alias
owners.xlsx           hierarchy for A
  child and parent both join A.firm_id; 3 cycles ignored (listed)
  group level available: 48,000 firms in 31,500 groups
notes.csv             not understood: no column joins either side
```

Every line is a recipe entry the user can change: the role, the join columns, the trust, or drop the helper. Ambiguous cases (an alias list or an attribute lookup?) are asked, not guessed. As with mapping, the confirmed roles are written to the recipe and a rerun does not detect again.

The report also says what each helper bought: links only it produced, labels it supplied, and the change in estimated precision and recall with it against without.

## Extensible, within limits

Three registries inside the engine, each a short list with one interface:

- **Field kinds and comparisons**: name, identifier, ratio, difference, code by digits, code by crosswalk, place, date, exact, text. A new one is one file: how to read a value, and which level a pair falls in.
- **Helper roles**: the table above. A new one is a recogniser and a use.
- **Candidate generators**.

The recipe names them, so any column can take any comparison with its own level cut-offs:

```toml
[[field]]
a = "emp"; b = "employees"; compare = "ratio"; levels = [1.1, 2, 10]

[[helper]]
file = "owners.xlsx"; role = "hierarchy"; child = "sub_id"; parent = "parent_id"; side = "a"
```

No scripting and no plugins loaded at run time. New kinds arrive with new versions, and the recipe records the version.

## Explaining a score

For any pair, a short table in bits and in words:

```
Pacific Gas & Electric Co     PACIFIC GAS TRANSMISSION CO
distinctive words   2 of 3 match; "electric" and "transmission" unmatched   -6.1
legal form          Co and Co                                               +0.3
state               CA and OR                                               -2.4
industry            4931 and 4922, same two digits                          +1.1
assets              differ 14×                                              -1.8
prior                                                                       -9.0
total               -17.9 bits, probability under 0.001
```

The same breakdown is in the output file as one column per comparison, readable in any package.

## Review

- A queue ordered by what is most worth a person's time: probability near a half, small margins, and firms with many rows riding on the link.
- Mixed in, pairs drawn at random within score bands, which feed the error estimate.
- Each card: both records side by side, the explanation, the runner-up. Keys for same, different, not sure, and *related* (same group, different firm).
- After each batch the weights and calibration update and the queue reorders. Simple uncertainty sampling, no more.
- Decisions go to a plain file. A decision always wins over the model on rerun.
- A stopping rule is shown: "estimated precision 0.97 ± 0.02 at this threshold; 140 pairs left in the uncertain band".

A language model as a second reader comes last (Phase 4), by Literature's rules: a local model of at most 5 GB, or the user's own key. It suggests labels with a reason; suggestions never count as a person's decision. With a hosted model the two records of each pair leave the machine, and the setting says that a data vendor's licence may forbid this.

## Output and the recipe

Saved through frds's save dialog, to a folder the user picks:

- **`links`** as CSV and Parquet (`.dta` later): `id_a`, `id_b`, `probability`, `score_bits`, `margin`, `status` (`auto`, `decided`, `review`, `conflict`), `group_a`, `group_b` when a hierarchy was given, `link_from`, `link_to`, one weight column per comparison.
- **`match.toml`**, the recipe: every input with its size and content hash, entity keys, the confirmed mapping with units, each helper with its role and trust, cardinality, thresholds, the fitted weights, frds's version.
- **`decisions.csv`**: every review decision.
- **`report.md`**: the mapping found, the helper report, the summary, and a **methods paragraph** for the paper (what was matched on, links at what threshold, estimated false match rate, how many reviewed by hand). Also a **who matched table** (matched against unmatched by size, industry and place, since a linked sample is a selected one).

**Rerun.** Opening `match.toml` in frds and choosing *Run again* reproduces `links` exactly, with `decisions.csv` beside it applied. Fitted weights are stored, so nothing is re-estimated unless the user asks to refit. If an input changed, frds says so and reports which links changed.

**Replication.** A referee installs free frds, opens the recipe and runs it; an agent can do the same over MCP. frds has no headless or command-line run today (Blueprint also works only while frds is open), so rerun needs the app. The links file itself is plain data, and the methods paragraph says how it was made, so a package can also ship the links as an input.

## Reading files

Match reads whatever frds opens, through frds's own loading: CSV and TSV (also gzip and zstd), JSON and Parquet through DuckDB, and Stata, SAS, SPSS, Excel, Feather and R files through the readers in `src-tauri/src/meta/`. The engine never opens a file itself. frds hands it tables in DuckDB, so there is nothing to lift or duplicate.

## Scale

Targets, to be measured, on an 8-core laptop with 16 GB:

- 100k × 100k: under 1 minute.
- 1M × 1M: under 10 minutes, memory under 4 GB.

How:

- Name parsing in Rust on all cores, once per distinct name.
- Tokens and n-grams as DuckDB tables; candidate generation and helper joins are joins, which DuckDB spills to disk when needed.
- Candidates streamed back in batches; comparisons in Rust on all cores.
- EM runs on counts of comparison patterns (thousands of rows), not on pairs.
- Review never rescores everything: new weights are applied to the stored patterns.
- Helper exploration samples distinct values, so a large helper costs seconds.

## Where it lives

- **The engine**: an internal crate in the repository (MIT, not published), with no dependency on Tauri or the app. It takes DuckDB tables and a recipe, and returns links, explanations and reports. This is for testing and clean edges, not for release.
- **The app's side**: a module in `src-tauri/src/` that loads the files, runs the engine in the background on all processors, keeps work in progress in frds's data folder, and offers the commands and MCP tools.
- **The page**: part of frds Lite.

### Column roles move to core

Data check already works out what each column is (identifier, time, category, measurement), whether a file is a panel, and which columns pick out a row, in `pro/engine/src/plan.rs`. Mapping and helper exploration need exactly this. (`src-tauri/src/roles.rs` is about what a *file* is for, not its columns.)

Decided: that detection moves out of `pro/` into a core crate under the MIT licence. It is the first task of Phase 1.

- What moves: the column and value types, `roles`, `shape_of`, `plan_of` and their helpers.
- What stays in Pro: everything that makes Data check a product. Its checks, rules, examination and streaming (`pro/engine/src/checks`, `rules.rs`, `examine.rs`, `context.rs`, `stream.rs`) and the app's side (`src-tauri/src/pro.rs`) then depend on the core detector.
- Data check's results must not change. Its own tests are the proof.

## In frds

- **Start**: *Match with…* in a dataset's menu, or Match on the toolbar with two pickers (as Compare has), and a place to drop helper files.
- **Step 1, Inputs**: the detected mapping and the helper report, to confirm.
- **Step 2, Run**: progress, then the summary: links by band, estimated precision and recall, a histogram of scores with the thresholds to drag.
- **Step 3, Review**: the queue.
- **Step 4, Save**: the output files, through a save dialog. Work in progress stays in frds's own data folder until then.
- A saved `match.toml` opens in frds as its mapping and results, and Lineage shows the link table coming from its inputs.
- frds suggests helpers from the project: files whose columns join both sides are offered, never added unasked.

**For agents.** In free frds, tools over MCP while frds is open: `match_propose` (files in; mapping and helper report out), `match_run`, `match_explain`, `match_uncertain`. An agent may suggest labels, stored as suggestions; it cannot record a person's decision. Agents connect today through a Pro plugin's setting; the connection has to work without a key for these tools.

## Tests (what done means)

No test may need data a user would have to license.

- **Made-up firms.** A generator that makes two files from one set of invented firms with planted noise: abbreviations, legal forms, typos, renames, units, missing values, subsidiaries. Truth is known exactly. In the repository.
- **Open data**, fetched by the developer's bench script and not shipped: public registry and filing names that carry shared identifiers.
- **Private check**, on the owner's machine only: CRSP names against Compustat names with their link table as truth. Verdicts recorded, no values.
- **The pass mark**: at 95% precision, recall at least 5 points above both (a) Jaro-Winkler on cleaned names and (b) Splink with a default setup on the same columns.
- **Calibration**: among links scored 0.9 to 1.0 after calibration, at least 90% right on held-back truth.
- **Mapping**: the name column right every time, other kinds right in 9 of 10, a wrong unit never accepted silently.
- **Helpers**: one made-up file of each role, detected with the right joins. Traps: a link table with a tenth of its links wrong (the wrong ones outvoted and flagged), an alias list keyed by name, a hierarchy with a cycle, a file that joins nothing. Each caught and reported.
- **Formats**: the same match from each format gives the same links.
- **Rerun**: the same recipe gives identical links on Windows, macOS and Linux.
- **Column roles**: Data check gives the same results before and after the move.

## Phases

**Phase 0: the probe.** Done, without the helper. The made-up generator (`bench/make_firms.py`), the two baselines (`bench/score.py`), and the engine: names by word rarity, three extra columns, EM. Recall at 95% precision:

| | Jaro-Winkler | Splink | frds Match |
|---|---|---|---|
| Made-up firms, 7,846 × 10,500, name, state, industry, assets | 0.000 | 0.857 | 0.970 |
| CRSP against Compustat (owner's machine), 38,872 × 58,832, name, SIC, CUSIP | 0.779 | 0.835 (CUSIP cut to 6) | 0.923 |

Lessons kept in the engine: `u` for the name's rarer levels is counted on the candidates over all pairs (a sample of random pairs never sees them); the share of links is a share of all pairs; `m` for other columns comes from the anchors, and the name's from pairs whose identifier agrees, else EM held near a measured shape. Still open: an industry code that adds nothing on CRSP (historical codes, and industry words in names counted twice).

**Phase 1: two files.**
- Column-role detection moved from Pro to core, first.
- The engine crate. Every format frds opens in; CSV and Parquet out.
- Names: English and the main legal forms of the largest jurisdictions.
- Mapping detection with confirmation; units from anchors.
- Comparisons: identifier, place, industry by digits, size, date, exact.
- Fellegi-Sunter by EM; labels from a shared identifier when present.
- Many-to-one and one-to-one, with margins. Recipe, report, rerun.
- In frds: inputs, run, results with explanations, accept and reject, save.

**Phase 2: helper files and review.**
- Exploration, all roles, the report, overrides. Group level through a hierarchy.
- The review queue with updating weights, random-band labels, error estimates.
- The methods paragraph and who-matched table.

Started in the engine (`auto`): given A, B and helper tables with nothing said about them, it finds each column's kind, the columns that correspond (on anchors), the identifiers that join (beyond chance, or by agreeing column names), and each helper's role: chains of joins from A to B as evidence, tables of names as dated other names for the table they resemble, family trees as group names (their weight learned apart from own names), and a table of firms with a tree and a chain to B as a route, climbed in each year. Every rule is a switch in `Rules`. The one hard-coded fact used about the data is none: no column name, vendor or table is known to the engine.

Benches, raw vendor tables as helpers, no recipe:

| | Best guess right | Recall at 95% precision | Hand-built setup |
|---|---|---|---|
| DealScan lenders → Compustat (Schwert's link, 1,438) | 1,072 | 0.176 | 1,057, 0.209 |
| DealScan borrowers → Compustat (Chava–Roberts, 25,460 in North America) | 19,058 | 0.475 | 17,499, 0.422 |
| CRSP → Compustat (names, CUSIP, SIC) | | 0.844 | 0.844 |
| Made-up firms | | 0.970 | 0.970 |

**Phase 3: reach.** Time windows, MCP tools, `.dta` out, wider legal forms and transliteration, deduplicating one file.

**Phase 4: optional model.** Suggested labels for the uncertain band.

## Calls made in writing this (check these)

- Build, not wrap. Splink stays the honest recommendation for people data and very large jobs.
- Fellegi-Sunter before any classifier, because the weights are the explanation.
- Helpers are understood by join rates and shape alone, and anything ambiguous is asked.
- A link table and known matches look alike; without a yes/no column it is taken as a link table (evidence) until the user says it is truth.
- Helper chains stop at two hops.
- No scripting or run-time plugins; extension is by registry and recipe.
- No model in the first three phases.
- Rerun needs the app; a headless runner is left as possible later work.
- No open questions remain for the owner; the decisions are at the top.
- Scale and accuracy figures are targets, not measurements.
