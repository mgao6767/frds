# Match: prior knowledge, built up and kept

Match knows things before it sees a task: how firms' names are written, what
a CUSIP looks like, how alike a firm's names tend to be in two sources. Today
that knowledge is constants in five files, and each new piece has been a code
change. This design turns it into data that is versioned, says where it came
from, is checked against every bench before it is admitted, and reaches the
engine in a few fixed ways, so a new task benefits from what earlier ones
taught.

## Goals

- Knowledge is data, not code: kept in packs, each entry with its source and
  the evidence that admitted it.
- It helps unseen tasks (new vendors, new pairs of tables), not just the
  benches it came from.
- Nothing is learned silently. Every new entry passes the bench gate.
- Every piece can be seen, and switched off, in Settings. A run's report says
  which knowledge fired and how often.
- Old projects re-run the same way: the recipe pins the packs it used.

## Not goals

- No language or embedding model in the matching loop (little gain over rare
  words for firm names, and the reasons for a link stop being plain).
- No rule language for users, and no user-learned thresholds.
- No firm-name dictionary or identifier mapping derived from licensed data
  in anything that ships.
- No special cases for one bench.
- No new engine machinery for facts about firms: helper tables already carry
  them.

## Kinds of knowledge, and how each enters

| Kind | Example | Enters as |
|---|---|---|
| Identifier formats | CUSIP check digit, ISIN, LEI mod-97, CIK, GVKEY padding, PERMNO range | hard: reading and column kinds (fundamental, in base) |
| Lexicon | legal forms and families, descriptors, abbreviations, noise words | hard reading, each class switchable (as now) |
| Vendor conventions | CRSP's state after the legal form, "-OLD", "-REDH", words cut short ("APT INV") | an extra name for the record, never a replacement; hard only when the vendor is recognised surely |
| Column meaning | ticker ~ tic, cusip ~ ncusip, cik ~ cik; a ticker changes hands over time | a proposed comparison that still has to pass the anchor test, with fewer anchors needed and m seeded |
| Shapes of m | how alike names are among true links (now `NAME_PRIOR`) | a Dirichlet prior on m with a fixed weight, scaled by how firm-like the task is |
| Facts about firms | renames, parents, acquisitions | helper tables, through the helper paths that exist |
| The user's past matches | an RA's checked pairs, Chava–Roberts, Schwert | given links, kept on the user's machine |
| Thresholds | odds ≥ 2, route certainty 0.8 | one versioned `Tuning` struct in the engine; not knowledge |

Fundamental assumptions (anchors, name levels that never count less for being
more alike, initials capped below many words) stay in code as rules.

## Packs

- A pack is a folder: `manifest.toml` (id, version, kinds, scope, licence,
  hash, engine versions it suits), small TOML files for lexicon, vendor,
  column and shape entries, and Parquet or CSV for tables of firms.
- Every entry has an id, a scope (kind of entity, vendor, column meaning), a
  mode (hard, extra name, prior, proposal), a weight, its source, the bench
  results that admitted it, and the version it arrived in.
- Layers, later winning entry by entry:
  1. **base**, compiled into the engine, so it works offline;
  2. **domain packs**, downloadable (US public firms, banks, patents);
  3. **user**, on this machine: remembered matches, name histories built from
     the user's own WRDS files;
  4. **project**: labels, and entries switched off.
- The recipe records each pack with its version and hash, and the entries
  switched off.

### What may ship

Only public data, statistics over many firms (shapes, rates of agreement),
and patterns seen in many distinct firms (at least 20). Nothing per firm from
licensed data. Licensed knowledge ships as a **builder**: code that turns the
user's own CRSP or Compustat files into a pack on their machine. The pack
tool refuses to package a per-firm entry whose source is licensed.

## How knowledge is built up

- **The bench suite as code**: `bench/suite.toml` lists the tasks;
  `examples/suite.rs` runs all of them under two sets of packs and prints, per
  task, the share right, recall at 90% and 95% precision, and their spread.
  Licensed tasks stay on the developer's disk; public ones are fetched by a
  script.
- **Miners** (for development, never shipped): words and suffixes common in
  true links Match scored low, per vendor; m shapes per task, fitted across
  tasks by moment matching (the mean is the prior, the spread sets its
  weight); which pairs of columns agree among links, and whether agreement
  fades with time (a sign the identifier changes hands).
- **The gate**: an entry mined with one task in sight must not hurt the
  others (leave one task out); no task may fall by more than its noise, and
  the mean must rise. The gate writes the evidence into the entry. This is
  what turned down, by hand so far, reading "[Ex-…]" as a former name,
  dropping brackets many records share, and an undated ticker chain: each
  looked right and hurt another bench.
- **The user's confirmations** go into the project as given links; with the
  user's say-so they are kept for later tasks whose columns look alike. They
  never retune what ships.

## Using it on a task never seen

- A new `detect.rs` reads the task into a `Context`: how firm-like the names
  are (legal forms, descriptors, firm identifiers), which vendor each table
  looks like (headers, value shapes), and what each column means (validators
  first, then headers).
- Each entry's weight is multiplied by how well it applies:
  - the firm shape of m weighs α₀ × firm score, so products get almost none
    (built in P2: legal-form and descriptor comparisons drop out too, which
    ended the odd cluster EM found on Abt–Buy; but Abt–Buy's links still get
    low probabilities, F1 at 0.5 is 0: its true pairs' names sit in the
    middle levels, where the name alone cannot say how many links there are.
    A second comparison, such as the description columns, is what would fix
    it, not a prior);
  - vendor rules give extra names unless the vendor is recognised surely;
  - a known column pair still faces the anchor test; the prior only lowers
    the anchors needed and seeds m, and with 30 or more anchors the task's
    own evidence dominates (α₀ about 10–20).
- An identifier that changes hands (a ticker) is compared with its years
  where the task has them, and whether the column is as of each record's
  date or as of today is tested on the task, not assumed (the buyers bench's
  tickers were today's).
- `explain` and the report list every piece of knowledge that counted.

## Build order

1. **P0, no change in results**: `src/knowledge/{mod.rs, lexicon.rs}` and
   `knowledge/base/*.toml`; the word lists move there; `name::read` takes a
   lexicon; thresholds move into `Tuning`; `examples/suite.rs` and
   `bench/suite.toml`. Done when every bench gives identical output.
2. **P1, column meanings and identifier validators** (`knowledge/columns.rs`,
   `detect.rs`): known pairs need about five anchors, not 30. (Done. The
   buyers could not test it: none of their 14 anchors has a ticker. On IBES
   samples with 16 to 21 anchors the ticker pair counts and the best link is
   right 7 points more often. Seeded m: a known pair's m is the Dirichlet
   mean of its anchors and its usual agreement (columns.toml `agree`,
   α₀ = 15).)
3. **P2, shapes as Dirichlet priors** with the firm score, and product tasks
   in the gate. (Done: firm tasks unchanged, papers and products a little
   better. Tried as α₀ × firm score exactly: lenders, borrowers and
   lender_fed each lost 0.2 to 1 point, so the weight is full from a firm
   score of 0.5 and falls to nothing at 0.1. Later, with α₀ = 2|A| and no
   cap, the exact form passed (borrowers +0.3, lender_fed +0.4) and is what
   is built; the firm comparisons still drop out below a score of 0.1. Abt–Buy: a Text comparison of
   text beside the name, kept for same-headed columns when anchors are too
   few, with m held to a mild shape, gives F1 0.69 at probability 0.5 (was
   0); best F1 over cut-offs fell from 0.74 to 0.71, which the gate flags
   and was accepted: the cut-off a user meets is 0.5. Then a Numbers
   comparison (the numbers and codes in two names, when both have one: the
   same, some shared, different), used only where names are not firms'
   (firm score under 0.1) and 30% of both sides' names hold one, took
   Abt–Buy to best F1 0.77 and F1 0.74 at 0.5. On firms' names it hurt:
   renames keep or drop numbers freely.)
4. **P3, public firm facts as helper packs**: EDGAR former names (the SEC
   asks callers for a contact address, so the app fetches only with the
   user's own), GLEIF parents, the Fed's NIC; builders for the user's own CRSP
   name history and Compustat. This is where renames and parents improve.
   (Done in part: `knowledge/packs.rs` loads packs from a folder; a pack
   attaches when a column of A or B means what it is keyed by, or, for a
   pack about an industry (banks), through other tables when enough of A's
   names are in it; not when one of its tables is A or B. Builders for CRSP
   names, the CCM link table and NIC each rebuild the benches' tables byte
   for byte. Attaching through other tables for every task sank four
   benches. GLEIF: builder from the public golden copy; FactSet with its
   LEIs on A goes from 0.946 to 0.948 with it. EDGAR: builder from the bulk
   submissions file, which it downloads only with the user's own contact
   line; tested on SEC's format. It also reads EDGAR's quarterly indexes
   (`--index`), giving each CIK every name it filed under with first and
   last years, EDGAR's tags ("/DE/", "/NEW/") cut: from 1993 to 2025, 607k
   names of 557k CIKs that filed firm forms. On borrowers and lenders with
   Compustat's CIK on B it hurt: lenders -2.2 points, borrowers' R@95
   -4.0 (beyond the bootstrap's allowance); in 42 of 62 lost lenders a
   wrong firm's EDGAR name was nearer A's name than that firm's own. With
   periodic filers only (78k CIKs) it joined 76% of B's CIKs, under the 80%
   a join needs, and with that lowered it hurt alike. So the pack is built
   for users who want it and attached only when installed. From 10-K
   headers (`--headers`, one file, 16 s): 69k names of 46k CIKs; the
   headers carry later names on older filings and EDGAR's dates of change
   are not when firms renamed (Apple's says 1997), so its years are loose.
   It holds 62% of B's CIKs, too few to join; let join, it cost lenders 4
   points. EDGAR's names do not help Compustat-side firm tasks.)
5. **P4, remembered matches**, offered when a task's columns look alike. (Done:
   `knowledge/memory.rs` and `examples/remember.rs`. A memory is keyed by
   B's identifier and attaches when A's headers are 80% the same; its names
   flow without the resemblance test. A borrower memory sank a lender task,
   which linked at another level, hence the header rule. The header rule
   only decides what to offer; it is no safeguard: a task with the same
   headers that links at another level would still take the memory, so the
   app should ask before using one.)

   Knowledge packs (`kind = "knowledge"`, `knowledge::install`) layer a
   user's or a team's lexicon and column meanings over the base pack without
   recompiling: legal forms, descriptors and abbreviations go ahead of the
   base's, header synonyms extend a known meaning, industries can be added.
   Every class in a pack names its source. With none installed every bench
   gives identical output.
6. **P5, vendor packs as extra names**, with the miners and the gate in full.
   Only once the suite has enough public tasks for leave-one-out to mean
   something. (Built on the licensed firm tasks: `examples/mine.rs` proposes
   abbreviations from confirmed links; leave-one-task-out, then each entry
   on the tasks it was mined from, admits eight into the base pack as
   `mined_abbreviations`; amern -> american was refused. Alias mode
   (`alias_abbreviations`) adds the spelled-out name as another name; no
   entry has passed in it: 26 mined at looser thresholds lifted IBES and
   GLEIF tasks but sank borrowers' R@95, and four that each passed alone
   sank lenders together. Lenders' and borrowers' R@90 and R@95 swing by
   about 0.02 with any added names, more than the gate's two standard
   errors assume. The gate now measures it: each run keeps every record's
   best link, and a fall must pass two standard errors of the change by a
   paired bootstrap over records. Under that gate the 26 passed in sample,
   but held out (mined without the task) borrowers' R@95 fell 0.017 of an
   allowed 0.017; dropping the six entries that hurt it alone made it fall
   0.032. Alias entries interact at borrowers' 95% cut, so none is admitted.
   With six public firm tasks from GLEIF (`bench/gleif_tasks.py`) the suite
   has eleven public tasks; on them the gate admitted eleven German and
   Canadian legal forms and refused four short ones.)

## Risks

- A small suite overfits: grow the public tasks before trusting the miners.
- The pack format sets hard: version it from the first day.
- Statistics that rebuild licensed data: enforce the many-firms rule in the
  pack tool, not by habit.
- Results that change without a reason the user can see: the recipe pins
  pack hashes and the report names what fired.

## Review loop (built)

`feedback::doubtful` picks the links most in doubt (a probability near even,
or a runner-up close behind); the user's answers go in the recipe
(`confirmed`, `rejected`): a pair confirmed is a link, a pair rejected is
none and the record's next candidate comes up. `examples/review.rs` runs one
round; the suite's `--rounds R --ask K` plays a user who knows the truth.

Measured with 3 rounds of 20 answers: every bench gains a little and none
falls (Abt-Buy best F1 0.770 -> 0.783, lender_fed 0.558 -> 0.561, small
IBES samples up to +8 points); each answer settles about one record. Fable
as the judge, on public tasks only (licensed values are not sent): it
agreed with the truth on 53 of 60 Abt-Buy answers and 54 of 60 German
renames; Abt-Buy rose to 0.777, the renames stayed level, as its wrong
"no"s removed true links. Answers that reweighed the comparisons (a
logistic fit held near EM's weights) were tried and dropped: the doubtful
pairs are names alike that are not the same firm, so the fit learned to
trust names less and the probabilities lost their meaning. What carries
answers beyond the records answered is memory: confirmed pairs saved as a
memory pack serve the next task like it.

Asked half at random. Half of each round's answers go on links drawn at
random (`feedback::random`, kept in `sampled`); the links confirmed among
them are a fair sample, and each comparison's m leans their way,
(counts + 20 m) / (n + 20). Against asking only about doubt (3 rounds of 20,
32 tasks): better on 9, worse on 4. The gains reach records not asked
about: borrowers R@90 0.644 -> 0.661, IBES 0.952 -> 0.957, Walmart-Amazon
0.636 -> 0.645, Amazon-Google 0.628 -> 0.637, German renames 0.507 ->
0.518, Dutch renames R@90 0.109 -> 0.189. Losses: Abt-Buy 0.783 -> 0.778,
lender_fed 0.561 -> 0.559, Italian renames 0.674 -> 0.672, US trading
names R@90 0.271 -> 0.229.

Choosing from a shortlist. Each record asked about is shown its best three
candidates (`Outcome.shortlist`); the user picks one or none and may name
the comparison that decided (one of the task's own labels, never a fixed
list). A pick is a confirmed pair and the others rejected ones. Picks
reweigh the comparisons by a conditional logit over each record's own
candidates (`feedback::weigh`, held near 1, within half and twice; one
shift keeps the expected link count), fair however the records were
picked. Word swaps are learned from confirmed names (`feedback::swaps`:
one word the other shortened, shown by two pairs; from one pair alone they
cost Italian renames 1.6 points and lender_fed 2.9) and join the alias
abbreviations. Against the mixed yes/no loop (3 rounds of 20, 15 tasks):
Abt-Buy 0.778 -> 0.791, Amazon-Google 0.637 -> 0.646, Dutch renames R@90
0.189 -> 0.198, lender_fed 0.559 -> 0.556, the rest level.
