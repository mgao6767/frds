# frds Pro

Plugins for [frds](https://frds.io) beyond frds Lite. They ship with frds and
load only with an frds Pro licence key, entered in Settings › frds Pro.

The code in this folder is source-available, not open source: it is
published so it can be read and checked, under the frds Pro licence
(`LICENSE` here), not the MIT licence that covers the rest of frds.

## Plugins

### Data check (`frds.pro.anomalies`)

Works out what a dataset is, then points to what to look at in it, each
with why, what to do next, example rows, and where it can be put as one, a
condition to copy or to filter the grid by.

**What the dataset is** (`src/plan.ts`). Each column's role is worked out
from its values and name: measurements, coded answers (whole numbers on a
scale, flags), identifiers, times (dates, timestamps, years, or day and
month counts as Stata and SAS store them), categories, other text. Then the
whole: a cross-section (one row per firm), a series (one row per day), a
panel (firms by months, and how balanced), or events at irregular times
(purchases), with the fewest columns that pick out one row. It says so in a
sentence (*A monthly panel: 2,000 permno over 60 months, 2000-01 – 2004-12.
Every permno is in every month.*), and sets the comparison (within each
firm) and the time order from it.

**Where it shows.** A tab beside the schema gives that sentence, how many
things to look at by how likely each is a mistake, and the first few; *Open
full analysis* opens a page of its own, in a tab named for the dataset, with
every issue, every setting, where value findings gather (by column, by
entity), and the full lists. Both show one analysis of the dataset
(`src/session.ts`), read once into one web worker.

**What it checks** (`src/checks.ts`, `src/analyse.ts`, `src/cells.ts`):
- *Codes for missing*: -99, 999 and the like, well outside a column's other
  values. They are one issue, and treated as missing by the other checks.
- *Answers off their scale*: a 6 among answers 1 to 5.
- *Text*: the same value written several ways (case, spaces), rare values
  that look like misspellings of common ones, numbers kept as text.
- *Columns*: identical to another, or constant.
- *Bounds*: a continuous column whose lowest or highest value recurs on
  several rows, as winsorized or capped columns and estimates held at the
  edge of their allowed range do. A round bound (-1 for a total loss) is told
  for context; bounds in three or more columns are one issue.
- *Times*: placeholder dates (1900-01-01), a column missing in every row for
  a stretch of time, periods of a panel with far fewer rows than usual, gaps
  inside entities' spans, and a level that changes for good from some date
  (*from 2011-07-19, volume is about 1/1,000 of what it was before: a change
  of units?*).
- *Values*: far from their column or their own entity; a change of units,
  claimed only when dividing by that power of ten puts the value back among
  its entity's and, in a series, its neighbours' values, never for counts
  (known by the words of their names) or for values ten thousand times
  smaller (practically zero); a sign a column
  almost never has; a one-period spike; out of line with a column it moves
  with.
- *Rows*: values off in several unrelated columns at once, or set apart by
  an Isolation Forest (each column's share from exact TreeSHAP).
- *Repeats*: keys that should pick out one row and do not, and rows copied
  whole.

#### How well

`bench/shapes.ts` makes four datasets besides the firm-month panel of
`bench/panel.ts`: a cross-section of 20,000 firms, a daily series of 5,000
days, a log of 20,000 purchases by 500 customers, and a survey of 3,000
respondents, each clean or with planted errors of the kinds above
(`node pro/bench/examine.ts [seed]` lists what is found in each). The tests
(`test/shapes.test.ts`, on a seed the checks were not developed on) require
each planted kind to be found, and none of the clean datasets to have
anything rated a likely error; on seeds 1 to 5 none does.

On the panel (`node pro/bench/analyse.ts`), of 40 planted errors of each
kind: prices in cents, negative prices, dates ninety years off and prices
tripled for a month are all found; market values out of line with price and
shares, 38 or 39; rows carrying another firm's values, 37 to 40; returns in
percent, about 30; two columns swapped, 20 to 25; and every repeated
firm-month. The cut-offs were set on seeds 1 to 3 and hold on 4 and 5.

On real files the checks were tuned against false alarms that synthetic
data do not have: day and month counts as dates, panels sparse by design
(options on their expiry dates), counts of dealers that look like coded
answers, wide files with many columns almost entirely missing.

#### Large files

A check that would read more than 8 million values asks first, with about
how long each kind of check takes, measured on a short read.

*Quick check.* At most 20 million values are read: all of a panel of a few
hundred thousand rows. From a file too large for that which finds rows at
once (one held in DuckDB, or an uncompressed SAS file), they are read in 8
blocks spread across it, so a file sorted by firm is not judged on its first
few firms. Other large files are read from their start.

*Every row* (`src/stream.ts`). A smaller sample (5 million values) settles
what each check counts as unusual: each column's middle, spread and
cut-offs, which values would be codes for missing, which columns are
continuous, and whether each entity's rows lie together. frds then reads
the file through once, about a million values at a time and no more than one
chunk ahead (`ctx.scanColumns`), and every chunk is judged by that one
standard, so counts neither grow with the number of chunks nor change with
their size (tested). Codes for missing, values at a bound, answers off their
scale, spellings, placeholder dates, and constant and empty columns are
counted exactly. Where an entity's rows lie together, chunks are cut where
it changes, so values are compared with their own entity's, spikes found in
its series, and repeated keys and rows found exactly; otherwise those come
from the sample. Rows that don't fit across columns, values out of line
with a related column, copies of columns and patterns over time always come
from the sample, and say so ("rows read"). On a 6-million-row panel the
check of every row took 31 s, with the app at most 1.3 GB.

Text columns other than identifiers are read only when chosen as keys. The
forest scores at most the first 300,000 rows read.

## Building and testing

`npm run build:plugins` (run by `tauri dev` and `tauri build`) builds the
plugins in `pro/plugins/` with the shipped ones, into
`src-tauri/plugins/<id>/`. Any plugin whose id starts with `frds.pro.` is
off without a licence, wherever it comes from.

```
npm run test:pro                     # the plugins' tests
node pro/bench/bench.ts              # the planted-error benchmark
```

## Licence keys

A key is `frds-pro-1.<payload>.<signature>`: the payload is JSON naming the
holder (`id`, `name`, `issued`, and `expires`, the last day it holds, or
null for no end), signed with Ed25519. frds checks the signature offline
against the public key in `src-tauri/src/licence.rs`; it sends nothing over
the network. Keys are issued with the private key, which is kept outside any
repository:

```
node scripts/pro-licence.mjs issue <private-key.pem> --name "A Holder" [--expires 2027-12-31]
```

`keygen` made the key pair once; making a new one would invalidate every key
issued. The plugins are readable JavaScript in every installer, so a key is
proof of a licence, not a lock: the licence terms protect Pro, not secrecy.
Development builds also accept a test key given as hex in
`FRDS_LICENCE_TEST_KEY`, which the end-to-end tests use; release builds
accept only the publisher's.
