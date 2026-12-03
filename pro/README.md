# frds Pro

Plugins for [frds](https://frds.io) beyond frds Lite. They ship with frds and
load only with an frds Pro licence key, entered in Settings › frds Pro.

The code in this folder is source-available, not open source: it is
published so it can be read and checked, under the frds Pro licence
(`LICENSE` here), not the MIT licence that covers the rest of frds.

## Plugins

### Unusual values (`frds.pro.anomalies`)

Draws attention to where a dataset needs a look: values that stand out, rows
that don't fit, keys and rows that repeat, and which columns and which firms
(or other entities) they gather in.

**Where it shows.** A tab beside the schema gives the counts, a short "where
to look" list and the strongest findings; *Open full analysis* opens a page
of its own, in a tab named for the dataset, with every setting, an overview,
charts by column and by entity, and the full lists. Both show one analysis
of the dataset (`src/session.ts`): it is read once, into one web worker.
Clicking any finding brings the dataset's tab forward with the cell marked.

**Settings.**
- *Compare each value with*: all rows, the guessed entity (a column whose
  values repeat, preferring names such as permno or gvkey), or a custom key
  of any columns together, such as firm + year. Groups under 5 rows are
  compared with their whole column, and the page says how many rows that is.
- *In order of*: a date or period column (guessed), for one-period spikes and
  for keys that repeat.
- *Show*: fewer, balanced or more.
- *Columns*: which measured columns are checked.

**What it finds** (`src/analyse.ts`, `src/cells.ts`):
- *Values* far from their column, or from their own entity, in units of the
  column's own extremes, so a fat-tailed column's ordinary extremes score
  about 1 (*about 100× this permno's usual 61.32*); a sign a column almost
  never has (*negative, as only 0.02% of prc is*); a jump away for one period
  and straight back (*about 3× the values around it, 52.1 and 51.8*, on a log
  scale for positive amounts); and a value out of line with a column it
  moves with (*out of line with prc: about 4,410 would fit*).
- *Rows* that don't fit across several columns at once, counting each group
  of related columns once (a firm whose price jumped has a jumped market
  value too, and that is consistent); and rows an Isolation Forest isolates
  far faster than the rest, with each column's share from exact TreeSHAP.
- *Repeated keys* (the group key and the time together, such as permno +
  date) and *repeated rows* (only when every column was read). A key most
  rows share is reported as likely missing a column, not as copies.

#### How well

`bench/analyse.ts` plants 360 errors of nine kinds in synthetic firm-month
panels of 120,000 rows, 40 of each, and runs the same panels without errors.
At *balanced*, seed 1:

| Planted error | Found | As |
|---|---|---|
| Price in cents (×100) | 40/40 | value |
| Negative price | 40/40 | value |
| Date ninety years off | 40/40 | value |
| Price tripled for one month | 40/40 | value (spike) |
| Market value no longer price × shares (×1.8) | 39/40 | value (out of line with price) |
| A row carrying another firm's values | 37/40 | row, and value |
| Return in percent | 32/40 | value |
| Two columns swapped (bm, lev) | 21/40 | value |
| Firm-month repeated | all 40 keys | repeated key |

Over seeds 1 to 3, the panels without errors list 112 to 151 values (genuine
extremes of fat-tailed columns: unusual, not mistakes), 1 row, and no
repeated keys or rows. *Fewer* lists 59 to 89 values and 0 or 1 row; *more*
198 to 262 values and 2 to 29 rows. The cut-offs were set on seeds 1 to 3;
on seeds 4 and 5, which they never saw, the planted panels find the same
(20 to 40 of each kind as above) and the clean ones list 66 and 108 values,
no rows and no repeats. Analysing a panel of 120,000 rows takes about 1 s
for the values and 2 s more for the rows; one of 1.8 million rows, 14 s and
5 s.

The row list started as the forest alone. Its scores do not tell an error
from a rare but real row: clean panels had as many high scores as planted
ones, and listing the 20 highest found nothing a planted panel did not also
have. Its cut-off is now relative to the dataset's own scores (the score's
lift over the median, in units of its distance to the 99th percentile), and
most planted rows are found by their values together; on clean panels the
list is then nearly empty, so an entry means something. In the first,
cell-level benchmark (`bench/bench.ts`, `bench/cells.ts`), a whole-row
forest found 27 of 200 single-cell errors among its 200 highest, where the
cell checks found 169.

Run `npm run test:pro` for the tests and `node pro/bench/analyse.ts [level]`
for the benchmark.

#### Limits

At most 20 million values are read: all of a panel of a few hundred
thousand rows. From a file too large for that which finds rows directly (an
uncompressed SAS file), they are read in 8 blocks spread across it, so a
file sorted by firm is not judged on its first few firms: 136,984 of the
32,818,550 rows of a 47 GB SAS file with 163 columns, from 20 tickers, read
and analysed in 10 s. Other large files are read from their start. Text
columns other than identifiers are read only when chosen as keys. Checking
a file of that size whole needs the checks to run over it in chunks: a
first pass for each column's (and each entity's) median and spread, a
second to score. The forest scores at most the first 300,000 rows read.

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
