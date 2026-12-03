# frds Pro

Plugins for [frds](https://frds.io) beyond frds Lite. They ship with frds and
load only with an frds Pro licence key, entered in Settings › frds Pro.

The code in this folder is source-available, not open source: it is
published so it can be read and checked, under the frds Pro licence
(`LICENSE` here), not the MIT licence that covers the rest of frds.

## Plugins

### Unusual values (`frds.pro.anomalies`)

A tab beside the schema of an open dataset that lists the most unusual
values, cell by cell, and why each stands out:

- *prc = 7,928.83, row 103,006: about 100× this permno's usual 61.32.*
- *ret = 70.31, row 20,565: far outside ret's usual range, -0.29 to 0.31.*
- *prc = -52.10: negative, as only 0.02% of prc is.*

Clicking one shows the cell in the grid.

Below them, **rows least like the others**: an Isolation Forest (with exact
TreeSHAP) over the same columns, plus, for each pair of strongly correlated
columns, how far the pair is from its usual relationship, so that a row
whose values are each ordinary but rare together stands out. Each row names
the variables that made it stand out, with their share of the score:
*score 0.76, mostly from mktcap (46%), prc (21%), shrout (10%)*. The forest's
scores do not tell an error from a rare but real row (`bench/forest.ts`:
panels without errors have as many high scores as panels with them), so the
list says "unusual, not necessarily wrong", and is limited to the 20 rows
least like the others among the first 300,000.

How it works (`plugins/anomalies/src/cells.ts`): each value is measured
against its column and, in a panel, against its own entity (a firm's other
months), as a robust distance from the median in units of the median
absolute deviation. A distance counts by how far it goes beyond the column's
own extremes (its 99.9th percentile of such distances), so a fat-tailed
column's ordinary extremes score about 1. A sign a column almost never has
counts by its rarity. The entity column is guessed (a column whose values
repeat, preferring names such as permno or gvkey) and can be changed;
identifiers and codes are not checked. Up to 20 million values are read;
the checks run in a web worker.

#### Why not (only) an Isolation Forest

`bench/` plants 200 errors of five kinds in a synthetic firm-month panel of
120,000 rows (prices in cents, flipped signs, two columns swapped, returns in
percent, dates ninety years off) and measures how many land among the most
unusual rows, and whether the variable blamed is the one planted. On seed 1:

| Method | In the top 200 | In the top 1,000 | Variable right |
|---|---|---|---|
| Isolation Forest, raw columns | 0 | 7 | 5/7 |
| Isolation Forest, robust log-like scale | 5 | 37 | 36/37 |
| Isolation Forest, within each firm | 27 | 115 | 115/115 |
| isotree 0.6.1.5 (R), defaults | 0 | 0 | |
| Cell by cell (this plugin) | 169 | 190 | 190/190 |

The plugin lists only values scoring above 3, three times as far out as the
column's own extremes. Over five seeds (`bench/cells.ts`) that lists 171 to
176 of the 200 planted errors, every one with the planted variable, and 43 to
108 values of the same panels without errors: real extremes of fat-tailed
columns, unusual but not mistakes.

Every planted error is a single bad cell, which a whole-row forest dilutes
among the row's good cells. The forest (`plugins/anomalies/src/iforest.ts`:
axis-parallel, with isotree's range penalty, and exact path-dependent
TreeSHAP checked against brute-force Shapley values) found only 2 planted
rows the cell checks missed. That shows it does not help with errors of this
kind, not that it cannot help: it shows instead the rows least like the
others, where a test (`test/atypical.test.ts`) plants a row whose two
related values are each ordinary but rare together, which the cell checks
cannot see and the forest finds and names.

Run `npm run bench` (and `node bench/panel.ts <folder>` plus R's isotree for
the reference row).

#### Limits

At most 20 million values are read, from the start of the file: all of a
panel of a few hundred thousand rows, but only the first 141,843 of the
32,818,550 rows of a 47 GB SAS file with 163 columns (read and checked in
5 s). Checking a file of that size whole needs the checks to run over it in
chunks: a first pass for each column's (and each entity's) median and
spread, a second to score.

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
