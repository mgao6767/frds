---
id: book_equity
name: Book equity
area: Capital structure
table: compustat.funda
fields: [pstkrv, pstkl, pstk, seq, ceq, at, lt, txditc]
aliases: [be, bookeq, be_ff]
summary: "Stockholders' equity plus deferred taxes and investment tax credit, less preferred stock, in millions of dollars: the book equity of book-to-market, as the replication code it is read against builds it."
choices: [Definition]
---

## Definition

$$
\mathbf{book\_equity} = \mathit{equity} + \left(\mathit{txditc}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{pref}\;\text{or}\;0\;\text{if missing}\right)
$$

where

- Preferred stock: $\mathbf{pref} = \left(\mathit{pstkrv}\;\text{or}\;\left(\mathit{pstkl}\;\text{or}\;\mathit{pstk}\;\text{if missing}\right)\;\text{if missing}\right)$
- Stockholders' equity: $\mathbf{equity} = \left(\mathit{seq}\;\text{or}\;\left(\mathit{ceq} + \left(\mathit{pref}\;\text{or}\;0\;\text{if missing}\right)\;\text{or}\;\mathit{at} - \mathit{lt}\;\text{if missing}\right)\;\text{if missing}\right)$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:jkp] | The same formula: Where deferred taxes and investment tax credit are missing as one item, takes the two apart; sets book equity of zero or less to missing. | GlobalFactors/accounting_chars.sas (pstk_x, seq_x, txditc_x, be_x) |

## Notes

- Preferred stock is at its redemption value, then liquidating, then carrying value, whichever is there first.
- Stockholders' equity is Compustat's, or common equity plus preferred stock, or assets less liabilities, whichever is there first.
- Can be zero or negative. Papers drop those firms before taking book-to-market.
- The entry Assets to book equity builds its book equity another way, as the code it was read against does: preferred stock at its carrying value first, and missing where preferred stock is.
- The definition is taken from published code it is read against.

## Code

Follows: [common]

### Stata

```stata
* Book equity
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double pref = cond(missing(pstkrv), cond(missing(pstkl), pstk, pstkl), pstkrv)
label variable pref "Preferred stock"
gen double equity = cond(missing(seq), cond(missing(ceq + cond(missing(pref), 0, pref)), at - lt, ceq + cond(missing(pref), 0, pref)), seq)
label variable equity "Stockholders' equity"
gen double book_equity = equity + cond(missing(txditc), 0, txditc) - cond(missing(pref), 0, pref)
label variable book_equity "Book equity"
```

### SAS

```sas
/* Book equity */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  pref = coalesce(pstkrv, coalesce(pstkl, pstk));
  label pref = "Preferred stock";
  equity = coalesce(seq, coalesce(ceq + coalesce(pref, 0), at - lt));
  label equity = "Stockholders' equity";
  book_equity = equity + coalesce(txditc, 0) - coalesce(pref, 0);
  label book_equity = "Book equity";
run;
```

### R

```r
# Book equity
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    pref = coalesce(pstkrv, coalesce(pstkl, pstk)),
    equity = coalesce(seq, coalesce(ceq + coalesce(pref, 0), at - lt)),
    book_equity = equity + coalesce(txditc, 0) - coalesce(pref, 0)
  )
```

### Python

```python
# Book equity
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["pref"] = df["pstkrv"].fillna(df["pstkl"].fillna(df["pstk"]))
df["equity"] = df["seq"].fillna((df["ceq"] + df["pref"].fillna(0)).fillna(df["at"] - df["lt"]))
df["book_equity"] = df["equity"] + df["txditc"].fillna(0) - df["pref"].fillna(0)
```

### SQL

```sql
-- Book equity
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with step1 as (
  select *, coalesce("pstkrv", coalesce("pstkl", "pstk")) as "pref"
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
),
     step2 as (
  select *, coalesce("seq", coalesce("ceq" + coalesce("pref", 0), "at" - "lt")) as "equity"
  from step1
)
select *, "equity" + coalesce("txditc", 0) - coalesce("pref", 0) as "book_equity"
from step2
```
