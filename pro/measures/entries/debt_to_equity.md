---
id: debt_to_equity
name: Debt to equity
area: Capital structure
table: compustat.funda
fields: [pstkrv, pstkl, pstk, seq, ceq, at, lt, txditc, dltt, dlc]
aliases: [debt_be, de_ratio, d_e]
summary: Long-term debt plus debt in current liabilities, over book equity.
choices: [Definition]
---

## Definition

$$
\mathbf{debt\_to\_equity} = \dfrac{\mathit{dltt} + \mathit{dlc}}{\mathit{be}}
$$

where

- Preferred stock: $\mathbf{pref} = \left(\mathit{pstkrv}\;\text{or}\;\left(\mathit{pstkl}\;\text{or}\;\mathit{pstk}\;\text{if missing}\right)\;\text{if missing}\right)$
- Stockholders' equity: $\mathbf{equity} = \left(\mathit{seq}\;\text{or}\;\left(\mathit{ceq} + \left(\mathit{pref}\;\text{or}\;0\;\text{if missing}\right)\;\text{or}\;\mathit{at} - \mathit{lt}\;\text{if missing}\right)\;\text{if missing}\right)$
- Book equity: $\mathbf{be} = \mathit{equity} + \left(\mathit{txditc}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{pref}\;\text{or}\;0\;\text{if missing}\right)$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:jkp] | The same formula: Debt there is the sum of long-term and current debt that are there, so one may be missing. Book equity of zero or less is missing there. | GlobalFactors/accounting_chars.sas (debt_x, be_x, debt_be) |

## Notes

- Book equity is stockholders' equity plus deferred taxes and investment tax credit, less preferred stock: the entry Book equity, and not the book equity of the entry Assets to book equity.
- Negative where book equity is, and very large where it is near zero.

## Code

Follows: [common]

### Stata

```stata
* Debt to equity
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double pref = cond(missing(pstkrv), cond(missing(pstkl), pstk, pstkl), pstkrv)
label variable pref "Preferred stock"
gen double equity = cond(missing(seq), cond(missing(ceq + cond(missing(pref), 0, pref)), at - lt, ceq + cond(missing(pref), 0, pref)), seq)
label variable equity "Stockholders' equity"
gen double be = equity + cond(missing(txditc), 0, txditc) - cond(missing(pref), 0, pref)
label variable be "Book equity"
gen double debt_to_equity = (dltt + dlc) / be
label variable debt_to_equity "Debt to equity"
```

### SAS

```sas
/* Debt to equity */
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
  be = equity + coalesce(txditc, 0) - coalesce(pref, 0);
  label be = "Book equity";
  _d1 = be;
  if _d1 then debt_to_equity = (dltt + dlc) / _d1; else debt_to_equity = .;
  label debt_to_equity = "Debt to equity";
  drop _:;
run;
```

### R

```r
# Debt to equity
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    pref = coalesce(pstkrv, coalesce(pstkl, pstk)),
    equity = coalesce(seq, coalesce(ceq + coalesce(pref, 0), at - lt)),
    be = equity + coalesce(txditc, 0) - coalesce(pref, 0),
    debt_to_equity = (dltt + dlc) / na_if(be, 0)
  )
```

### Python

```python
# Debt to equity
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["pref"] = df["pstkrv"].fillna(df["pstkl"].fillna(df["pstk"]))
df["equity"] = df["seq"].fillna((df["ceq"] + df["pref"].fillna(0)).fillna(df["at"] - df["lt"]))
df["be"] = df["equity"] + df["txditc"].fillna(0) - df["pref"].fillna(0)
df["debt_to_equity"] = (df["dltt"] + df["dlc"]) / df["be"].where(lambda s: s != 0)
```

### SQL

```sql
-- Debt to equity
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
),
     step3 as (
  select *, "equity" + coalesce("txditc", 0) - coalesce("pref", 0) as "be"
  from step2
)
select *, ("dltt" + "dlc") / nullif("be", 0) as "debt_to_equity"
from step3
```
