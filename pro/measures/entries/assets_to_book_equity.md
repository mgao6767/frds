---
id: assets_to_book_equity
name: Assets to book equity
area: Capital structure
table: compustat.funda
fields: [pstk, pstkrv, pstkl, seq, ceq, at, lt, txditc]
aliases: [bookleverage, at_be, a_be]
summary: Total assets over book equity, where book equity is stockholders' equity plus deferred taxes and investment tax credit, less preferred stock.
choices: [Definition]
---

## Definition

$$
\mathbf{assets\_to\_book\_equity} = \dfrac{\mathit{at}}{\mathit{equity} + \left(\mathit{txditc}\;\text{or}\;0\;\text{if missing}\right) - \mathit{pref}}
$$

where

- Preferred stock: $\mathbf{pref} = \left(\mathit{pstk}\;\text{or}\;\left(\mathit{pstkrv}\;\text{or}\;\mathit{pstkl}\;\text{if missing}\right)\;\text{if missing}\right)$
- Stockholders' equity: $\mathbf{equity} = \left(\mathit{seq}\;\text{or}\;\left(\mathit{ceq} + \mathit{pref}\;\text{or}\;\mathit{at} - \mathit{lt}\;\text{if missing}\right)\;\text{if missing}\right)$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same | Signals/LegacyStataCode/Predictors/BookLeverage.do |

## Notes

- Fama and French's book leverage. Its logarithm is what they use.
- Preferred stock is at its carrying value, then redemption, then liquidating value, in the order of the code read against. Missing when all three are.
- Negative where book equity is.
- The entry Book equity builds book equity another way, as the code it was read against does: preferred stock at its redemption value first, and zero where preferred stock is missing.

## Code

Follows: [common]

### Stata

```stata
* Assets to book equity
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double pref = cond(missing(pstk), cond(missing(pstkrv), pstkl, pstkrv), pstk)
label variable pref "Preferred stock"
gen double equity = cond(missing(seq), cond(missing(ceq + pref), at - lt, ceq + pref), seq)
label variable equity "Stockholders' equity"
gen double assets_to_book_equity = at / (equity + cond(missing(txditc), 0, txditc) - pref)
label variable assets_to_book_equity "Assets to book equity"
```

### SAS

```sas
/* Assets to book equity */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  pref = coalesce(pstk, coalesce(pstkrv, pstkl));
  label pref = "Preferred stock";
  equity = coalesce(seq, coalesce(ceq + pref, at - lt));
  label equity = "Stockholders' equity";
  _d1 = equity + coalesce(txditc, 0) - pref;
  if _d1 then assets_to_book_equity = at / _d1; else assets_to_book_equity = .;
  label assets_to_book_equity = "Assets to book equity";
  drop _:;
run;
```

### R

```r
# Assets to book equity
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    pref = coalesce(pstk, coalesce(pstkrv, pstkl)),
    equity = coalesce(seq, coalesce(ceq + pref, at - lt)),
    assets_to_book_equity = at / na_if(equity + coalesce(txditc, 0) - pref, 0)
  )
```

### Python

```python
# Assets to book equity
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["pref"] = df["pstk"].fillna(df["pstkrv"].fillna(df["pstkl"]))
df["equity"] = df["seq"].fillna((df["ceq"] + df["pref"]).fillna(df["at"] - df["lt"]))
df["assets_to_book_equity"] = df["at"] / (df["equity"] + df["txditc"].fillna(0) - df["pref"]).where(lambda s: s != 0)
```

### SQL

```sql
-- Assets to book equity
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with step1 as (
  select *, coalesce("pstk", coalesce("pstkrv", "pstkl")) as "pref"
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
),
     step2 as (
  select *, coalesce("seq", coalesce("ceq" + "pref", "at" - "lt")) as "equity"
  from step1
)
select *, "at" / nullif("equity" + coalesce("txditc", 0) - "pref", 0) as "assets_to_book_equity"
from step2
```

## References

- [fama1992] Fama and French (1992). The Cross-Section of Expected Stock Returns. *Journal of Finance*. doi:10.1111/j.1540-6261.1992.tb04398.x
