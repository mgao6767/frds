---
id: dividend_payer
name: Dividend payer
area: Payout
table: compustat.funda
fields: [dvc]
aliases: [payer, div_payer, divpos, dividend_dummy]
summary: One for a firm that paid a dividend on its common stock in the year, zero for one that did not.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{dividend\_payer} = \left(\mathbf{1}\left[\mathit{dvc} > 0\right]\;\text{or}\;0\;\text{if missing}\right)
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{dividend\_payer} = \left(\mathbf{1}\left[\mathit{dvc} > 0\right]\;\text{or}\;0\;\text{if missing}\right)$ | — |
| [code:openap] | Differs: One where dividends per share by ex-date (dvpsx_c) are positive, and zero where they are not or are missing. | Signals/LegacyStataCode/Placebos/WW.do (the dividend term) |

## Notes

- A firm with missing dividends counts as paying none.

## Code

Follows: [common]

### Stata

```stata
* Dividend payer
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double dividend_payer = cond(missing(cond(missing(dvc, 0), ., dvc > 0)), 0, cond(missing(dvc, 0), ., dvc > 0))
label variable dividend_payer "Dividend payer"
```

### SAS

```sas
/* Dividend payer */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _a1 = dvc;
  _b1 = 0;
  if missing(_a1) or missing(_b1) then _r1 = .; else _r1 = (_a1 > _b1);
  dividend_payer = coalesce(_r1, 0);
  label dividend_payer = "Dividend payer";
  drop _:;
run;
```

### R

```r
# Dividend payer
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    dividend_payer = coalesce(as.numeric(dvc > 0), 0)
  )
```

### Python

```python
# Dividend payer
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["dividend_payer"] = (df["dvc"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())).fillna(0)
```

### SQL

```sql
-- Dividend payer
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, coalesce(cast("dvc" > 0 as integer), 0) as "dividend_payer"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
