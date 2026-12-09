---
id: debt_issuer
name: Debt issuer
area: Financing
table: compustat.funda
fields: [dltis]
aliases: [debtissuance, debt_issue_dummy]
summary: One for a firm that issued long-term debt in the year, zero for one that did not.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{debt\_issuer} = \left(\mathbf{1}\left[\mathit{dltis} > 0\right]\;\text{or}\;0\;\text{if missing}\right)
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{debt\_issuer} = \left(\mathbf{1}\left[\mathit{dltis} > 0\right]\;\text{or}\;0\;\text{if missing}\right)$ | — |
| [code:openap] | The same formula: Missing for shares other than ordinary common shares and where book-to-market is missing. | Signals/LegacyStataCode/Predictors/DebtIssuance.do |

## Notes

- A firm with missing issuance counts as issuing none, as in the code read against.

## Code

Follows: [common]

### Stata

```stata
* Debt issuer
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double debt_issuer = cond(missing(cond(missing(dltis, 0), ., dltis > 0)), 0, cond(missing(dltis, 0), ., dltis > 0))
label variable debt_issuer "Debt issuer"
```

### SAS

```sas
/* Debt issuer */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _a1 = dltis;
  _b1 = 0;
  if missing(_a1) or missing(_b1) then _r1 = .; else _r1 = (_a1 > _b1);
  debt_issuer = coalesce(_r1, 0);
  label debt_issuer = "Debt issuer";
  drop _:;
run;
```

### R

```r
# Debt issuer
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    debt_issuer = coalesce(as.numeric(dltis > 0), 0)
  )
```

### Python

```python
# Debt issuer
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["debt_issuer"] = (df["dltis"] - 0).pipe(lambda d: (d > 0).astype(float).where(d.notna())).fillna(0)
```

### SQL

```sql
-- Debt issuer
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, coalesce(cast("dltis" > 0 as integer), 0) as "debt_issuer"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
