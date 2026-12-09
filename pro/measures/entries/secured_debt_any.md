---
id: secured_debt_any
name: Has secured debt
area: Capital structure
table: compustat.funda
fields: [dm]
aliases: [securedind, secured_dummy]
summary: One for a firm with mortgages or other secured debt, zero for one with none.
choices: [Definition]
range: { min: 0, max: 1 }
---

## Definition

$$
\mathbf{secured\_debt\_any} = \left(\mathbf{1}\left[\mathit{dm} \ne 0\right]\;\text{or}\;0\;\text{if missing}\right)
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{secured\_debt\_any} = \left(\mathbf{1}\left[\mathit{dm} \ne 0\right]\;\text{or}\;0\;\text{if missing}\right)$ | — |
| [code:openap] | The same | Signals/LegacyStataCode/Placebos/securedind.do |

## Code

Follows: [common]

### Stata

```stata
* Has secured debt
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double secured_debt_any = cond(missing(cond(missing(dm, 0), ., dm != 0)), 0, cond(missing(dm, 0), ., dm != 0))
label variable secured_debt_any "Has secured debt"
```

### SAS

```sas
/* Has secured debt */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _a1 = dm;
  _b1 = 0;
  if missing(_a1) or missing(_b1) then _r1 = .; else _r1 = (_a1 ne _b1);
  secured_debt_any = coalesce(_r1, 0);
  label secured_debt_any = "Has secured debt";
  drop _:;
run;
```

### R

```r
# Has secured debt
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    secured_debt_any = coalesce(as.numeric(dm != 0), 0)
  )
```

### Python

```python
# Has secured debt
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["secured_debt_any"] = (df["dm"] - 0).pipe(lambda d: (d != 0).astype(float).where(d.notna())).fillna(0)
```

### SQL

```sql
-- Has secured debt
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, coalesce(cast("dm" <> 0 as integer), 0) as "secured_debt_any"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
