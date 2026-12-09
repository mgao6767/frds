---
id: firm_size
name: Firm size
area: Size
table: compustat.funda
fields: [at]
aliases: [size, lnat, log_at, logat, ln_assets, lnassets]
summary: The natural logarithm of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{firm\_size} = \ln\left(\mathit{at}\right)
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{firm\_size} = \ln\left(\mathit{at}\right)$ | — |
| [common-sales] | Log of sales: $\mathbf{firm\_size\_sales} = \ln\left(\mathit{sale}\right)$ | — |
| [common-mve] | Log of market equity: $\mathbf{firm\_size\_mve} = \ln\left(\mathit{prcc\_f} \times \mathit{csho}\right)$ | — |
| [code:openap] | Differs: The logarithm of market equity from CRSP, which is nearest the last variant here; the standard here is the logarithm of total assets. | Signals/LegacyStataCode/Predictors/Size.do |

## Notes

- Assets are in millions of dollars of the year: deflate them first to compare across years.
- Missing when assets are zero or less, which have no logarithm.
- The definition is taken from frds Python package (framework branch), docs/measures/firm_size.md.

## Code

Follows: [common]

### Stata

```stata
* Firm size
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double firm_size = ln(at)
label variable firm_size "Firm size"
```

### SAS

```sas
/* Firm size */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _x1 = at;
  if _x1 > 0 then _g1 = log(_x1); else _g1 = .;
  firm_size = _g1;
  label firm_size = "Firm size";
  drop _:;
run;
```

### R

```r
# Firm size
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

# Zero and less have no logarithm.
positive <- function(x) if_else(x > 0, x, NA)
df <- df |>
  mutate(
    firm_size = log(positive(at))
  )
```

### Python

```python
# Firm size
# From Compustat Fundamentals Annual. Written by frds Measures.
import numpy as np
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["firm_size"] = np.log(df["at"].where(lambda s: s > 0))
```

### SQL

```sql
-- Firm size
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, (case when "at" > 0 then ln("at") end) as "firm_size"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
