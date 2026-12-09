---
id: capx_growth
name: Growth in capital expenditures
area: Investment
table: compustat.funda
fields: [capx, gvkey, fyear]
aliases: [grcapx, capx_gr2]
summary: Capital expenditures against those of two years before.
choices: [Definition]
---

## Definition

$$
\mathbf{capx\_growth} = \dfrac{\mathit{capx} - \mathit{capx}_{t-2}}{\mathit{capx}_{t-2}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{capx\_growth} = \frac{\mathit{capx} - \mathit{capx}_{t-2}}{\mathit{capx}_{t-2}}$ | — |
| [code:openap] | The same formula: Where capital expenditures are missing, takes the change in net property, plant and equipment, for firms two years or more in the file. | Signals/LegacyStataCode/Predictors/ZZ1_grcapx_grcapx1y_grcapx3y.do |
| [code:jkp] | The same formula: Missing where capital expenditures two years before are zero or less. | GlobalFactors/accounting_chars.sas (var_growth of capx over 24 months), char_macros.sas (var_growth) |

## Notes

- Looks two fiscal years back: missing when the firm has no record for that year.

## Code

Follows: [common]

### Stata

```stata
* Growth in capital expenditures
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double capx_growth = (capx - L2.capx) / L2.capx
label variable capx_growth "Growth in capital expenditures"
drop _firm
```

### SAS

```sas
/* Growth in capital expenditures */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
/* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept. */
proc sort data=funda;
  by gvkey fyear datadate;
run;
data funda;
  set funda;
  by gvkey fyear;
  if last.fyear;
run;
data funda;
  set funda;
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _e2 = lag2(gvkey);
  _t2 = lag2(fyear);
  _l2_capx = .;
  _c1 = lag(capx);
  if _e1 = gvkey and _t1 = fyear - 2 then _l2_capx = _c1;
  _c2 = lag2(capx);
  if _e2 = gvkey and _t2 = fyear - 2 then _l2_capx = _c2;
  _d3 = _l2_capx;
  if _d3 then capx_growth = (capx - _l2_capx) / _d3; else capx_growth = .;
  label capx_growth = "Growth in capital expenditures";
  drop _:;
run;
```

### R

```r
# Growth in capital expenditures
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

# The value n years earlier; missing when that year is not there.
prev <- function(x, t, n = 1) x[match(t - n, t)]
# A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
df <- df |>
  group_by(gvkey, fyear) |>
  slice_max(datadate, n = 1, with_ties = FALSE) |>
  ungroup()
df <- df |>
  group_by(gvkey) |>
  mutate(
    capx_growth = (capx - prev(capx, fyear, 2)) / na_if(prev(capx, fyear, 2), 0)
  ) |>
  ungroup()
```

### Python

```python
# Growth in capital expenditures
# From Compustat Fundamentals Annual. Written by frds Measures.
import pandas as pd
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

# A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
df = df.sort_values("datadate").drop_duplicates(["gvkey", "fyear"], keep="last")
firm = df["gvkey"]
period = df["fyear"]

def prev(column, n=1):
    """The column n years earlier; missing when that year is not there."""
    values = pd.Series(df[column].to_numpy(), index=pd.MultiIndex.from_arrays([firm, period]))
    return pd.Series(values.reindex(pd.MultiIndex.from_arrays([firm, period - n])).to_numpy(), index=df.index)

df["capx_growth"] = (df["capx"] - prev("capx", 2)) / prev("capx", 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Growth in capital expenditures
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("capx" - first_value("capx") over back2) / nullif(first_value("capx") over back2, 0) as "capx_growth"
from records
window back2 as (partition by "gvkey" order by "fyear" range between 2 preceding and 2 preceding)
```

## References

- [anderson2006] Anderson and Garcia-Feijoo (2006). Empirical Evidence on Capital Investment, Growth Options, and Security Returns. *Journal of Finance*. doi:10.1111/j.1540-6261.2006.00833.x
