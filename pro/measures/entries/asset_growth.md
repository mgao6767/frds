---
id: asset_growth
name: Asset growth
area: Growth
table: compustat.funda
fields: [at, gvkey, fyear]
aliases: [ag, at_growth, assetgrowth, atg, asset_growth]
summary: The change in total assets from the fiscal year before, as a share of that year's assets.
choices: [Definition]
range: { min: -1 }
---

## Definition

$$
\mathbf{asset\_growth} = \dfrac{\mathit{at}}{\mathit{at}_{t-1}} - 1
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{asset\_growth} = \frac{\mathit{at}}{\mathit{at}_{t-1}} - 1$ | — |
| [code:openap] | The same | Signals/LegacyStataCode/Predictors/AssetGrowth.do |
| [code:jkp] | The same formula: Missing where last year's assets are zero or less; assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (at_gr1), char_macros.sas (var_growth) |

## Notes

- The year before is the fiscal year less one, not the row above: missing when the firm has no record for that year.

## Code

Follows: [common]

### Stata

```stata
* Asset growth
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double asset_growth = at / L.at - 1
label variable asset_growth "Asset growth"
drop _firm
```

### SAS

```sas
/* Asset growth */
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
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = _l1_at;
  if _d1 then _q1 = at / _d1; else _q1 = .;
  asset_growth = _q1 - 1;
  label asset_growth = "Asset growth";
  drop _:;
run;
```

### R

```r
# Asset growth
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
    asset_growth = at / na_if(prev(at, fyear), 0) - 1
  ) |>
  ungroup()
```

### Python

```python
# Asset growth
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

df["asset_growth"] = df["at"] / prev("at").where(lambda s: s != 0) - 1
```

### SQL

```sql
-- Asset growth
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, "at" / nullif(first_value("at") over back1, 0) - 1 as "asset_growth"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [cooper2008] Cooper, Gulen and Schill (2008). Asset Growth and the Cross-Section of Stock Returns. *Journal of Finance*. doi:10.1111/j.1540-6261.2008.01370.x
