---
id: col_change
name: Change in current operating liabilities
area: Earnings quality
table: compustat.funda
fields: [lct, dlc, at, gvkey, fyear]
aliases: [delcol, col_gr1a, d_col]
summary: The year's change in current liabilities other than debt, as a share of average total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{col\_change} = \dfrac{\mathit{col} - \mathit{col}_{t-1}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

where

- Current operating liabilities: $\mathbf{col} = \mathit{lct} - \mathit{dlc}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: current liabilities. | Signals/LegacyStataCode/Predictors/DelCOL.do |
| [code:jkp] | Differs: Divides by the year's total assets, and takes missing current debt as zero. | GlobalFactors/accounting_chars.sas (col_x, col_gr1a) |

## Code

Follows: [common]

### Stata

```stata
* Change in current operating liabilities
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double col = lct - dlc
label variable col "Current operating liabilities"
gen double col_change = (col - L.col) / ((at + L.at) / 2)
label variable col_change "Change in current operating liabilities"
drop _firm
```

### SAS

```sas
/* Change in current operating liabilities */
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
  col = lct - dlc;
  label col = "Current operating liabilities";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_col = lag(col);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_col = .;
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = (at + _l1_at) / 2;
  if _d1 then col_change = (col - _l1_col) / _d1; else col_change = .;
  label col_change = "Change in current operating liabilities";
  drop _:;
run;
```

### R

```r
# Change in current operating liabilities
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
    col = lct - dlc,
    col_change = (col - prev(col, fyear)) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Change in current operating liabilities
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

df["col"] = df["lct"] - df["dlc"]
df["col_change"] = (df["col"] - prev("col")) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Change in current operating liabilities
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "lct" - "dlc" as "col"
  from records
)
select *, ("col" - first_value("col") over back1) / nullif(("at" + first_value("at") over back1) / 2, 0) as "col_change"
from step1
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [richardson2005] Richardson, Sloan, Soliman and Tuna (2005). Accrual reliability, earnings persistence and stock prices. *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2005.04.005
