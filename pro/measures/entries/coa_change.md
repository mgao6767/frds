---
id: coa_change
name: Change in current operating assets
area: Earnings quality
table: compustat.funda
fields: [act, che, at, gvkey, fyear]
aliases: [delcoa, coa_gr1a, d_coa]
summary: The year's change in current assets other than cash, as a share of average total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{coa\_change} = \dfrac{\mathit{coa} - \mathit{coa}_{t-1}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

where

- Current operating assets: $\mathbf{coa} = \mathit{act} - \mathit{che}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: current assets and cash. | Signals/LegacyStataCode/Predictors/DelCOA.do |
| [code:jkp] | Differs: Divides by the year's total assets, not the average. | GlobalFactors/accounting_chars.sas (coa_x, coa_gr1a) |

## Code

Follows: [common]

### Stata

```stata
* Change in current operating assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double coa = act - che
label variable coa "Current operating assets"
gen double coa_change = (coa - L.coa) / ((at + L.at) / 2)
label variable coa_change "Change in current operating assets"
drop _firm
```

### SAS

```sas
/* Change in current operating assets */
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
  coa = act - che;
  label coa = "Current operating assets";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_coa = lag(coa);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_coa = .;
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = (at + _l1_at) / 2;
  if _d1 then coa_change = (coa - _l1_coa) / _d1; else coa_change = .;
  label coa_change = "Change in current operating assets";
  drop _:;
run;
```

### R

```r
# Change in current operating assets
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
    coa = act - che,
    coa_change = (coa - prev(coa, fyear)) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Change in current operating assets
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

df["coa"] = df["act"] - df["che"]
df["coa_change"] = (df["coa"] - prev("coa")) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Change in current operating assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "act" - "che" as "coa"
  from records
)
select *, ("coa" - first_value("coa") over back1) / nullif(("at" + first_value("at") over back1) / 2, 0) as "coa_change"
from step1
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [richardson2005] Richardson, Sloan, Soliman and Tuna (2005). Accrual reliability, earnings persistence and stock prices. *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2005.04.005
