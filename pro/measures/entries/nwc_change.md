---
id: nwc_change
name: Change in net working capital
area: Earnings quality
table: compustat.funda
fields: [act, che, lct, dlc, at, gvkey, fyear]
aliases: [chnwc, d_nwc, cowc_gr1a]
summary: The year's change in non-cash working capital as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{nwc\_change} = \mathit{nwc} - \mathit{nwc}_{t-1}
$$

where

- Net working capital over assets: $\mathbf{nwc} = \frac{\mathit{act} - \mathit{che} - \left(\mathit{lct} - \mathit{dlc}\right)}{\mathit{at}}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: current assets, cash and current liabilities. | Signals/LegacyStataCode/Predictors/ChNWC.do |
| [code:jkp] | Differs: The change in the level, over the year's assets, with missing current debt as zero. | GlobalFactors/accounting_chars.sas (cowc_x, cowc_gr1a) |

## Notes

- Each year's working capital is divided by that year's assets before the change is taken.

## Code

Follows: [common]

### Stata

```stata
* Change in net working capital
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double nwc = (act - che - (lct - dlc)) / at
label variable nwc "Net working capital over assets"
gen double nwc_change = nwc - L.nwc
label variable nwc_change "Change in net working capital"
drop _firm
```

### SAS

```sas
/* Change in net working capital */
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
  _d1 = at;
  if _d1 then nwc = (act - che - (lct - dlc)) / _d1; else nwc = .;
  label nwc = "Net working capital over assets";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_nwc = lag(nwc);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_nwc = .;
  nwc_change = nwc - _l1_nwc;
  label nwc_change = "Change in net working capital";
  drop _:;
run;
```

### R

```r
# Change in net working capital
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
    nwc = (act - che - (lct - dlc)) / na_if(at, 0),
    nwc_change = nwc - prev(nwc, fyear)
  ) |>
  ungroup()
```

### Python

```python
# Change in net working capital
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

df["nwc"] = (df["act"] - df["che"] - (df["lct"] - df["dlc"])) / df["at"].where(lambda s: s != 0)
df["nwc_change"] = df["nwc"] - prev("nwc")
```

### SQL

```sql
-- Change in net working capital
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, ("act" - "che" - ("lct" - "dlc")) / nullif("at", 0) as "nwc"
  from records
)
select *, "nwc" - first_value("nwc") over back1 as "nwc_change"
from step1
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [soliman2008] Soliman (2008). The Use of DuPont Analysis by Market Participants. *The Accounting Review*. doi:10.2308/accr.2008.83.3.823
