---
id: asset_turnover
name: Asset turnover
area: Efficiency
table: compustat.funda
fields: [sale, at, gvkey, fyear]
aliases: [at_turnover, assetturnover, ato, turnover]
summary: "Sales over average total assets: how much the firm sells for each dollar of assets."
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{asset\_turnover} = \dfrac{\mathit{sale}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{asset\_turnover} = \frac{\mathit{sale}}{\frac{\mathit{at} + \mathit{at}_{t-1}}{2}}$ | — |
| [common-noa] | Over net operating assets: $\mathbf{asset\_turnover\_noa} = \frac{\mathit{sale}}{\frac{\mathit{noa\_op} + \mathit{noa\_op}_{t-1}}{2}}$, where $\mathbf{noa\_op} = \mathit{rect} + \mathit{invt} + \mathit{aco} + \mathit{ppent} + \mathit{intan} - \mathit{ap} - \mathit{lco} - \mathit{lo}$. The turnover of the DuPont analysis: sales over the average of net operating assets. | — |
| [code:jkp] | The same formula: Averages the years' assets that are there, so it has a value where last year's assets are missing; missing in a firm's first year. | GlobalFactors/accounting_chars.sas (at_turnover) |
| [code:openap] | The same formula: The variant over net operating assets. Sets negative values to missing. That code's data first takes as zero, where missing: its parts other than net property, plant and equipment. | Signals/LegacyStataCode/Placebos/AssetTurnover.do |

## Notes

- The variant, over net operating assets, is the one in the DuPont analysis of return on net operating assets. It is negative where net operating assets are: the code read against sets those to missing.

## Code

Follows: [common]

### Stata

```stata
* Asset turnover
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double asset_turnover = sale / ((at + L.at) / 2)
label variable asset_turnover "Asset turnover"
drop _firm
```

### SAS

```sas
/* Asset turnover */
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
  _d1 = (at + _l1_at) / 2;
  if _d1 then asset_turnover = sale / _d1; else asset_turnover = .;
  label asset_turnover = "Asset turnover";
  drop _:;
run;
```

### R

```r
# Asset turnover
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
    asset_turnover = sale / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Asset turnover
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

df["asset_turnover"] = df["sale"] / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Asset turnover
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, "sale" / nullif(("at" + first_value("at") over back1) / 2, 0) as "asset_turnover"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [soliman2008] Soliman (2008). The Use of DuPont Analysis by Market Participants. *The Accounting Review*. doi:10.2308/accr.2008.83.3.823
