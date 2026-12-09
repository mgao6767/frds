---
id: nnco_change
name: Change in net non-current operating assets
area: Earnings quality
table: compustat.funda
fields: [at, act, ivao, lt, dlc, dltt, gvkey, fyear]
aliases: [chnncoa, nncoa_gr1a, d_nncoa]
summary: The year's change in non-current operating assets, net of non-current operating liabilities, as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{nnco\_change} = \mathit{nnco} - \mathit{nnco}_{t-1}
$$

where

- Net non-current operating assets over assets: $\mathbf{nnco} = \frac{\mathit{at} - \mathit{act} - \mathit{ivao} - \left(\mathit{lt} - \mathit{dlc} - \mathit{dltt}\right)}{\mathit{at}}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: current assets and long-term investments. | Signals/LegacyStataCode/Predictors/ChNNCOA.do |
| [code:jkp] | Differs: The change in the level, over the year's assets; non-current liabilities are total liabilities less current liabilities and long-term debt. | GlobalFactors/accounting_chars.sas (nncoa_x, nncoa_gr1a) |

## Notes

- Each year's level is divided by that year's assets before the change is taken.

## Code

Follows: [common]

### Stata

```stata
* Change in net non-current operating assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double nnco = (at - act - ivao - (lt - dlc - dltt)) / at
label variable nnco "Net non-current operating assets over assets"
gen double nnco_change = nnco - L.nnco
label variable nnco_change "Change in net non-current operating assets"
drop _firm
```

### SAS

```sas
/* Change in net non-current operating assets */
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
  if _d1 then nnco = (at - act - ivao - (lt - dlc - dltt)) / _d1; else nnco = .;
  label nnco = "Net non-current operating assets over assets";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_nnco = lag(nnco);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_nnco = .;
  nnco_change = nnco - _l1_nnco;
  label nnco_change = "Change in net non-current operating assets";
  drop _:;
run;
```

### R

```r
# Change in net non-current operating assets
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
    nnco = (at - act - ivao - (lt - dlc - dltt)) / na_if(at, 0),
    nnco_change = nnco - prev(nnco, fyear)
  ) |>
  ungroup()
```

### Python

```python
# Change in net non-current operating assets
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

df["nnco"] = (df["at"] - df["act"] - df["ivao"] - (df["lt"] - df["dlc"] - df["dltt"])) / df["at"].where(lambda s: s != 0)
df["nnco_change"] = df["nnco"] - prev("nnco")
```

### SQL

```sql
-- Change in net non-current operating assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, ("at" - "act" - "ivao" - ("lt" - "dlc" - "dltt")) / nullif("at", 0) as "nnco"
  from records
)
select *, "nnco" - first_value("nnco") over back1 as "nnco_change"
from step1
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [soliman2008] Soliman (2008). The Use of DuPont Analysis by Market Participants. *The Accounting Review*. doi:10.2308/accr.2008.83.3.823
