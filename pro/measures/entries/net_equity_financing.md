---
id: net_equity_financing
name: Net equity financing
area: Financing
table: compustat.funda
fields: [sstk, prstkc, dv, at, gvkey, fyear]
aliases: [netequityfinance, eqnetis_at, dequity]
summary: Stock sold less stock bought back and cash dividends, as a share of average total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{net\_equity\_financing} = \dfrac{\mathit{sstk} - \mathit{prstkc} - \mathit{dv}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{net\_equity\_financing} = \frac{\mathit{sstk} - \mathit{prstkc} - \mathit{dv}}{\frac{\mathit{at} + \mathit{at}_{t-1}}{2}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: stock sold and stock bought back. Sets the measure to missing where it is above one in absolute value. | Signals/LegacyStataCode/Predictors/NetEquityFinance.do |
| [code:jkp] | Differs: Leaves dividends out and divides by the year's assets. | GlobalFactors/accounting_chars.sas (eqnetis_x, eqnetis_at) |

## Code

Follows: [common]

### Stata

```stata
* Net equity financing
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double net_equity_financing = (sstk - prstkc - dv) / ((at + L.at) / 2)
label variable net_equity_financing "Net equity financing"
drop _firm
```

### SAS

```sas
/* Net equity financing */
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
  if _d1 then net_equity_financing = (sstk - prstkc - dv) / _d1; else net_equity_financing = .;
  label net_equity_financing = "Net equity financing";
  drop _:;
run;
```

### R

```r
# Net equity financing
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
    net_equity_financing = (sstk - prstkc - dv) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Net equity financing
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

df["net_equity_financing"] = (df["sstk"] - df["prstkc"] - df["dv"]) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Net equity financing
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("sstk" - "prstkc" - "dv") / nullif(("at" + first_value("at") over back1) / 2, 0) as "net_equity_financing"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [bradshaw2006] Bradshaw, Richardson and Sloan (2006). The relation between corporate financing activities, analysts' forecasts and stock returns. *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2006.03.004
