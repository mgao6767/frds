---
id: net_fin_assets_change
name: Change in net financial assets
area: Financing
table: compustat.funda
fields: [ivst, ivao, dltt, dlc, pstk, at, gvkey, fyear]
aliases: [delnetfin, nfna_gr1a, d_nfa]
summary: The year's change in financial assets less financial liabilities, as a share of average total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{net\_fin\_assets\_change} = \dfrac{\mathit{nfa} - \mathit{nfa}_{t-1}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

where

- Net financial assets: $\mathbf{nfa} = \left(\mathit{ivst}\;\text{or}\;0\;\text{if missing}\right) + \left(\mathit{ivao}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{dltt} + \mathit{dlc} + \left(\mathit{pstk}\;\text{or}\;0\;\text{if missing}\right)\right)$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [code:openap] | The same | Signals/LegacyStataCode/Predictors/DelNetFin.do |
| [code:jkp] | Differs: Divides by the year's total assets; preferred stock is at its redemption value first. | GlobalFactors/accounting_chars.sas (nfna_x, nfna_gr1a) |

## Notes

- Financial assets are short-term investments and investments and advances; financial liabilities are debt and preferred stock.
- Missing investments and preferred stock are taken as zero, as in both published codes.

## Code

Follows: [common]

### Stata

```stata
* Change in net financial assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double nfa = cond(missing(ivst), 0, ivst) + cond(missing(ivao), 0, ivao) - (dltt + dlc + cond(missing(pstk), 0, pstk))
label variable nfa "Net financial assets"
gen double net_fin_assets_change = (nfa - L.nfa) / ((at + L.at) / 2)
label variable net_fin_assets_change "Change in net financial assets"
drop _firm
```

### SAS

```sas
/* Change in net financial assets */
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
  nfa = coalesce(ivst, 0) + coalesce(ivao, 0) - (dltt + dlc + coalesce(pstk, 0));
  label nfa = "Net financial assets";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_nfa = lag(nfa);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_nfa = .;
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = (at + _l1_at) / 2;
  if _d1 then net_fin_assets_change = (nfa - _l1_nfa) / _d1; else net_fin_assets_change = .;
  label net_fin_assets_change = "Change in net financial assets";
  drop _:;
run;
```

### R

```r
# Change in net financial assets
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
    nfa = coalesce(ivst, 0) + coalesce(ivao, 0) - (dltt + dlc + coalesce(pstk, 0)),
    net_fin_assets_change = (nfa - prev(nfa, fyear)) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Change in net financial assets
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

df["nfa"] = df["ivst"].fillna(0) + df["ivao"].fillna(0) - (df["dltt"] + df["dlc"] + df["pstk"].fillna(0))
df["net_fin_assets_change"] = (df["nfa"] - prev("nfa")) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Change in net financial assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, coalesce("ivst", 0) + coalesce("ivao", 0) - ("dltt" + "dlc" + coalesce("pstk", 0)) as "nfa"
  from records
)
select *, ("nfa" - first_value("nfa") over back1) / nullif(("at" + first_value("at") over back1) / 2, 0) as "net_fin_assets_change"
from step1
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [richardson2005] Richardson, Sloan, Soliman and Tuna (2005). Accrual reliability, earnings persistence and stock prices. *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2005.04.005
