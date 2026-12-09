---
id: external_financing
name: Net external financing
area: Financing
table: compustat.funda
fields: [sstk, prstkc, dv, dltis, dltr, dlcch, at, gvkey, fyear]
aliases: [xfin, netis_at, external_finance]
summary: Cash raised from shareholders and lenders, net of what was paid back to them, as a share of average total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{external\_financing} = \dfrac{\mathit{equity} + \mathit{debt}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

where

- Net equity financing: $\mathbf{equity} = \mathit{sstk} - \mathit{prstkc} - \mathit{dv}$
- Net debt financing: $\mathbf{debt} = \mathit{dltis} - \mathit{dltr} + \left(\mathit{dlcch}\;\text{or}\;0\;\text{if missing}\right)$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [common-current] | Over the year's assets: $\mathbf{external\_financing\_curre} = \frac{\mathit{equity} + \mathit{debt}}{\mathit{at}}$, where $\mathbf{equity} = \mathit{sstk} - \mathit{prstkc} - \mathit{dv}$, $\mathbf{debt} = \mathit{dltis} - \mathit{dltr} + \left(\mathit{dlcch}\;\text{or}\;0\;\text{if missing}\right)$ | — |
| [code:openap] | Differs: Divides by the year's total assets, not the average: the variant here. That code's data first takes as zero, where missing: stock sold and stock bought back. | Signals/LegacyStataCode/Predictors/XFIN.do |
| [code:openap] | The same formula: The two parts, each over average assets; each set to missing where above one in absolute value. | Signals/LegacyStataCode/Predictors/NetEquityFinance.do, Predictors/NetDebtFinance.do |
| [code:jkp] | Differs: Leaves dividends out, divides by the year's assets, and falls back on balance sheet changes where the cash flow items are missing. | GlobalFactors/accounting_chars.sas (netis_x, netis_at) |

## Notes

- From the cash flow statement: stock sold less stock bought back and cash dividends, plus long-term debt issued less repaid and the change in current debt.
- The change in current debt is missing for many firms and is taken as zero.
- The published code read against scales the two parts by average assets and their sum by the year's assets: the variant.

## Code

Follows: [common]

### Stata

```stata
* Net external financing
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double equity = sstk - prstkc - dv
label variable equity "Net equity financing"
gen double debt = dltis - dltr + cond(missing(dlcch), 0, dlcch)
label variable debt "Net debt financing"
gen double external_financing = (equity + debt) / ((at + L.at) / 2)
label variable external_financing "Net external financing"
drop _firm
```

### SAS

```sas
/* Net external financing */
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
  equity = sstk - prstkc - dv;
  label equity = "Net equity financing";
  debt = dltis - dltr + coalesce(dlcch, 0);
  label debt = "Net debt financing";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = (at + _l1_at) / 2;
  if _d1 then external_financing = (equity + debt) / _d1; else external_financing = .;
  label external_financing = "Net external financing";
  drop _:;
run;
```

### R

```r
# Net external financing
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
    equity = sstk - prstkc - dv,
    debt = dltis - dltr + coalesce(dlcch, 0),
    external_financing = (equity + debt) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Net external financing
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

df["equity"] = df["sstk"] - df["prstkc"] - df["dv"]
df["debt"] = df["dltis"] - df["dltr"] + df["dlcch"].fillna(0)
df["external_financing"] = (df["equity"] + df["debt"]) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Net external financing
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "sstk" - "prstkc" - "dv" as "equity"
  from records
),
     step2 as (
  select *, "dltis" - "dltr" + coalesce("dlcch", 0) as "debt"
  from step1
)
select *, ("equity" + "debt") / nullif(("at" + first_value("at") over back1) / 2, 0) as "external_financing"
from step2
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [bradshaw2006] Bradshaw, Richardson and Sloan (2006). The relation between corporate financing activities, analysts' forecasts and stock returns. *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2006.03.004
