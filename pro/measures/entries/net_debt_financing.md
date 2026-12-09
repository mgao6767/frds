---
id: net_debt_financing
name: Net debt financing
area: Financing
table: compustat.funda
fields: [dltis, dltr, dlcch, at, gvkey, fyear]
aliases: [netdebtfinance, dbnetis_at, ddebt]
summary: Long-term debt issued less repaid, plus the change in current debt, as a share of average total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{net\_debt\_financing} = \dfrac{\mathit{dltis} - \mathit{dltr} + \left(\mathit{dlcch}\;\text{or}\;0\;\text{if missing}\right)}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{net\_debt\_financing} = \frac{\mathit{dltis} - \mathit{dltr} + \left(\mathit{dlcch}\;\text{or}\;0\;\text{if missing}\right)}{\frac{\mathit{at} + \mathit{at}_{t-1}}{2}}$ | — |
| [code:openap] | The same formula: Sets the measure to missing where it is above one in absolute value. | Signals/LegacyStataCode/Predictors/NetDebtFinance.do |
| [code:jkp] | Differs: Divides by the year's assets, and falls back on the change in book debt where the cash flow items are missing. | GlobalFactors/accounting_chars.sas (dbnetis_x, dbnetis_at) |

## Notes

- The change in current debt is missing for many firms and is taken as zero.

## Code

Follows: [common]

### Stata

```stata
* Net debt financing
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double net_debt_financing = (dltis - dltr + cond(missing(dlcch), 0, dlcch)) / ((at + L.at) / 2)
label variable net_debt_financing "Net debt financing"
drop _firm
```

### SAS

```sas
/* Net debt financing */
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
  if _d1 then net_debt_financing = (dltis - dltr + coalesce(dlcch, 0)) / _d1; else net_debt_financing = .;
  label net_debt_financing = "Net debt financing";
  drop _:;
run;
```

### R

```r
# Net debt financing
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
    net_debt_financing = (dltis - dltr + coalesce(dlcch, 0)) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Net debt financing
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

df["net_debt_financing"] = (df["dltis"] - df["dltr"] + df["dlcch"].fillna(0)) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Net debt financing
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("dltis" - "dltr" + coalesce("dlcch", 0)) / nullif(("at" + first_value("at") over back1) / 2, 0) as "net_debt_financing"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [bradshaw2006] Bradshaw, Richardson and Sloan (2006). The relation between corporate financing activities, analysts' forecasts and stock returns. *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2006.03.004
