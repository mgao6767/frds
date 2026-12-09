---
id: lt_investment_change
name: Change in long-term investments
area: Investment
table: compustat.funda
fields: [ivao, at, gvkey, fyear]
aliases: [dellti, lti_gr1a, d_ivao]
summary: The year's change in investments and advances, as a share of average total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{lt\_investment\_change} = \dfrac{\mathit{ivao} - \mathit{ivao}_{t-1}}{\dfrac{\mathit{at} + \mathit{at}_{t-1}}{2}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{lt\_investment\_change} = \frac{\mathit{ivao} - \mathit{ivao}_{t-1}}{\frac{\mathit{at} + \mathit{at}_{t-1}}{2}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: investments and advances. | Signals/LegacyStataCode/Predictors/DelLTI.do |
| [code:jkp] | Differs: Divides by the year's total assets, not the average. | GlobalFactors/accounting_chars.sas (lti_gr1a) |

## Code

Follows: [common]

### Stata

```stata
* Change in long-term investments
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double lt_investment_change = (ivao - L.ivao) / ((at + L.at) / 2)
label variable lt_investment_change "Change in long-term investments"
drop _firm
```

### SAS

```sas
/* Change in long-term investments */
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
  _l1_ivao = lag(ivao);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ivao = .;
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = (at + _l1_at) / 2;
  if _d1 then lt_investment_change = (ivao - _l1_ivao) / _d1; else lt_investment_change = .;
  label lt_investment_change = "Change in long-term investments";
  drop _:;
run;
```

### R

```r
# Change in long-term investments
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
    lt_investment_change = (ivao - prev(ivao, fyear)) / na_if((at + prev(at, fyear)) / 2, 0)
  ) |>
  ungroup()
```

### Python

```python
# Change in long-term investments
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

df["lt_investment_change"] = (df["ivao"] - prev("ivao")) / ((df["at"] + prev("at")) / 2).where(lambda s: s != 0)
```

### SQL

```sql
-- Change in long-term investments
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("ivao" - first_value("ivao") over back1) / nullif(("at" + first_value("at") over back1) / 2, 0) as "lt_investment_change"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [richardson2005] Richardson, Sloan, Soliman and Tuna (2005). Accrual reliability, earnings persistence and stock prices. *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2005.04.005
