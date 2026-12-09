---
id: ppe_inventory_change
name: Change in PPE and inventory
area: Investment
table: compustat.funda
fields: [ppegt, invt, at, gvkey, fyear]
aliases: [investppeinv, ppeinv_gr1a, ia, inv_lsz]
summary: The year's change in gross property, plant and equipment plus the change in inventory, as a share of last year's total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{ppe\_inventory\_change} = \dfrac{\mathit{ppegt} - \mathit{ppegt}_{t-1} + \mathit{invt} - \mathit{invt}_{t-1}}{\mathit{at}_{t-1}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{ppe\_inventory\_change} = \frac{\mathit{ppegt} - \mathit{ppegt}_{t-1} + \mathit{invt} - \mathit{invt}_{t-1}}{\mathit{at}_{t-1}}$ | — |
| [code:openap] | The same formula: That code's data first takes as zero, where missing: inventory. | Signals/LegacyStataCode/Predictors/InvestPPEInv.do |
| [code:jkp] | The same formula: Assets fall back on a sum of their parts where missing; missing where last year's assets are zero or less. | GlobalFactors/accounting_chars.sas (ppeinv_x, ppeinv_gr1a) |

## Code

Follows: [common]

### Stata

```stata
* Change in PPE and inventory
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double ppe_inventory_change = (ppegt - L.ppegt + invt - L.invt) / L.at
label variable ppe_inventory_change "Change in PPE and inventory"
drop _firm
```

### SAS

```sas
/* Change in PPE and inventory */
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
  _l1_ppegt = lag(ppegt);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ppegt = .;
  _l1_invt = lag(invt);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_invt = .;
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = _l1_at;
  if _d1 then ppe_inventory_change = (ppegt - _l1_ppegt + invt - _l1_invt) / _d1; else ppe_inventory_change = .;
  label ppe_inventory_change = "Change in PPE and inventory";
  drop _:;
run;
```

### R

```r
# Change in PPE and inventory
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
    ppe_inventory_change = (ppegt - prev(ppegt, fyear) + invt - prev(invt, fyear)) / na_if(prev(at, fyear), 0)
  ) |>
  ungroup()
```

### Python

```python
# Change in PPE and inventory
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

df["ppe_inventory_change"] = (df["ppegt"] - prev("ppegt") + df["invt"] - prev("invt")) / prev("at").where(lambda s: s != 0)
```

### SQL

```sql
-- Change in PPE and inventory
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("ppegt" - first_value("ppegt") over back1 + "invt" - first_value("invt") over back1) / nullif(first_value("at") over back1, 0) as "ppe_inventory_change"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [lyandres2008] Lyandres, Sun and Zhang (2008). The New Issues Puzzle: Testing the Investment-Based Explanation. *Review of Financial Studies*. doi:10.1093/rfs/hhm058
