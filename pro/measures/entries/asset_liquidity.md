---
id: asset_liquidity
name: Asset liquidity
area: Assets
table: compustat.funda
fields: [che, act, at, intan, gvkey, fyear]
aliases: [aliq_at, assetliquidity, liquidity_score]
summary: "How readily the firm's assets could be sold: cash in full, three quarters of other current assets and half of tangible fixed assets, as a share of last year's total assets."
choices: [Definition]
---

## Definition

$$
\mathbf{asset\_liquidity} = \dfrac{\mathit{che} + 0.75 \times \left(\mathit{act} - \mathit{che}\right) + 0.5 \times \left(\mathit{at} - \mathit{act} - \left(\mathit{intan}\;\text{or}\;0\;\text{if missing}\right)\right)}{\mathit{at}_{t-1}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{asset\_liquidity} = \frac{\mathit{che} + 0.75 \times \left(\mathit{act} - \mathit{che}\right) + 0.5 \times \left(\mathit{at} - \mathit{act} - \left(\mathit{intan}\;\text{or}\;0\;\text{if missing}\right)\right)}{\mathit{at}_{t-1}}$ | — |
| [common-goodwill] | Goodwill also left out: $\mathbf{asset\_liquidity\_goodwill} = \frac{\mathit{che} + 0.75 \times \left(\mathit{act} - \mathit{che}\right) + 0.5 \times \left(\mathit{at} - \mathit{act} - \left(\mathit{gdwl}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{intan}\;\text{or}\;0\;\text{if missing}\right)\right)}{\mathit{at}_{t-1}}$ | — |
| [code:jkp] | The same formula: Current assets and assets fall back on sums of their parts where missing; missing where last year's assets are zero or less. | GlobalFactors/accounting_chars.sas (aliq_x, aliq_at) |
| [code:openap] | Differs: Takes goodwill out as well as intangibles: the variant here. | Signals/LegacyStataCode/Placebos/AssetLiquidityBook.do |

## Notes

- Intangible assets count for nothing. Compustat's intangibles include goodwill, so taking goodwill out as well, as one of the published codes does, takes it out twice: the variant.

## Code

Follows: [common]

### Stata

```stata
* Asset liquidity
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double asset_liquidity = (che + 0.75 * (act - che) + 0.5 * (at - act - cond(missing(intan), 0, intan))) / L.at
label variable asset_liquidity "Asset liquidity"
drop _firm
```

### SAS

```sas
/* Asset liquidity */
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
  _d1 = _l1_at;
  if _d1 then asset_liquidity = (che + 0.75 * (act - che) + 0.5 * (at - act - coalesce(intan, 0))) / _d1; else asset_liquidity = .;
  label asset_liquidity = "Asset liquidity";
  drop _:;
run;
```

### R

```r
# Asset liquidity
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
    asset_liquidity = (che + 0.75 * (act - che) + 0.5 * (at - act - coalesce(intan, 0))) / na_if(prev(at, fyear), 0)
  ) |>
  ungroup()
```

### Python

```python
# Asset liquidity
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

df["asset_liquidity"] = (df["che"] + 0.75 * (df["act"] - df["che"]) + 0.5 * (df["at"] - df["act"] - df["intan"].fillna(0))) / prev("at").where(lambda s: s != 0)
```

### SQL

```sql
-- Asset liquidity
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("che" + 0.75 * ("act" - "che") + 0.5 * ("at" - "act" - coalesce("intan", 0))) / nullif(first_value("at") over back1, 0) as "asset_liquidity"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [ortizmolina2014] Ortiz-Molina and Phillips (2014). Real Asset Illiquidity and the Cost of Capital. *Journal of Financial and Quantitative Analysis*. doi:10.1017/s0022109014000210
