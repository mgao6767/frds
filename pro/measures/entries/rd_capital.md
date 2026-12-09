---
id: rd_capital
name: R&D capital
area: Investment
table: compustat.funda
fields: [xrd, at, gvkey, fyear]
aliases: [rdcap, rd5_at, rdc]
summary: Research and development of the last five years, each year's worth a fifth less than the year after, as a share of total assets.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{rd\_capital} = \dfrac{\mathit{xrd} + 0.8 \times \mathit{xrd}_{t-1} + 0.6 \times \mathit{xrd}_{t-2} + 0.4 \times \mathit{xrd}_{t-3} + 0.2 \times \mathit{xrd}_{t-4}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{rd\_capital} = \frac{\mathit{xrd} + 0.8 \times \mathit{xrd}_{t-1} + 0.6 \times \mathit{xrd}_{t-2} + 0.4 \times \mathit{xrd}_{t-3} + 0.2 \times \mathit{xrd}_{t-4}}{\mathit{at}}$ | — |
| [common-zero] | Missing R&D as zero: $\mathbf{rd\_capital\_zero} = \frac{\left(\mathit{xrd}\;\text{or}\;0\;\text{if missing}\right) + 0.8 \times \left(\mathit{xrd}_{t-1}\;\text{or}\;0\;\text{if missing}\right) + 0.6 \times \left(\mathit{xrd}_{t-2}\;\text{or}\;0\;\text{if missing}\right) + 0.4 \times \left(\mathit{xrd}_{t-3}\;\text{or}\;0\;\text{if missing}\right) + 0.2 \times \left(\mathit{xrd}_{t-4}\;\text{or}\;0\;\text{if missing}\right) + 0 \times \mathit{at}_{t-4}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (rd5_at) |
| [code:openap] | The same formula: Takes missing research and development as zero: the variant here. Missing before 1980 and for all but the smallest third of firms by market equity. | Signals/LegacyStataCode/Predictors/RDcap.do |

## Notes

- Research and development written off over five years in a straight line.
- Needs five years of the firm. The variant takes missing research and development as zero, and still needs the firm's record of four years before.

## Code

Follows: [common]

### Stata

```stata
* R&D capital
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double rd_capital = (xrd + 0.8 * L.xrd + 0.6 * L2.xrd + 0.4 * L3.xrd + 0.2 * L4.xrd) / at
label variable rd_capital "R&D capital"
drop _firm
```

### SAS

```sas
/* R&D capital */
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
  _l1_xrd = lag(xrd);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_xrd = .;
  _e2 = lag2(gvkey);
  _t2 = lag2(fyear);
  _l2_xrd = .;
  _c1 = lag(xrd);
  if _e1 = gvkey and _t1 = fyear - 2 then _l2_xrd = _c1;
  _c2 = lag2(xrd);
  if _e2 = gvkey and _t2 = fyear - 2 then _l2_xrd = _c2;
  _e3 = lag3(gvkey);
  _t3 = lag3(fyear);
  _l3_xrd = .;
  _c3 = lag(xrd);
  if _e1 = gvkey and _t1 = fyear - 3 then _l3_xrd = _c3;
  _c4 = lag2(xrd);
  if _e2 = gvkey and _t2 = fyear - 3 then _l3_xrd = _c4;
  _c5 = lag3(xrd);
  if _e3 = gvkey and _t3 = fyear - 3 then _l3_xrd = _c5;
  _e4 = lag4(gvkey);
  _t4 = lag4(fyear);
  _l4_xrd = .;
  _c6 = lag(xrd);
  if _e1 = gvkey and _t1 = fyear - 4 then _l4_xrd = _c6;
  _c7 = lag2(xrd);
  if _e2 = gvkey and _t2 = fyear - 4 then _l4_xrd = _c7;
  _c8 = lag3(xrd);
  if _e3 = gvkey and _t3 = fyear - 4 then _l4_xrd = _c8;
  _c9 = lag4(xrd);
  if _e4 = gvkey and _t4 = fyear - 4 then _l4_xrd = _c9;
  _d10 = at;
  if _d10 then rd_capital = (xrd + 0.8 * _l1_xrd + 0.6 * _l2_xrd + 0.4 * _l3_xrd + 0.2 * _l4_xrd) / _d10; else rd_capital = .;
  label rd_capital = "R&D capital";
  drop _:;
run;
```

### R

```r
# R&D capital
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
    rd_capital = (xrd + 0.8 * prev(xrd, fyear) + 0.6 * prev(xrd, fyear, 2) + 0.4 * prev(xrd, fyear, 3) + 0.2 * prev(xrd, fyear, 4)) / na_if(at, 0)
  ) |>
  ungroup()
```

### Python

```python
# R&D capital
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

df["rd_capital"] = (df["xrd"] + 0.8 * prev("xrd") + 0.6 * prev("xrd", 2) + 0.4 * prev("xrd", 3) + 0.2 * prev("xrd", 4)) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- R&D capital
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
)
select *, ("xrd" + 0.8 * first_value("xrd") over back1 + 0.6 * first_value("xrd") over back2 + 0.4 * first_value("xrd") over back3 + 0.2 * first_value("xrd") over back4) / nullif("at", 0) as "rd_capital"
from records
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding), back2 as (partition by "gvkey" order by "fyear" range between 2 preceding and 2 preceding), back3 as (partition by "gvkey" order by "fyear" range between 3 preceding and 3 preceding), back4 as (partition by "gvkey" order by "fyear" range between 4 preceding and 4 preceding)
```

## References

- [chan2001] Chan, Lakonishok and Sougiannis (2001). The Stock Market Valuation of Research and Development Expenditures. *Journal of Finance*. doi:10.1111/0022-1082.00411
- [li2011] Li (2011). Financial Constraints, R&D Investment, and Stock Returns. *Review of Financial Studies*. doi:10.1093/rfs/hhr043
  The paper the code read against credits for this measure.
