---
id: net_operating_assets
name: Net operating assets
area: Investment
table: compustat.funda
fields: [at, che, dlc, dltt, mib, pstk, ceq, gvkey, fyear]
aliases: [noa, noa_at]
summary: "Operating assets less operating liabilities, as a share of last year's total assets: how much of the balance sheet is past earnings not yet turned into cash."
choices: [Definition]
---

## Definition

$$
\mathbf{net\_operating\_assets} = \dfrac{\mathit{op\_assets} - \mathit{op\_liab}}{\mathit{at}_{t-1}}
$$

where

- Operating assets: $\mathbf{op\_assets} = \mathit{at} - \mathit{che}$
- Operating liabilities: $\mathbf{op\_liab} = \mathit{at} - \mathit{dlc} - \mathit{dltt} - \mathit{mib} - \mathit{pstk} - \mathit{ceq}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [common-zero] | Missing debt, minority interest and preferred stock as zero: $\mathbf{net\_operating\_assets\_zer} = \frac{\mathit{op\_assets} - \mathit{op\_liab}}{\mathit{at}_{t-1}}$, where $\mathbf{op\_assets} = \mathit{at} - \mathit{che}$, $\mathbf{op\_liab} = \mathit{at} - \left(\mathit{dlc}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{dltt}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{mib}\;\text{or}\;0\;\text{if missing}\right) - \left(\mathit{pstk}\;\text{or}\;0\;\text{if missing}\right) - \mathit{ceq}$ | — |
| [code:openap] | The same formula: The level of net operating assets in that file, with missing debt, minority interest and preferred stock as zero: the variant here. | Signals/LegacyStataCode/Predictors/dNoa.do |
| [code:openap] | Differs: Takes convertible debt in the place of debt in current liabilities, and leaves preferred stock in operating liabilities. | Signals/LegacyStataCode/Predictors/NOA.do |
| [code:jkp] | Differs: Also takes long-term investments (ivao) out of operating assets; operating liabilities are total liabilities less debt. | GlobalFactors/accounting_chars.sas (noa_x, noa_at) |

## Notes

- Operating liabilities are total assets less all that is financing: debt, minority interest, preferred stock and common equity.
- Minority interest and preferred stock are missing for some firms, and the measure with them: the variant takes them as zero.
- Divided by last year's assets: missing when the firm has no record for that year.

## Code

Follows: [common]

### Stata

```stata
* Net operating assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double op_assets = at - che
label variable op_assets "Operating assets"
gen double op_liab = at - dlc - dltt - mib - pstk - ceq
label variable op_liab "Operating liabilities"
gen double net_operating_assets = (op_assets - op_liab) / L.at
label variable net_operating_assets "Net operating assets"
drop _firm
```

### SAS

```sas
/* Net operating assets */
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
  op_assets = at - che;
  label op_assets = "Operating assets";
  op_liab = at - dlc - dltt - mib - pstk - ceq;
  label op_liab = "Operating liabilities";
  _e1 = lag(gvkey);
  _t1 = lag(fyear);
  _l1_at = lag(at);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_at = .;
  _d1 = _l1_at;
  if _d1 then net_operating_assets = (op_assets - op_liab) / _d1; else net_operating_assets = .;
  label net_operating_assets = "Net operating assets";
  drop _:;
run;
```

### R

```r
# Net operating assets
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
    op_assets = at - che,
    op_liab = at - dlc - dltt - mib - pstk - ceq,
    net_operating_assets = (op_assets - op_liab) / na_if(prev(at, fyear), 0)
  ) |>
  ungroup()
```

### Python

```python
# Net operating assets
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

df["op_assets"] = df["at"] - df["che"]
df["op_liab"] = df["at"] - df["dlc"] - df["dltt"] - df["mib"] - df["pstk"] - df["ceq"]
df["net_operating_assets"] = (df["op_assets"] - df["op_liab"]) / prev("at").where(lambda s: s != 0)
```

### SQL

```sql
-- Net operating assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, "at" - "che" as "op_assets"
  from records
),
     step2 as (
  select *, "at" - "dlc" - "dltt" - "mib" - "pstk" - "ceq" as "op_liab"
  from step1
)
select *, ("op_assets" - "op_liab") / nullif(first_value("at") over back1, 0) as "net_operating_assets"
from step2
window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
```

## References

- [hirshleifer2004] Hirshleifer, Hou, Teoh and Zhang (2004). Do investors overvalue firms with bloated balance sheets? *Journal of Accounting and Economics*. doi:10.1016/j.jacceco.2004.10.002
