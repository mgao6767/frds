---
id: kz_index
name: Kaplan-Zingales index
area: Financial constraints
table: compustat.funda
fields: [ib, dp, ppent, at, prcc_f, csho, ceq, txdb, dltt, dlc, seq, dvc, dvp, che, gvkey, fyear]
aliases: [kz, kzindex, kaplan_zingales]
summary: A weighted sum of cash flow, Tobin's Q, leverage, dividends and cash that is higher for firms that look more financially constrained.
choices: [Definition]
---

## Definition

$$
\mathbf{kz\_index} = -1.002 \times \mathit{cash\_flow} + 0.283 \times \mathit{q} + 3.139 \times \mathit{leverage} - 39.368 \times \mathit{dividends} - 1.315 \times \mathit{cash}
$$

where

- Cash flow over last year's capital: $\mathbf{cash\_flow} = \frac{\mathit{ib} + \mathit{dp}}{\mathit{ppent}_{t-1}}$
- Tobin's Q: $\mathbf{q} = \frac{\mathit{at} + \mathit{prcc\_f} \times \mathit{csho} - \mathit{ceq} - \mathit{txdb}}{\mathit{at}}$
- Debt over debt and equity: $\mathbf{leverage} = \frac{\mathit{dltt} + \mathit{dlc}}{\mathit{dltt} + \mathit{dlc} + \mathit{seq}}$
- Dividends over last year's capital: $\mathbf{dividends} = \frac{\mathit{dvc} + \mathit{dvp}}{\mathit{ppent}_{t-1}}$
- Cash over last year's capital: $\mathbf{cash} = \frac{\mathit{che}}{\mathit{ppent}_{t-1}}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [common-current] | Over the year's capital: $\mathbf{kz\_index\_current} = -1.002 \times \mathit{cash\_flow} + 0.283 \times \mathit{q} + 3.139 \times \mathit{leverage} - 39.368 \times \mathit{dividends} - 1.315 \times \mathit{cash}$, where $\mathbf{cash\_flow} = \frac{\mathit{ib} + \mathit{dp}}{\mathit{ppent}}$, $\mathbf{q} = \frac{\mathit{at} + \mathit{prcc\_f} \times \mathit{csho} - \mathit{ceq} - \mathit{txdb}}{\mathit{at}}$, $\mathbf{leverage} = \frac{\mathit{dltt} + \mathit{dlc}}{\mathit{dltt} + \mathit{dlc} + \mathit{seq}}$, $\mathbf{dividends} = \frac{\mathit{dvc} + \mathit{dvp}}{\mathit{ppent}}$, $\mathbf{cash} = \frac{\mathit{che}}{\mathit{ppent}}$ | — |
| [code:jkp] | Differs: The same weights and last year's capital; Q is with book equity that adds deferred taxes and takes preferred stock out, and dividends are total dividends. | GlobalFactors/char_macros.sas (kz_index) |
| [code:openap] | Differs: The same weights and parts, over this year's capital (the variant here), with CRSP's market equity. | Signals/LegacyStataCode/Placebos/KZ.do |

## Notes

- The five weights are the same in both published codes read against. Capital is net property, plant and equipment.
- The two codes differ on the year of capital: one divides by last year's (the standard here), the other by this year's (the variant).
- Market equity is the fiscal year's closing price times shares outstanding, from Compustat.
- Deferred taxes are missing for many firms, and the measure with them.

## Code

Follows: [common]

### Stata

```stata
* Kaplan-Zingales index
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
* A firm that changed its fiscal year end has two records in one fiscal year: the later is kept.
bysort gvkey fyear (datadate): keep if _n == _N
egen long _firm = group(gvkey)
xtset _firm fyear
gen double cash_flow = (ib + dp) / L.ppent
label variable cash_flow "Cash flow over last year's capital"
gen double q = (at + prcc_f * csho - ceq - txdb) / at
label variable q "Tobin's Q"
gen double leverage = (dltt + dlc) / (dltt + dlc + seq)
label variable leverage "Debt over debt and equity"
gen double dividends = (dvc + dvp) / L.ppent
label variable dividends "Dividends over last year's capital"
gen double cash = che / L.ppent
label variable cash "Cash over last year's capital"
gen double kz_index = -1.002 * cash_flow + 0.283 * q + 3.139 * leverage - 39.368 * dividends - 1.315 * cash
label variable kz_index "Kaplan-Zingales index"
drop _firm
```

### SAS

```sas
/* Kaplan-Zingales index */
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
  _l1_ppent = lag(ppent);
  if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_ppent = .;
  _d1 = _l1_ppent;
  if _d1 then cash_flow = (ib + dp) / _d1; else cash_flow = .;
  label cash_flow = "Cash flow over last year's capital";
  _d2 = at;
  if _d2 then q = (at + prcc_f * csho - ceq - txdb) / _d2; else q = .;
  label q = "Tobin's Q";
  _d3 = dltt + dlc + seq;
  if _d3 then leverage = (dltt + dlc) / _d3; else leverage = .;
  label leverage = "Debt over debt and equity";
  _d4 = _l1_ppent;
  if _d4 then dividends = (dvc + dvp) / _d4; else dividends = .;
  label dividends = "Dividends over last year's capital";
  _d5 = _l1_ppent;
  if _d5 then cash = che / _d5; else cash = .;
  label cash = "Cash over last year's capital";
  kz_index = -1.002 * cash_flow + 0.283 * q + 3.139 * leverage - 39.368 * dividends - 1.315 * cash;
  label kz_index = "Kaplan-Zingales index";
  drop _:;
run;
```

### R

```r
# Kaplan-Zingales index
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
    cash_flow = (ib + dp) / na_if(prev(ppent, fyear), 0),
    q = (at + prcc_f * csho - ceq - txdb) / na_if(at, 0),
    leverage = (dltt + dlc) / na_if(dltt + dlc + seq, 0),
    dividends = (dvc + dvp) / na_if(prev(ppent, fyear), 0),
    cash = che / na_if(prev(ppent, fyear), 0),
    kz_index = -1.002 * cash_flow + 0.283 * q + 3.139 * leverage - 39.368 * dividends - 1.315 * cash
  ) |>
  ungroup()
```

### Python

```python
# Kaplan-Zingales index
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

df["cash_flow"] = (df["ib"] + df["dp"]) / prev("ppent").where(lambda s: s != 0)
df["q"] = (df["at"] + df["prcc_f"] * df["csho"] - df["ceq"] - df["txdb"]) / df["at"].where(lambda s: s != 0)
df["leverage"] = (df["dltt"] + df["dlc"]) / (df["dltt"] + df["dlc"] + df["seq"]).where(lambda s: s != 0)
df["dividends"] = (df["dvc"] + df["dvp"]) / prev("ppent").where(lambda s: s != 0)
df["cash"] = df["che"] / prev("ppent").where(lambda s: s != 0)
df["kz_index"] = -1.002 * df["cash_flow"] + 0.283 * df["q"] + 3.139 * df["leverage"] - 39.368 * df["dividends"] - 1.315 * df["cash"]
```

### SQL

```sql
-- Kaplan-Zingales index
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with records as (
  select *
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
  qualify row_number() over (partition by "gvkey", "fyear" order by "datadate" desc) = 1
),
     step1 as (
  select *, ("ib" + "dp") / nullif(first_value("ppent") over back1, 0) as "cash_flow"
  from records
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step2 as (
  select *, ("at" + "prcc_f" * "csho" - "ceq" - "txdb") / nullif("at", 0) as "q"
  from step1
),
     step3 as (
  select *, ("dltt" + "dlc") / nullif("dltt" + "dlc" + "seq", 0) as "leverage"
  from step2
),
     step4 as (
  select *, ("dvc" + "dvp") / nullif(first_value("ppent") over back1, 0) as "dividends"
  from step3
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
),
     step5 as (
  select *, "che" / nullif(first_value("ppent") over back1, 0) as "cash"
  from step4
  window back1 as (partition by "gvkey" order by "fyear" range between 1 preceding and 1 preceding)
)
select *, -1.002 * "cash_flow" + 0.283 * "q" + 3.139 * "leverage" - 39.368 * "dividends" - 1.315 * "cash" as "kz_index"
from step5
```

## References

- [lamont2001] Lamont, Polk and Saa-Requejo (2001). Financial Constraints and Stock Returns. *Review of Financial Studies*. doi:10.1093/rfs/14.2.529
- [kaplan1997] Kaplan and Zingales (1997). Do Investment-Cash Flow Sensitivities Provide Useful Measures of Financing Constraints? *Quarterly Journal of Economics*. doi:10.1162/003355397555163
