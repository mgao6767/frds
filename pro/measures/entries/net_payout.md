---
id: net_payout
name: Net payout
area: Payout
table: compustat.funda
fields: [dvt, prstkc, sstk, at]
aliases: [eqnpo_at, net_payout_at]
summary: Dividends plus stock bought back, less stock sold, as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{net\_payout} = \dfrac{\mathit{dvt} + \mathit{prstkc} - \mathit{sstk}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{net\_payout} = \frac{\mathit{dvt} + \mathit{prstkc} - \mathit{sstk}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Stock bought and stock sold each count as zero where one of them is missing. Assets fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (eqnpo_x, eqnpo_at) |

## Code

Follows: [common]

### Stata

```stata
* Net payout
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double net_payout = (dvt + prstkc - sstk) / at
label variable net_payout "Net payout"
```

### SAS

```sas
/* Net payout */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then net_payout = (dvt + prstkc - sstk) / _d1; else net_payout = .;
  label net_payout = "Net payout";
  drop _:;
run;
```

### R

```r
# Net payout
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    net_payout = (dvt + prstkc - sstk) / na_if(at, 0)
  )
```

### Python

```python
# Net payout
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["net_payout"] = (df["dvt"] + df["prstkc"] - df["sstk"]) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Net payout
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("dvt" + "prstkc" - "sstk") / nullif("at", 0) as "net_payout"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
