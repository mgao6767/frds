---
id: net_working_capital
name: Net working capital
area: Liquidity
table: compustat.funda
fields: [act, lct, at]
aliases: [nwc_at, nwc, wc_at]
summary: Current assets less current liabilities, as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{net\_working\_capital} = \dfrac{\mathit{act} - \mathit{lct}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{net\_working\_capital} = \frac{\mathit{act} - \mathit{lct}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Current assets, current liabilities and assets each fall back on a sum of their parts where missing. | GlobalFactors/accounting_chars.sas (nwc_x, nwc_at) |

## Code

Follows: [common]

### Stata

```stata
* Net working capital
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double net_working_capital = (act - lct) / at
label variable net_working_capital "Net working capital"
```

### SAS

```sas
/* Net working capital */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then net_working_capital = (act - lct) / _d1; else net_working_capital = .;
  label net_working_capital = "Net working capital";
  drop _:;
run;
```

### R

```r
# Net working capital
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    net_working_capital = (act - lct) / na_if(at, 0)
  )
```

### Python

```python
# Net working capital
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["net_working_capital"] = (df["act"] - df["lct"]) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Net working capital
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("act" - "lct") / nullif("at", 0) as "net_working_capital"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
