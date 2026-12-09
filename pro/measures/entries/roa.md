---
id: roa
name: Return on assets
area: Profitability
table: compustat.funda
fields: [ib, at]
aliases: [roa, return_on_assets]
summary: Income before extraordinary items as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{roa} = \dfrac{\mathit{ib}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{roa} = \frac{\mathit{ib}}{\mathit{at}}$ | — |
| [common-lagged] | Over last year's assets: $\mathbf{roa\_lagged} = \frac{\mathit{ib}}{\mathit{at}_{t-1}}$ | — |
| [common-average] | Over average assets: $\mathbf{roa\_average} = \frac{\mathit{ib}}{\frac{\mathit{at} + \mathit{at}_{t-1}}{2}}$ | — |
| [common-operating] | Operating income before depreciation: $\mathbf{roa\_operating} = \frac{\mathit{oibdp}}{\mathit{at}}$ | — |
| [common-net] | Net income: $\mathbf{roa\_net} = \frac{\mathit{ni}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Falls back on net income less extraordinary items where income before extraordinary items is missing. | GlobalFactors/accounting_chars.sas (ni_x, ni_at) |

## Notes

- Assets are the year's end. Some papers divide by the assets of the year before, or the average of the two: the variants.
- Papers also differ in the income they take: before extraordinary items here, operating income before depreciation or net income in the variants.
- The definition is taken from frds Python package (framework branch), docs/measures/roa.md.

## Code

Follows: [common]

### Stata

```stata
* Return on assets
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double roa = ib / at
label variable roa "Return on assets"
```

### SAS

```sas
/* Return on assets */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then roa = ib / _d1; else roa = .;
  label roa = "Return on assets";
  drop _:;
run;
```

### R

```r
# Return on assets
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    roa = ib / na_if(at, 0)
  )
```

### Python

```python
# Return on assets
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["roa"] = df["ib"] / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Return on assets
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "ib" / nullif("at", 0) as "roa"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
