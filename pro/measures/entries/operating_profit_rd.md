---
id: operating_profit_rd
name: Operating profitability before R&D
area: Profitability
table: compustat.funda
fields: [revt, cogs, xsga, xrd, at]
aliases: [operprofrd, op_at, opa]
summary: Revenue less cost of goods sold and selling and administrative expenses, with research and development added back, as a share of total assets.
choices: [Definition]
---

## Definition

$$
\mathbf{operating\_profit\_rd} = \dfrac{\mathit{revt} - \mathit{cogs} - \mathit{xsga} + \left(\mathit{xrd}\;\text{or}\;0\;\text{if missing}\right)}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{operating\_profit\_rd} = \frac{\mathit{revt} - \mathit{cogs} - \mathit{xsga} + \left(\mathit{xrd}\;\text{or}\;0\;\text{if missing}\right)}{\mathit{at}}$ | — |
| [code:openap] | The same formula: Keeps ordinary common shares, drops financial firms and firms with missing market equity or common equity. | Signals/LegacyStataCode/Predictors/OperProfRD.do |
| [code:jkp] | Differs: Operating income before depreciation (ebitda first) plus research and development. | GlobalFactors/accounting_chars.sas (op_x, op_at) |

## Notes

- Compustat's selling and administrative expenses include research and development, which is added back: missing research and development is taken as zero.

## Code

Follows: [common]

### Stata

```stata
* Operating profitability before R&D
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double operating_profit_rd = (revt - cogs - xsga + cond(missing(xrd), 0, xrd)) / at
label variable operating_profit_rd "Operating profitability before R&D"
```

### SAS

```sas
/* Operating profitability before R&D */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then operating_profit_rd = (revt - cogs - xsga + coalesce(xrd, 0)) / _d1; else operating_profit_rd = .;
  label operating_profit_rd = "Operating profitability before R&D";
  drop _:;
run;
```

### R

```r
# Operating profitability before R&D
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    operating_profit_rd = (revt - cogs - xsga + coalesce(xrd, 0)) / na_if(at, 0)
  )
```

### Python

```python
# Operating profitability before R&D
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["operating_profit_rd"] = (df["revt"] - df["cogs"] - df["xsga"] + df["xrd"].fillna(0)) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Operating profitability before R&D
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("revt" - "cogs" - "xsga" + coalesce("xrd", 0)) / nullif("at", 0) as "operating_profit_rd"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [ball2015] Ball, Gerakos, Linnainmaa and Nikolaev (2015). Deflating profitability. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2015.02.004
- [ball2016] Ball, Gerakos, Linnainmaa and Nikolaev (2016). Accruals, cash flows, and operating profitability in the cross section of stock returns. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2016.03.002
  The paper the code read against credits for this measure.
