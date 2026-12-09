---
id: operating_profit_equity
name: Operating profitability (to equity)
area: Profitability
table: compustat.funda
fields: [revt, cogs, xsga, xint, ceq]
aliases: [operprof, ope_be, op, rmw_char]
summary: Revenue less cost of goods sold, selling and administrative expenses and interest, as a share of common equity.
choices: [Definition]
---

## Definition

$$
\mathbf{operating\_profit\_equity} = \dfrac{\mathit{revt} - \mathit{cogs} - \mathit{xsga} - \mathit{xint}}{\mathit{ceq}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{operating\_profit\_equity} = \frac{\mathit{revt} - \mathit{cogs} - \mathit{xsga} - \mathit{xint}}{\mathit{ceq}}$ | — |
| [code:openap] | The same formula: Sets the measure to missing for the smallest third of firms by market equity. | Signals/LegacyStataCode/Predictors/OperProf.do |
| [code:jkp] | Differs: Operating income before depreciation less interest, over book equity with deferred taxes and less preferred stock. | GlobalFactors/accounting_chars.sas (ope_x, ope_be) |

## Notes

- The profitability behind the profitability factor of the five-factor model.
- Fama and French divide by book equity with deferred taxes and less preferred stock; the code read against divides by common equity, as here.
- Common equity can be negative, and near zero it makes the ratio very large.

## Code

Follows: [common]

### Stata

```stata
* Operating profitability (to equity)
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double operating_profit_equity = (revt - cogs - xsga - xint) / ceq
label variable operating_profit_equity "Operating profitability (to equity)"
```

### SAS

```sas
/* Operating profitability (to equity) */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = ceq;
  if _d1 then operating_profit_equity = (revt - cogs - xsga - xint) / _d1; else operating_profit_equity = .;
  label operating_profit_equity = "Operating profitability (to equity)";
  drop _:;
run;
```

### R

```r
# Operating profitability (to equity)
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    operating_profit_equity = (revt - cogs - xsga - xint) / na_if(ceq, 0)
  )
```

### Python

```python
# Operating profitability (to equity)
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["operating_profit_equity"] = (df["revt"] - df["cogs"] - df["xsga"] - df["xint"]) / df["ceq"].where(lambda s: s != 0)
```

### SQL

```sql
-- Operating profitability (to equity)
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("revt" - "cogs" - "xsga" - "xint") / nullif("ceq", 0) as "operating_profit_equity"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [fama2006] Fama and French (2006). Profitability, investment and average returns. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2005.09.009
- [fama2015] Fama and French (2015). A five-factor asset pricing model. *Journal of Financial Economics*. doi:10.1016/j.jfineco.2014.10.010
