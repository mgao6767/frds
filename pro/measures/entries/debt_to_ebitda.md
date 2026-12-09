---
id: debt_to_ebitda
name: Debt to EBITDA
area: Capital structure
table: compustat.funda
fields: [dltt, dlc, oibdp]
aliases: [debt_ebitda, leverage_multiple]
summary: Long-term debt plus debt in current liabilities, over operating income before depreciation.
choices: [Definition]
---

## Definition

$$
\mathbf{debt\_to\_ebitda} = \dfrac{\mathit{dltt} + \mathit{dlc}}{\mathit{oibdp}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{debt\_to\_ebitda} = \frac{\mathit{dltt} + \mathit{dlc}}{\mathit{oibdp}}$ | — |
| [code:jkp] | Differs: The inverse: operating income before depreciation over debt. | GlobalFactors/accounting_chars.sas (ebitda_x, debt_x, ebitda_debt) |

## Notes

- The leverage multiple of loan covenants. Negative where operating income is, where it has no meaning.

## Code

Follows: [common]

### Stata

```stata
* Debt to EBITDA
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double debt_to_ebitda = (dltt + dlc) / oibdp
label variable debt_to_ebitda "Debt to EBITDA"
```

### SAS

```sas
/* Debt to EBITDA */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = oibdp;
  if _d1 then debt_to_ebitda = (dltt + dlc) / _d1; else debt_to_ebitda = .;
  label debt_to_ebitda = "Debt to EBITDA";
  drop _:;
run;
```

### R

```r
# Debt to EBITDA
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    debt_to_ebitda = (dltt + dlc) / na_if(oibdp, 0)
  )
```

### Python

```python
# Debt to EBITDA
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["debt_to_ebitda"] = (df["dltt"] + df["dlc"]) / df["oibdp"].where(lambda s: s != 0)
```

### SQL

```sql
-- Debt to EBITDA
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("dltt" + "dlc") / nullif("oibdp", 0) as "debt_to_ebitda"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
