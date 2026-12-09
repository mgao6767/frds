---
id: rd_intensity
name: R&D intensity
area: Investment
table: compustat.funda
fields: [xrd, sale]
aliases: [rd, rnd, rd_sale, xrd_sale, rdint, rd_intensity]
summary: Research and development expense as a share of sales.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{rd\_intensity} = \dfrac{\mathit{xrd}}{\mathit{sale}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{rd\_intensity} = \frac{\mathit{xrd}}{\mathit{sale}}$ | — |
| [common-zero] | Missing R&D as zero: $\mathbf{rd\_intensity\_zero} = \frac{\left(\mathit{xrd}\;\text{or}\;0\;\text{if missing}\right)}{\mathit{sale}}$ | — |
| [common-assets] | Over assets: $\mathbf{rd\_intensity\_assets} = \frac{\mathit{xrd}}{\mathit{at}}$ | — |
| [code:jkp] | The same formula: Sales fall back on revenue where missing. Research and development over assets is the last variant here. | GlobalFactors/accounting_chars.sas (rd_sale, rd_at) |
| [code:openap] | Differs: Of the year before, with zero set to missing. | Signals/LegacyStataCode/Placebos/rd_sale.do |

## Notes

- R&D is missing for most firms, which report none. Many papers take missing R&D as zero: the variant. The two give very different samples, so say which is used.
- Some papers divide by assets instead of sales.
- Very large for firms with little revenue yet, such as young drug developers.

## Code

Follows: [common]

### Stata

```stata
* R&D intensity
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double rd_intensity = xrd / sale
label variable rd_intensity "R&D intensity"
```

### SAS

```sas
/* R&D intensity */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = sale;
  if _d1 then rd_intensity = xrd / _d1; else rd_intensity = .;
  label rd_intensity = "R&D intensity";
  drop _:;
run;
```

### R

```r
# R&D intensity
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    rd_intensity = xrd / na_if(sale, 0)
  )
```

### Python

```python
# R&D intensity
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["rd_intensity"] = df["xrd"] / df["sale"].where(lambda s: s != 0)
```

### SQL

```sql
-- R&D intensity
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, "xrd" / nullif("sale", 0) as "rd_intensity"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```
