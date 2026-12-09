---
id: altman_z
name: Altman's Z-score
area: Distress
table: compustat.funda
fields: [act, lct, at, re, ni, xint, txt, prcc_f, csho, lt, revt]
aliases: [zscore, z_score, altman, altmanz]
summary: A weighted sum of five ratios (working capital, retained earnings, earnings before interest and taxes, market equity to liabilities, and sales) that is lower for firms nearer to bankruptcy.
choices: [Definition]
---

## Definition

$$
\mathbf{altman\_z} = 1.2 \times \mathit{wc} + 1.4 \times \mathit{ret\_earn} + 3.3 \times \mathit{ebit\_at} + 0.6 \times \mathit{mve\_lt} + \mathit{sales\_at}
$$

where

- Working capital over assets: $\mathbf{wc} = \frac{\mathit{act} - \mathit{lct}}{\mathit{at}}$
- Retained earnings over assets: $\mathbf{ret\_earn} = \frac{\mathit{re}}{\mathit{at}}$
- Earnings before interest and taxes over assets: $\mathbf{ebit\_at} = \frac{\mathit{ni} + \mathit{xint} + \mathit{txt}}{\mathit{at}}$
- Market equity over liabilities: $\mathbf{mve\_lt} = \frac{\mathit{prcc\_f} \times \mathit{csho}}{\mathit{lt}}$
- Sales over assets: $\mathbf{sales\_at} = \frac{\mathit{revt}}{\mathit{at}}$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above | — |
| [common-ebit] | Compustat's earnings before interest and taxes: $\mathbf{altman\_z\_ebit} = 1.2 \times \mathit{wc} + 1.4 \times \mathit{ret\_earn} + 3.3 \times \mathit{ebit\_at} + 0.6 \times \mathit{mve\_lt} + \mathit{sales\_at}$, where $\mathbf{wc} = \frac{\mathit{act} - \mathit{lct}}{\mathit{at}}$, $\mathbf{ret\_earn} = \frac{\mathit{re}}{\mathit{at}}$, $\mathbf{ebit\_at} = \frac{\mathit{ebit}}{\mathit{at}}$, $\mathbf{mve\_lt} = \frac{\mathit{prcc\_f} \times \mathit{csho}}{\mathit{lt}}$, $\mathbf{sales\_at} = \frac{\mathit{revt}}{\mathit{at}}$ | — |
| [code:openap] | The same formula: Market equity is CRSP's. Sets the measure to missing for SIC codes 4000 to 4999 and above 5999. That code's data first takes as zero, where missing: current assets and current liabilities. | Signals/LegacyStataCode/Placebos/ZScore.do |
| [code:jkp] | Differs: The same weights, with operating income before depreciation in the place of earnings before interest and taxes. | GlobalFactors/char_macros.sas (altman_z) |

## Notes

- The weights are as both published codes write them, with a weight of one on sales over assets.
- Earnings before interest and taxes are net income plus interest and taxes, as in the code read against; the variant takes Compustat's own item.
- Market equity is the fiscal year's closing price times shares outstanding, from Compustat. The published codes take it from CRSP.
- Made for manufacturers: papers leave out financial firms and utilities.

## Code

Follows: [common]

### Stata

```stata
* Altman's Z-score
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double wc = (act - lct) / at
label variable wc "Working capital over assets"
gen double ret_earn = re / at
label variable ret_earn "Retained earnings over assets"
gen double ebit_at = (ni + xint + txt) / at
label variable ebit_at "Earnings before interest and taxes over assets"
gen double mve_lt = prcc_f * csho / lt
label variable mve_lt "Market equity over liabilities"
gen double sales_at = revt / at
label variable sales_at "Sales over assets"
gen double altman_z = 1.2 * wc + 1.4 * ret_earn + 3.3 * ebit_at + 0.6 * mve_lt + sales_at
label variable altman_z "Altman's Z-score"
```

### SAS

```sas
/* Altman's Z-score */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then wc = (act - lct) / _d1; else wc = .;
  label wc = "Working capital over assets";
  _d2 = at;
  if _d2 then ret_earn = re / _d2; else ret_earn = .;
  label ret_earn = "Retained earnings over assets";
  _d3 = at;
  if _d3 then ebit_at = (ni + xint + txt) / _d3; else ebit_at = .;
  label ebit_at = "Earnings before interest and taxes over assets";
  _d4 = lt;
  if _d4 then mve_lt = prcc_f * csho / _d4; else mve_lt = .;
  label mve_lt = "Market equity over liabilities";
  _d5 = at;
  if _d5 then sales_at = revt / _d5; else sales_at = .;
  label sales_at = "Sales over assets";
  altman_z = 1.2 * wc + 1.4 * ret_earn + 3.3 * ebit_at + 0.6 * mve_lt + sales_at;
  label altman_z = "Altman's Z-score";
  drop _:;
run;
```

### R

```r
# Altman's Z-score
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    wc = (act - lct) / na_if(at, 0),
    ret_earn = re / na_if(at, 0),
    ebit_at = (ni + xint + txt) / na_if(at, 0),
    mve_lt = prcc_f * csho / na_if(lt, 0),
    sales_at = revt / na_if(at, 0),
    altman_z = 1.2 * wc + 1.4 * ret_earn + 3.3 * ebit_at + 0.6 * mve_lt + sales_at
  )
```

### Python

```python
# Altman's Z-score
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["wc"] = (df["act"] - df["lct"]) / df["at"].where(lambda s: s != 0)
df["ret_earn"] = df["re"] / df["at"].where(lambda s: s != 0)
df["ebit_at"] = (df["ni"] + df["xint"] + df["txt"]) / df["at"].where(lambda s: s != 0)
df["mve_lt"] = df["prcc_f"] * df["csho"] / df["lt"].where(lambda s: s != 0)
df["sales_at"] = df["revt"] / df["at"].where(lambda s: s != 0)
df["altman_z"] = 1.2 * df["wc"] + 1.4 * df["ret_earn"] + 3.3 * df["ebit_at"] + 0.6 * df["mve_lt"] + df["sales_at"]
```

### SQL

```sql
-- Altman's Z-score
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
with step1 as (
  select *, ("act" - "lct") / nullif("at", 0) as "wc"
  from funda
  where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
),
     step2 as (
  select *, "re" / nullif("at", 0) as "ret_earn"
  from step1
),
     step3 as (
  select *, ("ni" + "xint" + "txt") / nullif("at", 0) as "ebit_at"
  from step2
),
     step4 as (
  select *, "prcc_f" * "csho" / nullif("lt", 0) as "mve_lt"
  from step3
),
     step5 as (
  select *, "revt" / nullif("at", 0) as "sales_at"
  from step4
)
select *, 1.2 * "wc" + 1.4 * "ret_earn" + 3.3 * "ebit_at" + 0.6 * "mve_lt" + "sales_at" as "altman_z"
from step5
```

## References

- [altman1968] Altman (1968). Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy. *Journal of Finance*. doi:10.1111/j.1540-6261.1968.tb00843.x
- [dichev1998] Dichev (1998). Is the Risk of Bankruptcy a Systematic Risk? *Journal of Finance*. doi:10.1111/0022-1082.00046
  The score as a measure of bankruptcy risk in returns.
