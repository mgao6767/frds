---
id: tobin_q
name: Tobin's Q
area: Valuation
table: compustat.funda
fields: [at, prcc_c, csho, ceq, txdb]
aliases: [q, tobinq, tobins_q, tobin_q, mtb_assets]
summary: The market value of assets over their book value, where the market value is book assets plus the market value of common equity, less its book value and deferred taxes.
choices: [Definition]
---

## Definition

$$
\mathbf{tobin\_q} = \dfrac{\mathit{at} + \mathit{prcc\_c} \times \mathit{csho} - \mathit{ceq} - \mathit{txdb}}{\mathit{at}}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{tobin\_q} = \frac{\mathit{at} + \mathit{prcc\_c} \times \mathit{csho} - \mathit{ceq} - \mathit{txdb}}{\mathit{at}}$ | — |
| [common-txdb0] | Missing deferred taxes as zero: $\mathbf{tobin\_q\_txdb0} = \frac{\mathit{at} + \mathit{prcc\_c} \times \mathit{csho} - \mathit{ceq} - \left(\mathit{txdb}\;\text{or}\;0\;\text{if missing}\right)}{\mathit{at}}$ | — |
| [common-simple] | Without deferred taxes: $\mathbf{tobin\_q\_simple} = \frac{\mathit{at} + \mathit{prcc\_f} \times \mathit{csho} - \mathit{ceq}}{\mathit{at}}$ | — |
| [common-package] | Book equity as in the frds Python package: $\mathbf{tobin\_q\_package} = \frac{\mathit{at} + \mathit{prcc\_c} \times \mathit{csho} - \mathit{be}}{\mathit{at}}$, where $\mathbf{pref} = \left(\mathit{pstkrv}\;\text{or}\;\left(\mathit{pstkl}\;\text{or}\;\mathit{pstk}\;\text{if missing}\right)\;\text{if missing}\right)$, $\mathbf{be} = \mathit{seq} + \mathit{txdb} + \mathit{itcb} - \mathit{pref}$ | — |
| [code:openap] | The same formula: The Q inside the Kaplan-Zingales index: the same terms, with market equity from CRSP at the month's end in the place of the calendar year's closing price times shares. | Signals/LegacyStataCode/Placebos/KZ.do |

## Notes

- The share price is the calendar year's end, as in Gompers, Ishii and Metrick (2003), so firms with different fiscal years are valued on one date.
- Deferred taxes are missing for many firms, and the measure with them. Many papers take missing deferred taxes as zero: the variant.
- The simple variant leaves deferred taxes out and takes the fiscal year's price; it is often called market to book of assets.
- The frds Python package took book equity as stockholders' equity plus deferred taxes and investment tax credit, less preferred stock at its redemption, liquidating or carrying value, whichever is there first: the last variant.
- The definition is taken from frds Python package (framework branch), docs/measures/tobin_q.md, for the definition quoted from Gompers, Ishii and Metrick; the package's own formula is the last variant.

## Code

Follows: [common]

### Stata

```stata
* Tobin's Q
* From Compustat Fundamentals Annual. Written by frds Measures.
* The standard records: industrial format, standardised, domestic, consolidated.
keep if indfmt == "INDL" & datafmt == "STD" & popsrc == "D" & consol == "C"
gen double tobin_q = (at + prcc_c * csho - ceq - txdb) / at
label variable tobin_q "Tobin's Q"
```

### SAS

```sas
/* Tobin's Q */
/* From Compustat Fundamentals Annual. Written by frds Measures. */
/* The standard records: industrial format, standardised, domestic, consolidated. */
data funda;
  set funda;
  where indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C";
run;
data funda;
  set funda;
  _d1 = at;
  if _d1 then tobin_q = (at + prcc_c * csho - ceq - txdb) / _d1; else tobin_q = .;
  label tobin_q = "Tobin's Q";
  drop _:;
run;
```

### R

```r
# Tobin's Q
# From Compustat Fundamentals Annual. Written by frds Measures.
library(dplyr)
# The standard records: industrial format, standardised, domestic, consolidated.
df <- df |> filter(indfmt == "INDL", datafmt == "STD", popsrc == "D", consol == "C")

df <- df |>
  mutate(
    tobin_q = (at + prcc_c * csho - ceq - txdb) / na_if(at, 0)
  )
```

### Python

```python
# Tobin's Q
# From Compustat Fundamentals Annual. Written by frds Measures.
# The standard records: industrial format, standardised, domestic, consolidated.
df = df[(df["indfmt"] == "INDL") & (df["datafmt"] == "STD") & (df["popsrc"] == "D") & (df["consol"] == "C")].copy()

df["tobin_q"] = (df["at"] + df["prcc_c"] * df["csho"] - df["ceq"] - df["txdb"]) / df["at"].where(lambda s: s != 0)
```

### SQL

```sql
-- Tobin's Q
-- From Compustat Fundamentals Annual. Written by frds Measures.
-- The standard records: industrial format, standardised, domestic, consolidated.
select *, ("at" + "prcc_c" * "csho" - "ceq" - "txdb") / nullif("at", 0) as "tobin_q"
from funda
where "indfmt" = 'INDL' and "datafmt" = 'STD' and "popsrc" = 'D' and "consol" = 'C'
```

## References

- [gompers2003] Gompers, Ishii and Metrick (2003). Corporate Governance and Equity Prices. *Quarterly Journal of Economics*. doi:10.1162/00335530360535162
  Appendix 2, following Kaplan and Zingales (1997).
- [kaplan1997] Kaplan and Zingales (1997). Do Investment-Cash Flow Sensitivities Provide Useful Measures of Financing Constraints? *Quarterly Journal of Economics*. doi:10.1162/003355397555163
