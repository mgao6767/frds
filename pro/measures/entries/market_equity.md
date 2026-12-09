---
id: market_equity
name: Market equity
area: Size
table: crsp.msf
fields: [prc, shrout]
aliases: [me, mktcap, mcap, mve, market_cap, size]
summary: The market value of a stock at the month's end, in millions of dollars.
choices: [Definition]
range: { min: 0 }
---

## Definition

$$
\mathbf{market\_equity} = \dfrac{\left|\mathit{prc}\right| \times \mathit{shrout}}{1000}
$$

## Variants in the literature

| Source | Definition | Where |
|---|---|---|
| [common] | As defined above: $\mathbf{market\_equity} = \frac{\left|\mathit{prc}\right| \times \mathit{shrout}}{1000}$ | — |

## Notes

- CRSP writes the price as a negative number when there was no trade and it is the average of bid and ask: take the absolute value.
- Shares are in thousands, so the product is in thousands of dollars: divide by 1,000 for millions.
- This is one share class. A firm with several has several PERMNOs: add them up by PERMCO for the firm's market equity.

## Code

Follows: [common]

### Stata

```stata
* Market equity
* From CRSP Monthly Stock File. Written by frds Measures.
gen double market_equity = abs(prc) * shrout / 1000
label variable market_equity "Market equity"
```

### SAS

```sas
/* Market equity */
/* From CRSP Monthly Stock File. Written by frds Measures. */
data msf;
  set msf;
  market_equity = abs(prc) * shrout / 1000;
  label market_equity = "Market equity";
run;
```

### R

```r
# Market equity
# From CRSP Monthly Stock File. Written by frds Measures.
library(dplyr)
df <- df |>
  mutate(
    market_equity = abs(prc) * shrout / 1000
  )
```

### Python

```python
# Market equity
# From CRSP Monthly Stock File. Written by frds Measures.
df["market_equity"] = df["prc"].abs() * df["shrout"] / 1000
```

### SQL

```sql
-- Market equity
-- From CRSP Monthly Stock File. Written by frds Measures.
select *, abs("prc") * "shrout" / 1000 as "market_equity"
from msf
```
