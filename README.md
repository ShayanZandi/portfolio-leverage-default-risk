# Portfolio choice when borrowing costs more than lending

*Course project, Jönköping University · Advanced Security Markets · 2026 · Group project*

How should an investor split money across five stocks when borrowing is more expensive than lending, and how much default risk does borrowing add?

![Efficient frontier with two interest rates, and default probability by leverage](figures/frontier_and_default.png)

The investor can lend at 3% and borrow at 6%. Short selling is not allowed, and no stock can exceed 30% of the risky portfolio.

## Findings

- **Lenders and borrowers should hold slightly different portfolios.** The best mix has an expected return of 13.0% for a lender and 13.1% for a borrower. The 30% cap binds for the same two stocks in both.
- **Default risk is tiny at moderate leverage, then climbs quickly.** This assumes a fixed payment of 0.5 per krona of own wealth:

| Wealth in risky portfolio | Expected return | Standard deviation | Probability of default |
|---|---|---|---|
| 0.8x | 11.0% | 8.5% | – |
| 1.5x | 16.7% | 16.1% | 0.002% |
| 2.0x | 20.2% | 21.5% | 0.055% |

## Limits

Returns are assumed to be normal, which understates extreme losses. The expected returns and covariances were given in the assignment, not estimated.

## What changed since the coursework

The submitted report gave default probabilities of 0.15% and 2.53%. It compared a threshold for the risky portfolio with the mean and spread of the leveraged portfolio. This version uses the risky portfolio for both. It also finds the best portfolios directly instead of picking them from a 21-point grid, which moves the other figures slightly.

## Run it

```
pip install -r requirements.txt
python portfolio.py
```

**Authors:** Shayan Gharayaghzandi and Sefer Mosayyebzadeh
