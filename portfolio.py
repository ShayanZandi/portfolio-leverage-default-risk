"""Optimal portfolios with different lending and borrowing rates, and default risk.

Group 24: Shayan Gharayaghzandi and Sefer Mosayyebzadeh.
Run from the repository root:  python portfolio.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
GREEN, RUST, GREY = "#14362c", "#bb4726", "#8a978f"

# Expected returns and covariance matrix assigned to the group
MU = np.array([0.1678, 0.1325, 0.1128, 0.1472, 0.1049])
SIGMA = np.array([
    [0.1195, 0.0118, 0.0002, 0.0070, 0.0106],
    [0.0118, 0.0639, 0.0055, 0.0183, -0.0226],
    [0.0002, 0.0055, 0.0399, -0.0094, -0.0072],
    [0.0070, 0.0183, -0.0094, 0.0385, -0.0061],
    [0.0106, -0.0226, -0.0072, -0.0061, 0.1035],
])
R_LEND, R_BORROW = 0.03, 0.06
MAX_WEIGHT = 0.30
PAYMENT = 0.5  # fixed payment due at the end of the period, per SEK of own wealth


def stats(w):
    return w @ MU, np.sqrt(w @ SIGMA @ w)


def solve(objective, extra=()):
    n = len(MU)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    res = minimize(objective, np.ones(n) / n, method="SLSQP", constraints=cons,
                   bounds=[(0, MAX_WEIGHT)] * n, options={"ftol": 1e-12, "maxiter": 500})
    return res.x if res.success else None


def min_variance(target):
    return solve(lambda w: w @ SIGMA @ w, [{"type": "eq", "fun": lambda w: w @ MU - target}])


def max_sharpe(rate):
    def negative_sharpe(w):
        ret, sd = stats(w)
        return -(ret - rate) / sd
    return solve(negative_sharpe)


def investor(x, risky_ret, risky_sd):
    """Return and risk when a share x of wealth is in the risky portfolio."""
    rate = R_LEND if x <= 1 else R_BORROW
    return x * risky_ret + (1 - x) * rate, x * risky_sd


def critical_return(x):
    """Risky-portfolio return below which the leveraged investor defaults."""
    return (R_BORROW * x + PAYMENT - (1 + R_BORROW)) / x


def main():
    lend, borrow = max_sharpe(R_LEND), max_sharpe(R_BORROW)
    for name, w in [("Lender", lend), ("Borrower", borrow)]:
        ret, sd = stats(w)
        print(f"{name}: weights {np.round(w, 4)}, return {ret:.4f}, sd {sd:.4f}")

    rows = []
    for x in (0.8, 1.5, 2.0):
        r_ret, r_sd = stats(lend if x <= 1 else borrow)
        ret, sd = investor(x, r_ret, r_sd)
        row = dict(share_in_risky=x, expected_return=ret, std_dev=sd)
        if x > 1:
            # The threshold applies to the risky portfolio itself, so its own mean
            # and standard deviation are used, not the leveraged ones.
            row["critical_return"] = critical_return(x)
            row["default_probability"] = norm.cdf(critical_return(x), r_ret, r_sd)
        rows.append(row)
    table = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    table.round(6).to_csv(ROOT / "results" / "investors.csv", index=False)
    print(table.round(6).to_string(index=False))

    points = [min_variance(t) for t in np.linspace(0.113, 0.146, 80)]
    frontier = np.array([stats(w) for w in points if w is not None])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    ax = axes[0]
    ax.plot(frontier[:, 1], frontier[:, 0], color=GREEN, lw=2.4)
    ax.plot(np.sqrt(np.diag(SIGMA)), MU, "o", color=GREY)
    for i, (sd, mu) in enumerate(zip(np.sqrt(np.diag(SIGMA)), MU)):
        ax.annotate(f"Asset {i + 1}", (sd, mu), xytext=(7, -3), textcoords="offset points", color="#55625b")
    (lr, ls), (br, bs) = stats(lend), stats(borrow)
    grid = np.array([0, ls])
    ax.plot(grid, R_LEND + (lr - R_LEND) / ls * grid, color=RUST, lw=1.6)
    grid = np.array([bs, 0.24])
    ax.plot(grid, R_BORROW + (br - R_BORROW) / bs * grid, color=RUST, lw=1.6, ls="--")
    for x, (r, s) in [(0.8, (lr, ls)), (1.5, (br, bs)), (2.0, (br, bs))]:
        ret, sd = investor(x, r, s)
        ax.plot(sd, ret, "D", color=RUST, ms=7)
        ax.annotate(f"x = {x:g}", (sd, ret), xytext=(-8, 8), textcoords="offset points", ha="right", color=RUST)
    ax.annotate("Lending 3%", (0.03, 0.058), xytext=(8, -6), textcoords="offset points", color=RUST)
    ax.annotate("Borrowing 6%", (0.2, 0.192), xytext=(8, -8), textcoords="offset points", color=RUST)
    ax.set(xlabel="Standard deviation", ylabel="Expected return", xlim=(0, 0.38), ylim=(0, 0.23))
    ax.set_title("Efficient frontier with two interest rates", loc="left")

    ax = axes[1]
    xs = np.linspace(1.05, 4, 200)
    ax.plot(xs, 100 * norm.cdf([critical_return(x) for x in xs], br, bs), color=GREEN, lw=2.4)
    for x in (1.5, 2.0, 3.0, 4.0):
        p = 100 * norm.cdf(critical_return(x), br, bs)
        ax.plot(x, p, "o", color=RUST)
        ax.annotate(f"{p:.3f}%" if p < .1 else f"{p:.1f}%", (x, p), xytext=(-8, 8),
                    textcoords="offset points", ha="right", color=RUST)
    ax.set(xlabel="Wealth in the risky portfolio (x)", ylabel="Probability of default (%)", xlim=(1, 4.1))
    ax.set_title("Default risk rises faster as borrowing increases", loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "frontier_and_default.png", dpi=200)


if __name__ == "__main__":
    main()
