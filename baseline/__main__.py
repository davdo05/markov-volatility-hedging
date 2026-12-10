"""Run the reproducible first-milestone experiment."""
import argparse

import numpy as np

from .hedge import hedge
from .model import Market, call_price, stock_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--cost-bps", type=float, default=0.0)
    args = parser.parse_args()
    if args.paths < 2 or args.seed < 0 or not np.isfinite(args.cost_bps) or args.cost_bps < 0:
        parser.error("Use at least two paths, a nonnegative seed and finite nonnegative costs")
    m = Market()
    rng = np.random.default_rng(args.seed)
    intervals = (21, 5, 1)
    discounted = np.empty(args.paths)
    squared = np.empty((args.paths, len(intervals)))
    fees = np.zeros(len(intervals))
    for start in range(0, args.paths, 4096):
        batch = slice(start, min(start + 4096, args.paths))
        spots = stock_paths(m, batch.stop - start, rng)
        discounted[batch] = np.exp(-m.rate * m.maturity) * np.maximum(spots[:, -1] - m.strike, 0)
        for j, interval in enumerate(intervals):
            pnl, cost = hedge(spots, m, interval, args.cost_bps / 10000)
            squared[batch, j] = pnl**2
            fees[j] += cost.sum()

    price = discounted.mean()
    se = discounted.std(ddof=1) / np.sqrt(args.paths)
    exact = call_price(m)
    print(f"{m}\npaths={args.paths} seed={args.seed} cost_bps={args.cost_bps:g}")
    print(f"MC price {price:.5f}, 95% CI [{price-1.96*se:.5f}, {price+1.96*se:.5f}], analytic {exact:.5f}")
    print("steps/trade   terminal RMSE   mean fees")
    for interval, mse, cost in zip(intervals, squared.mean(axis=0), fees / args.paths):
        print(f"{interval:11d}   {np.sqrt(mse):13.5f}   {cost:9.5f}")
    if args.cost_bps == 0:
        for j in range(len(intervals) - 1):
            reduction = squared[:, j] - squared[:, j + 1]
            half_width = 1.96 * reduction.std(ddof=1) / np.sqrt(args.paths)
            print(f"{intervals[j]} to {intervals[j+1]} steps: paired MSE reduction "
                  f"{reduction.mean():.5f} +/- {half_width:.5f} (95%)")


if __name__ == "__main__":
    main()
