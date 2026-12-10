"""Self-financing stock and cash ledger for one short, cash-settled call."""
import numpy as np

from .model import call_price, delta


def hedge(spots, market, interval, cost_rate=0.0):
    """Return per-path terminal P&L and cumulative nominal trading fees."""
    if not isinstance(interval, int) or interval < 1:
        raise ValueError("interval must be a positive integer number of steps")
    if not np.isfinite(cost_rate) or cost_rate < 0:
        raise ValueError("cost_rate must be finite and nonnegative")
    if spots.ndim != 2 or spots.shape[1] != market.steps + 1:
        raise ValueError("Expected one column per date, including inception and expiry")
    cash = np.full(spots.shape[0], call_price(market))
    shares = 0.0
    fees = np.zeros_like(cash)
    previous = 0
    for date in range(0, market.steps, interval):
        spot = spots[:, date]
        target = delta(spot, (market.steps - date) * market.dt, market)
        trade = (target - shares) * spot
        fee = cost_rate * np.abs(trade)
        cash *= np.exp(market.rate * (date - previous) * market.dt)
        cash -= trade + fee
        fees += fee
        shares = target
        previous = date
    terminal = spots[:, -1]
    cash *= np.exp(market.rate * (market.steps - previous) * market.dt)
    liquidation_fee = cost_rate * np.abs(shares * terminal)
    pnl = cash + shares * terminal - liquidation_fee - np.maximum(terminal - market.strike, 0)
    return pnl, fees + liquidation_fee
