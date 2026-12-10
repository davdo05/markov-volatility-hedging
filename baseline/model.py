"""Constant-volatility market under the risk-neutral measure."""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class Market:
    spot: float = 100.0
    strike: float = 100.0
    rate: float = 0.03
    volatility: float = 0.20
    maturity: float = 0.25
    steps: int = 63

    def __post_init__(self):
        positive = [self.spot, self.strike, self.volatility, self.maturity]
        if not np.all(np.isfinite(positive)) or min(positive) <= 0:
            raise ValueError("Spot, strike, volatility and maturity must be positive and finite")
        if not np.isfinite(self.rate) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("Expected a finite rate and a positive integer step count")

    @property
    def dt(self):
        return self.maturity / self.steps


def delta(spot, tau, m):
    """Call delta before expiry, with tau in years."""
    scale = m.volatility * np.sqrt(tau)
    d1 = (np.log(spot / m.strike) + m.rate * tau) / scale + scale / 2
    return ndtr(d1)


def call_price(m):
    scale = m.volatility * np.sqrt(m.maturity)
    d1 = (np.log(m.spot / m.strike) + m.rate * m.maturity) / scale + scale / 2
    return m.spot * ndtr(d1) - m.strike * np.exp(-m.rate * m.maturity) * ndtr(d1 - scale)


def stock_paths(m, count, rng):
    """Return (paths, dates), including the initial spot, using exact GBM steps."""
    increments = rng.standard_normal((count, m.steps))
    increments *= m.volatility * np.sqrt(m.dt)
    increments += (m.rate - 0.5 * m.volatility**2) * m.dt
    spots = np.empty((count, m.steps + 1))
    spots[:, 0] = m.spot
    np.cumsum(increments, axis=1, out=spots[:, 1:])
    np.exp(spots[:, 1:], out=spots[:, 1:])
    spots[:, 1:] *= m.spot
    return spots
