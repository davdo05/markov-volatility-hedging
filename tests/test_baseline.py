import unittest

import numpy as np

from baseline.model import Market, call_price, delta, stock_paths
from baseline.hedge import hedge


class BaselineTests(unittest.TestCase):
    def test_known_call(self):
        market = Market(rate=0.05, maturity=1)
        self.assertAlmostEqual(call_price(market), 10.4505835722, places=8)
        self.assertAlmostEqual(delta(100, 1, market), 0.6368306512, places=8)

    def test_initial_trade_then_liquidation(self):
        m = Market(steps=3)
        paths = np.array([[100., 99., 101., 110.], [100., 98., 95., 90.]])
        rate = 0.001
        shares = delta(m.spot, m.maturity, m)
        cash = call_price(m) - shares * 100 * (1 + rate)
        terminal = paths[:, -1]
        expected = cash * np.exp(m.rate * m.maturity) + shares * terminal * (1 - rate)
        pnl, fees = hedge(paths, m, 3, rate)
        np.testing.assert_allclose(pnl, expected - np.maximum(terminal - 100, 0))
        np.testing.assert_allclose(fees, rate * shares * (100 + terminal))

    def test_simulated_baseline(self):
        m = Market()
        spots = stock_paths(m, 20000, np.random.default_rng(17))
        payoff = np.exp(-m.rate * m.maturity) * np.maximum(spots[:, -1] - m.strike, 0)
        self.assertLess(abs(payoff.mean() - call_price(m)), 4 * payoff.std() / np.sqrt(len(payoff)))
        errors = []
        for interval in (21, 5, 1):
            pnl, fees = hedge(spots, m, interval)
            self.assertTrue(np.all(fees == 0))
            errors.append(np.mean(pnl**2))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
