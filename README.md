# Monte Carlo delta hedging

## First milestone

Can the simulator recover the Black–Scholes price and the reduction in terminal hedge error from more frequent frictionless trading? One path represents one possible life of one short European call covering one share. Dollar amounts are per call.

## Run

From the repository root, using Python 3.9–3.12:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m baseline
python -m baseline --cost-bps 5
```

The default experiment uses 100,000 independent paths and seed 2027. Use --paths and --seed to reproduce a different run. One basis point is 0.0001 of traded stock value on each purchase or sale.

## Architecture

| Component | Responsibility and interface |
| --- | --- |
| baseline/model.py | Market holds the contract, market inputs and clock. stock_paths takes a NumPy generator and returns one row per path and one column per date. call_price supplies the initial premium and delta supplies the target stock position. |
| baseline/hedge.py | hedge consumes paths, market, interval in grid steps and proportional fee rate. It returns aligned vectors of terminal P&L and cumulative nominal fees. |
| baseline/__main__.py | The CLI owns the seed, simulates batches of up to 4,096 paths, applies all schedules to each batch, and computes paired diagnostics. |
| tests/test_baseline.py | Checks a known price and delta, the cash ledger against a buy-and-hold calculation, simulated pricing and free-hedge convergence. |

## Model and ledger

The example starts at spot and strike 100. Annual volatility is 20%, the continuously compounded rate is 3%, and maturity is 0.25 years on a 63-step grid. Stock pays zero dividends. During each step the log return is (r − σ²/2)Δt + σ√Δt Z with independent standard normal Z. Risk-neutral drift makes the discounted payoff directly comparable to the Black–Scholes price.

At inception, collect the call premium and buy delta shares. Before each subsequent trade, accrue the cash balance at the risk-free rate, including when cash is negative. Debit the signed value of the stock trade and the fee on its absolute value. Use only current spot and remaining time to compute delta. At expiry, accrue cash through the last interval, sell the entire stock holding, pay its fee and settle the call payoff. The terminal balance is P&L. Fees enter P&L when paid. The fee column reports their undiscounted sum.

Each schedule trades at inception and every 1, 5 or 21 steps strictly before expiry. A partial final interval ends at cash settlement. Paths are vectorized within a batch. The ledger loops over trade dates so each trade can use the shares and cash left by the preceding trade.

## Validation and interpretation

The pricing report gives the sample mean discounted payoff and its approximate 95% Monte Carlo interval. At zero costs, terminal P&L is the signed replication error. Its root mean square measures the typical magnitude of that error. The paired diagnostic subtracts the finer schedule's squared error from the coarser schedule's squared error on each path, then reports the mean difference and its 95% normal-approximation interval. Positive differences favor more frequent hedging.

With fees enabled, RMSE includes the cost of trading. The later regime experiment can reuse the ledger and path pairing. A regime-dependent delta would require an explicit volatility input at the trade date. Before comparing schedules by expected shortfall, specify the premium and which volatility the hedger observes, then retain the signed per-path losses from the ledger.

The pricing and discrete-hedge checks follow [Black and Scholes](https://doi.org/10.1086/260062) and [Boyle and Emanuel](https://doi.org/10.1016/0304-405X(80)90003-3). [Toft](https://doi.org/10.2307/2331181) develops the corresponding cost–risk trade-off for discrete hedges.
