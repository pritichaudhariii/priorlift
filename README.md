# priorlift

[![CI](https://github.com/pritichaudhariii/priorlift/actions/workflows/ci.yml/badge.svg)](https://github.com/pritichaudhariii/priorlift/actions/workflows/ci.yml)

**A geo-level Bayesian media mix model, graded against markets where the true channel
effects are known.** It forecasts well, gives paid search more than four times the credit
it deserves, and recommends budgets that lose money. Geo holdouts then supply priors on
return on spend, and the project measures how much of the damage they repair.

All data is simulated. That is the point: in a real market nobody can check the answer.

![Results](docs/results.svg)

## Results

Eight simulated markets, 30 geos, 133 weeks, three paid channels. Averages over markets;
every market is in [docs/RESULTS.md](docs/RESULTS.md).

| Model | Search return, estimate ÷ truth | Truth inside the 90% interval (search) | Weekly value its budget really adds | Budgets that lose money |
|---|---|---|---|---|
| Uncalibrated | 4.40 | 0 of 8 | -$90K (it promised +$257K) | 8 of 8 |
| + lift priors only | 4.27 | 0 of 8 | -$89K | 8 of 8 |
| + demand-capture term only | 1.36 | 8 of 8 | -$42K | 6 of 8 |
| **+ both (calibrated)** | **0.91** | **8 of 8** | **+$8K** | **2 of 8** |
| Best possible split | | | +$42K | |

1. **A good forecast says nothing about attribution.** All four models miss national
   conversions in 13 unseen weeks by about 1.6%, against 5.4% for "same week last year".
   The one that gets search wrong by a factor of four forecasts as well as the rest.
2. **Search is paid for demand it did not create.** Its spend follows searches, and
   searches follow demand. Some of that demand came from brand and social: the model
   under-credits them by 13% and 23%. With the link from media to searches cut in the
   simulator, those gaps shrink to none and 11%. Search stays over-credited even then,
   because most of what it absorbs is demand that was there anyway.
3. **An honest prior is not enough.** Holdout readouts used as priors on return barely
   move search, because thousands of confounded rows outvote one prior. The model first
   needs a term for spend that follows demand. The data cannot say how to split search's
   association between that term and a causal effect; the holdout can. Neither works alone.
4. **The calibrated model is better, not fixed.** Two of its eight budgets still lose
   money, its search intervals are wide, and brand and social stay under-credited.
5. **The holdout's own error bars were too small.** The synthetic control's posterior
   error covers the truth in 9 of 24 readouts at a nominal 90%. Running the same estimator
   on windows where nothing was switched off gives a larger error, which covers 22 of 24.

### Bidding under price shocks

A Thompson sampler picks a daily search bid in a ranked-slot auction while competitors'
prices jump. Share of the profit earned by always knowing the best bid, 300 simulated years:

| Policy | Price shocks | Normal prices |
|---|---|---|
| Fixed bid, best at normal prices | 89.8% | 100.0% |
| Thompson sampling | 86.4% | 98.5% |
| Thompson sampling, forgets old days | 79.5% | 95.0% |
| Thompson sampling, sees yesterday's price | 95.3% | 98.5% |

Adapting pays only when the policy can see the price and the daily budget is fixed. With
no budget, the best bid hardly moves with prices and the fixed bid wins.

## How it works

| Step | Module | Tools |
|---|---|---|
| Simulate a market with known effects | `simulate.py` | NumPy |
| Store what an analyst would see, and nothing else | `store.py` | DuckDB |
| Read geo holdouts with a synthetic control, check against placebos | `geotest.py` | CausalPy |
| Fit the model with return on spend as a parameter | `model.py` | PyMC, PyMC-Marketing transforms, nutpie, ArviZ |
| Predict 13 held-out weeks | `forecast.py` | |
| Turn response curves into a budget, score it in the simulator | `budget.py` | |
| Bid policies | `bidding.py` | NumPy |

The model uses logistic saturation where the simulator uses Hill curves, and is never shown
the unobserved demand. Design choices, and the ones that failed: [docs/DESIGN.md](docs/DESIGN.md).

## Run it

```bash
pip install -r requirements.lock && pip install --no-deps -e .
pytest
priorlift market --seed 7 --out results/market-7.json   # five model fits; slow
priorlift bids --out results/bids.json                  # seconds
priorlift report                                        # rebuilds docs/ from results/
```

The eight markets run in parallel from the *Experiment* workflow in GitHub Actions.

## Limits

- One simulator, written by the same person as the model. The demand-capture term was
  designed knowing how the simulator creates demand, and was developed on some of the
  same eight seeds it is reported on. Real markets can be confounded in other ways.
- Eight markets is enough to see a fourfold bias, not to measure a small one.
- Budgets hold total spend constant and move each channel by at most half.
- The bidder and the media mix model are separate simulations.
