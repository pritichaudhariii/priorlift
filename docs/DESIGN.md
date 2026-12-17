# Design notes

## Return on spend as the parameter

A holdout reports dollars back per dollar spent. A regression coefficient is not that. The
model samples the return and solves for the coefficient, so a readout can be the prior.

## The demand-capture term

`capture * (log search spend - the geo's average) * the geo's usual conversions`

This is a same-week association that is *not* caused by the spend. The likelihood measures
the causal and captured slopes together. The prior on search's return decides the split.

What was tried first:

| Attempt | What happened |
|---|---|
| Lift priors alone | Search moved from 3.49 to 3.30 in the first market, against a truth of 0.93 |
| Capture linear in spend | Search stayed at 2.37. Demand moves in percentages, not dollars |
| Capture in logs, same size in every geo | Search stayed at 2.65. Geos have different demand levels |
| No week effects, independent errors | Intervals too narrow: thirty geos in one good week counted as thirty facts |

With the capture term on, search has no carryover and one curve for all geos. Both were
otherwise further ways to fit demand.

## Getting it to converge

Early fits had R-hat up to 1.6. Higher search return could be traded for a lower baseline
and less captured demand, so chains crawled along a ridge. The model now samples each geo's
level *including* media, and the total search slope, and derives the rest. Week effects are
measured from their own average. A low-rank mass matrix was tried and mixed worse.
Reported fits have R-hat of 1.02 or less and at least 270 effective draws.

## Geo holdouts

- Each channel goes dark in five geos for ten weeks. The readout runs six weeks longer, to
  catch effects that outlast the spend.
- Test-cell rows in those weeks are left out of the media mix model, so the same evidence
  is not used twice.
- The error used is the larger of the synthetic control's posterior error and the error of
  the same estimator in placebo windows.
- A readout can be negative. It becomes a log-normal prior after conditioning on the return
  being positive.

## Bidding

In a one-slot second-price auction the best bid is your value, whatever rivals do, so a
price shock would test nothing. The simulation uses ranked slots, where each winner pays
the bid below, and a daily budget, where the best bid is about the lowest that spends it.
