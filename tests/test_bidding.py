import numpy as np

from priorlift.bidding import Auctions, Policy, compare, price_path, thompson


def test_dearer_clicks_never_pay_more():
    auctions = Auctions()
    best = dict(
        zip(auctions.price_levels, auctions.daily_profit(50_000)[0].max(axis=1), strict=True)
    )
    assert best[0.6] > best[1.0] > best[1.5] > best[2.0]


def test_a_budget_makes_the_best_bid_follow_prices():
    def spread(budget):
        profit, _ = Auctions(daily_budget=budget).daily_profit(50_000)
        usual = profit[0].argmax()
        return (profit[:, usual] / profit.max(axis=1)).min()

    assert spread(None) > 0.95
    assert spread(600.0) < 0.6


def test_thompson_settles_on_the_best_bid():
    profit, sd = np.array([[1.0, 5.0, 2.0]]), np.ones((1, 3))
    earned = thompson(profit, sd, np.zeros(400, int), np.random.default_rng(0), Policy())
    assert (earned[-100:] == 5.0).mean() > 0.9


def test_paths_start_normal_and_contain_shocks():
    path = price_path(Auctions(), np.random.default_rng(1))
    assert len(path) == 365 and path[0] == 0 and 80 < (path > 0).sum() < 190


def test_no_policy_beats_knowing_the_best_bid():
    result = compare(Auctions(), years=5)
    for case in ("with_shocks", "without_shocks"):
        assert all(p["mean"] <= 1.0 + 1e-9 for p in result[case].values())
