import json
from pathlib import Path

from priorlift.report import load, results_page, summary

RESULTS = Path(__file__).parents[1] / "results"


def test_committed_fits_converged():
    for arm in summary(load(RESULTS))["arms"].values():
        assert arm["worst_rhat"] <= 1.02 and arm["least_ess"] >= 250


def test_page_covers_every_market():
    markets = load(RESULTS)
    page = results_page(markets, json.loads((RESULTS / "bids.json").read_text()))
    assert len(markets) == 8 and all(f"| {m['seed']} |" in page for m in markets)
