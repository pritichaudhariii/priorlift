"""Command line: run one market, run the bid policies, or write the report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="priorlift", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    market = commands.add_parser("market", help="tests, models, forecast and budget for one seed")
    market.add_argument("--seed", type=int, default=7)
    market.add_argument("--draws", type=int, default=1000)
    market.add_argument("--tune", type=int, default=1000)
    market.add_argument("--out", type=Path, required=True)

    bids = commands.add_parser("bids", help="bid policies under click-price shocks")
    bids.add_argument("--years", type=int, default=300)
    bids.add_argument("--out", type=Path, required=True)

    report = commands.add_parser("report", help="rebuild docs/ from results/")
    report.add_argument("--results", type=Path, default=Path("results"))
    report.add_argument("--docs", type=Path, default=Path("docs"))

    args = parser.parse_args(argv)
    if args.command == "report":
        from priorlift.report import write

        write(args.results, args.docs)
        return 0
    if args.command == "market":
        from priorlift.experiment import simulate_market
        from priorlift.simulate import World

        result: object = simulate_market(World(seed=args.seed), draws=args.draws, tune=args.tune)
    else:
        from priorlift.bidding import experiment

        result = experiment(args.years)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
