"""The observed data, in DuckDB. The model reads only what is in here.

Nothing about the true effects is written: no organic demand, no expected conversions,
no effect sizes. What the analyst would not have, the model cannot see.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from priorlift.simulate import CHANNELS, Array, Panel, World

SCHEMA = """
CREATE OR REPLACE TABLE geo (geo INTEGER PRIMARY KEY, population_100k DOUBLE NOT NULL);
CREATE OR REPLACE TABLE media (
    geo INTEGER, week INTEGER, channel VARCHAR, spend DOUBLE NOT NULL,
    PRIMARY KEY (geo, week, channel));
CREATE OR REPLACE TABLE outcome (
    geo INTEGER, week INTEGER, conversions DOUBLE NOT NULL, email_sends DOUBLE NOT NULL,
    PRIMARY KEY (geo, week));
CREATE OR REPLACE TABLE geo_test (geo INTEGER PRIMARY KEY, channel VARCHAR NOT NULL);
CREATE OR REPLACE TABLE calendar (phase VARCHAR PRIMARY KEY, first_week INTEGER, last_week INTEGER);
"""

# One row per geo and week, spend and conversions per 100k people. A row is usable for
# training unless it is in the holdout or its geo was in a test cell during the tests.
PANEL = """
WITH spend AS (
    PIVOT media ON channel IN ('brand', 'social', 'search') USING sum(spend) GROUP BY geo, week
), bounds AS (
    SELECT max(last_week) FILTER (phase = 'train') AS train_end,
           max(last_week) FILTER (phase = 'test') AS test_end
    FROM calendar
)
SELECT o.geo, o.week, g.population_100k,
       s.brand / g.population_100k AS brand,
       s.social / g.population_100k AS social,
       s.search / g.population_100k AS search,
       o.email_sends AS email,
       o.conversions / g.population_100k AS conversions,
       o.week <= b.train_end OR (o.week <= b.test_end AND t.channel IS NULL) AS training,
       o.week > b.test_end AS holdout
FROM outcome o
JOIN geo g USING (geo)
JOIN spend s USING (geo, week)
LEFT JOIN geo_test t USING (geo)
CROSS JOIN bounds b
ORDER BY o.geo, o.week
"""


@dataclass(frozen=True)
class Observed:
    """The panel as geo-by-week arrays, spend and conversions per 100k people."""

    population: Array
    spend: dict[str, Array]
    email: Array
    conversions: Array
    training: np.ndarray
    holdout: np.ndarray
    test_cell: dict[str, list[int]]

    @property
    def weeks(self) -> int:
        return int(self.conversions.shape[1])


def write(path: str | Path, world: World, panel: Panel, cells: dict[str, list[int]]) -> None:
    geos, weeks = panel.conversions.shape
    index = pd.MultiIndex.from_product([range(geos), range(weeks)], names=["geo", "week"])
    people = panel.population[:, None]
    outcome = pd.DataFrame(
        {
            "conversions": (panel.conversions * people).ravel(),
            "email_sends": np.broadcast_to(panel.email, (geos, weeks)).ravel(),
        },
        index=index,
    ).reset_index()
    media = pd.concat(
        [
            pd.DataFrame({"channel": c, "spend": (panel.spend[c] * people).ravel()}, index=index)
            for c in CHANNELS
        ]
    ).reset_index()
    geo = pd.DataFrame({"geo": range(geos), "population_100k": panel.population})
    tested = pd.DataFrame(
        [(g, c) for c, members in cells.items() for g in members], columns=["geo", "channel"]
    ).astype({"geo": "int64", "channel": "object"})
    test, holdout = world.test_period, world.holdout_period
    calendar = pd.DataFrame(
        {
            "phase": ["train", "test", "holdout"],
            "first_week": [0, test.start, holdout.start],
            "last_week": [test.start - 1, test.stop - 1, holdout.stop - 1],
        }
    )
    with duckdb.connect(str(path)) as db:
        db.execute(SCHEMA)
        for name, frame in (
            ("geo", geo),
            ("media", media[["geo", "week", "channel", "spend"]]),
            ("outcome", outcome),
            ("geo_test", tested),
            ("calendar", calendar),
        ):
            db.register("incoming", frame)
            db.execute(f"INSERT INTO {name} SELECT * FROM incoming")
            db.unregister("incoming")


def read(path: str | Path) -> Observed:
    with duckdb.connect(str(path), read_only=True) as db:
        frame = db.execute(PANEL).df()
        tested = db.execute("SELECT channel, geo FROM geo_test ORDER BY channel, geo").fetchall()
    shape = (frame["geo"].nunique(), frame["week"].nunique())
    if len(frame) != shape[0] * shape[1]:
        raise ValueError(
            f"panel has gaps: {len(frame)} rows for {shape[0]} geos x {shape[1]} weeks"
        )

    def grid(column: str, dtype: type = np.float64) -> np.ndarray:
        return np.asarray(frame[column].to_numpy(dtype=dtype).reshape(shape))

    cells: dict[str, list[int]] = {}
    for channel, geo in tested:
        cells.setdefault(channel, []).append(geo)
    return Observed(
        population=grid("population_100k")[:, 0],
        spend={c: grid(c) for c in CHANNELS},
        email=grid("email"),
        conversions=grid("conversions"),
        training=grid("training", bool),
        holdout=grid("holdout", bool),
        test_cell=cells,
    )
