"""Build the sample database the agent answers questions about.

The companies and prices are MADE UP. They come from a random walk with a
fixed seed, so every run creates exactly the same data. That makes the
answers checkable: tests and check_answers.py know what the right numbers are.

Run it with:  python create_sample_db.py
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).parent / "data" / "stocks.db"
SEED = 42  # change it and you get different (but still repeatable) prices
YEAR = 2025

# Fictional companies: ticker, name, sector, first price, yearly drift, daily volatility.
COMPANIES = [
    ("NOVR", "Nova Robotics (fictional)", "Technology", 120.00, 0.18, 0.022),
    ("QBTS", "Qubit Systems (fictional)", "Technology", 45.00, 0.30, 0.035),
    ("HLXP", "Helix Pharma (fictional)", "Healthcare", 80.00, 0.06, 0.018),
    ("GRFD", "Greenfield Energy (fictional)", "Energy", 60.00, -0.04, 0.020),
    ("HRBK", "Harbor Bank (fictional)", "Financials", 35.00, 0.08, 0.012),
]

SCHEMA = """
CREATE TABLE companies (
    ticker TEXT PRIMARY KEY,   -- short code, for example 'NOVR'
    name   TEXT NOT NULL,
    sector TEXT NOT NULL
);

CREATE TABLE daily_prices (
    ticker     TEXT NOT NULL REFERENCES companies(ticker),
    trade_date TEXT NOT NULL,  -- YYYY-MM-DD, weekdays only
    open       REAL NOT NULL,  -- price at the start of the day
    high       REAL NOT NULL,  -- highest price that day
    low        REAL NOT NULL,  -- lowest price that day
    close      REAL NOT NULL,  -- price at the end of the day
    volume     INTEGER NOT NULL, -- number of shares traded
    PRIMARY KEY (ticker, trade_date)  -- one row per company per day: no duplicates
);
"""


def trading_days(year: int) -> list[date]:
    """Every weekday of the year. (Real exchanges also close on holidays.)"""
    day = date(year, 1, 1)
    days = []
    while day.year == year:
        if day.weekday() < 5:  # Monday=0 ... Friday=4
            days.append(day)
        day += timedelta(days=1)
    return days


def generate_prices(rng: random.Random, start_price: float, drift: float,
                    volatility: float, days: list[date]) -> list[tuple]:
    """A simple random walk: each close is the previous close times a small random change."""
    rows = []
    close = start_price
    daily_drift = drift / len(days)
    for day in days:
        open_ = close * math.exp(rng.gauss(0, volatility / 3))
        close = open_ * math.exp(rng.gauss(daily_drift, volatility))
        high = max(open_, close) * (1 + abs(rng.gauss(0, volatility / 2)))
        low = min(open_, close) * (1 - abs(rng.gauss(0, volatility / 2)))
        volume = int(rng.lognormvariate(14, 0.4))  # around 1.2 million shares
        rows.append((day.isoformat(), round(open_, 2), round(high, 2),
                     round(low, 2), round(close, 2), volume))
    return rows


def build(db_path: Path | str = DEFAULT_DB_PATH, seed: int = SEED) -> Path:
    """Create the database. Safe to run again: it always ends with the same data.

    It writes to a temporary file first and swaps it in at the end, so a crash
    halfway never leaves a broken or half-filled database behind.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_name(db_path.name + ".tmp")
    tmp_path.unlink(missing_ok=True)

    rng = random.Random(seed)
    days = trading_days(YEAR)

    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(SCHEMA)
        for ticker, name, sector, start, drift, vol in COMPANIES:
            conn.execute("INSERT INTO companies VALUES (?, ?, ?)", (ticker, name, sector))
            conn.executemany(
                "INSERT INTO daily_prices VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(ticker, *row) for row in generate_prices(rng, start, drift, vol, days)],
            )
        conn.commit()
    finally:
        conn.close()

    os.replace(tmp_path, db_path)  # the swap: either the old file or the new one, never half
    return db_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the sample stock-prices database.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="where to write the database")
    args = parser.parse_args()

    path = build(args.db)
    conn = sqlite3.connect(path)
    companies = conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0]
    prices = conn.execute("SELECT COUNT(*) FROM daily_prices").fetchone()[0]
    conn.close()
    print(f"Created {path} with {companies} companies and {prices} daily price rows.")
    print("The companies and prices are made up, for practice only.")


if __name__ == "__main__":
    main()
