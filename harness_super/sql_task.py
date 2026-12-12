"""Optimize an in-memory SQLite semijoin with a fixed schema and available indexes.

Return the ordered IDs of region-2 customers with a paid order on or after day 90.
Only the SELECT changes. Timing includes fetching all rows, excluding schema setup,
index construction and the initial prepare. No SQL text comes from the caller.
"""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import platform
from random import Random
import sqlite3
from statistics import median
from time import perf_counter_ns

from .contracts import Config, Observation
from .working import valid_config


_SCHEMA = """
PRAGMA temp_store = MEMORY;
CREATE TABLE customers (id INTEGER PRIMARY KEY, region INTEGER NOT NULL);
CREATE TABLE orders (customer INTEGER, paid INTEGER NOT NULL, day INTEGER NOT NULL);
CREATE INDEX by_region ON customers(region);
CREATE INDEX by_customer ON orders(customer);
CREATE INDEX by_payment ON orders(paid, day, customer);
CREATE INDEX by_customer_payment ON orders(customer, paid, day);
"""
_CUSTOMERS = ("NOT INDEXED", "INDEXED BY by_region")
_ORDERS = (
    "NOT INDEXED",
    "INDEXED BY by_customer",
    "INDEXED BY by_payment",
    "INDEXED BY by_customer_payment",
)
_REWRITES = (
    "SELECT c.id FROM {c} WHERE c.region = 2 AND EXISTS\n"
    "  (SELECT 1 FROM {o} WHERE o.customer = c.id AND {paid})",
    "SELECT c.id FROM {c} WHERE c.region = 2 AND c.id IN\n"
    "  (SELECT o.customer FROM {o} WHERE {paid})",
    "SELECT DISTINCT c.id FROM {c} JOIN {o} ON o.customer = c.id\nWHERE c.region = 2 AND {paid}",
    "SELECT c.id FROM {c} JOIN\n"
    "  (SELECT o.customer FROM {o} WHERE {paid} GROUP BY o.customer) AS buyers\n"
    "ON buyers.customer = c.id WHERE c.region = 2",
)


def _source(config: Config) -> str:
    return (
        _REWRITES[config["rewrite"]].format(
            c="customers AS c " + _CUSTOMERS[config["customers_index"]],
            o="orders AS o " + _ORDERS[config["orders_index"]],
            paid="o.paid = 1 AND o.day >= 90",
        )
        + "\nORDER BY c.id;"
    )


def _populate(db: sqlite3.Connection, seed: int) -> list[tuple[int]]:
    rng = Random(seed)
    # Fixed edge cases cover duplicate qualifying orders, equality at the cutoff,
    # a missing customer, a different region, no orders, unpaid and early orders.
    customers = [(0, 2), (1, 1), (2, 2), (3, 2)]
    customers.extend((i, i % 5) for i in range(4, 164))
    orders = [(0, 1, 90), (0, 1, 90), (None, 1, 99), (1, 1, 91), (2, 0, 99), (2, 1, 89)]
    orders.extend(
        (rng.randrange(4, 164), rng.randrange(2), rng.randrange(100)) for _ in range(1280)
    )
    db.executescript(_SCHEMA)
    db.executemany("INSERT INTO customers VALUES (?, ?)", customers)
    db.executemany("INSERT INTO orders VALUES (?, ?, ?)", orders)
    db.commit()
    db.execute("PRAGMA query_only = ON")
    buyers = {customer for customer, paid, day in orders if paid and day >= 90}
    return [(cid,) for cid, region in customers if region == 2 and cid in buyers]


class SQLiteTask:
    name = "sql"

    @property
    def space(self):
        return {
            "rewrite": list(range(len(_REWRITES))),
            "orders_index": list(range(len(_ORDERS))),
            "customers_index": list(range(len(_CUSTOMERS))),
        }

    @property
    def initial(self):
        return {"rewrite": 0, "orders_index": 0, "customers_index": 0}

    def __init__(self):
        cpu = Path("/proc/cpuinfo")
        model = platform.processor()
        if cpu.exists():
            model = next(
                (
                    s.partition(":")[2].strip()
                    for s in cpu.read_text().splitlines()
                    if s.startswith("model name")
                ),
                model,
            )
        with closing(sqlite3.connect(":memory:")) as db:
            flags = db.execute("PRAGMA compile_options").fetchall()
        digest = sha256(Path(__file__).read_bytes())
        digest.update(
            repr(
                (
                    platform.machine(),
                    model,
                    platform.python_version(),
                    sqlite3.sqlite_version,
                    flags,
                )
            ).encode()
        )
        self.fingerprint = digest.hexdigest()

    def evaluate(self, config: Config, seed: int) -> Observation:
        if not valid_config(config, self.space):
            return Observation(False, None, [], "outside SQL generator space", "")
        sql = _source(config)
        try:
            with closing(sqlite3.connect(":memory:")) as db:
                expected = _populate(db, seed)
                plan = " | ".join(row[3] for row in db.execute("EXPLAIN QUERY PLAN " + sql))
                # Warm prepare and check all rows before measuring.
                if db.execute(sql).fetchall() != expected:
                    return Observation(False, None, [], "incorrect customer IDs", sql)
                samples = []
                for _ in range(9):
                    start = perf_counter_ns()
                    result = db.execute(sql).fetchall()
                    samples.append((perf_counter_ns() - start) / 1000)
                    if result != expected or samples[-1] <= 0:
                        return Observation(False, None, [], "invalid timed result or clock", sql)
        except sqlite3.Error as error:
            return Observation(False, None, [], str(error), sql)
        return Observation(
            True, median(samples), samples, f"{len(expected)} IDs verified. {plan}", sql
        )


def make_sql() -> SQLiteTask:
    return SQLiteTask()
