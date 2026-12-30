# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["duckdb", "numpy", "pytz"]
# ///
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

import wallets as W

DEC, JAN = W.STARTS


def write(data, markets, trades):
    """markets: (id, event, deadline, outcome). trades: (ts, market, price, q, maker, taker)."""
    (data / "wallet_trades").mkdir(parents=True)
    cols = lambda rows, names, types: {n: np.array(c, dtype=t) for n, c, t in zip(names, zip(*rows), types)}
    with duckdb.connect() as db:
        db.register("m", cols(markets, "i e d o".split(), (int, int, int, int)))
        db.register("t", cols(trades, "ts i p q a b".split(), (int, int, float, float, int, int)))
        db.execute(f"""
            COPY (SELECT i::VARCHAR AS id, e::VARCHAR AS event_id, 'x' AS event_slug, true AS closed,
                         '[' || o || ', 0]' AS outcome_prices, to_timestamp(d) AS end_date FROM m)
            TO '{data}/markets.parquet';
            COPY (SELECT i::INTEGER AS market_id, e::VARCHAR AS event_id, h AS horizon, 0.5::DOUBLE AS price,
                         o::INTEGER AS outcome, to_timestamp(d) AS sched_ts, 'older' AS part
                  FROM m, (VALUES ('1d'), ('1h')) v(h)) TO '{data}/{W.SNAPSHOTS}'""")
        for k, month in enumerate(W.MONTHS):
            db.execute(f"""
                COPY (SELECT ts::BIGINT AS ts, i::INTEGER AS market_id, p::FLOAT AS price, q::FLOAT AS q,
                             a::UBIGINT AS maker, b::UBIGINT AS taker
                      FROM t WHERE ts >= {W.BOUNDS[k]} AND ts < {W.BOUNDS[k + 1]})
                TO '{data}/wallet_trades/{month}.parquet'""")


def test_eligible_utc_day(data):
    day = DEC // W.DAY
    times = (0, 11 * 3600 + 59 * 60, 12 * 3600 + 60, W.DAY - 60, W.DAY)
    write(data, [(i, i, DEC + t, 1) for i, t in enumerate(times, 1)],
          [(DEC - 1, 1, 0.5, 1, 1, 2)])
    with duckdb.connect() as db:
        W.eligible(db, data)
        days = [d for (d,) in db.execute("SELECT day FROM markets ORDER BY market_id").fetchall()]
    assert days == [day] * 4 + [day + 1], days


def skills(db, month):
    return {w: (n, s) for w, n, s in db.execute(f"SELECT wallet, events, skill FROM skill WHERE month = {month}").fetchall()}


def test_skill(data):
    # Wallet 1 trades 10 events (the first has two markets), wallet 2 trades 9.
    # Wallet 3 trades 9 old events plus one scheduled 2 days before December.
    old = DEC - 10 * W.DAY
    markets = [(i, i, old, 1) for i in range(10)] + [(10, 0, old, 0), (11, 11, DEC - 2 * W.DAY, 1)]
    trades = [(old - 7200, i, 0.5, 10, 1, 9) for i in range(10)]
    trades.append((old - 7200, 10, 0.2, 30, 1, 9))
    trades += [(old - 7200, i, 0.5, 5, 2, 8) for i in range(9)]
    trades += [(old - 7200, i, 0.5, 5, 3, 8) for i in range(9)]
    trades.append((DEC - 3 * W.DAY, 11, 0.5, 5, 3, 8))
    write(data, markets, trades)
    with W.session(data) as db:
        W.load(db, data)
        W.history(db)
        W.build_skill(db)
        first = (10 * 0.5 - 30 * 0.2) / (10 * 0.5 + 30 * 0.4)
        z = db.execute(f"SELECT z FROM ({W.event_z('wallet = 1 AND event = 1')})").fetchone()[0]
        assert np.isclose(z, first, atol=1e-6), z
        dec, jan = skills(db, 0), skills(db, 1)
        expected = (first + 9) / 30
        assert dec[1][0] == 10 and np.isclose(dec[1][1], expected), "shrunk skill"
        assert np.isclose(dec[9][1], -expected), "taker has the opposite sign"
        assert 2 not in dec, "nine events are too few"
        assert 3 not in dec, "market two days before the month start leaked into skill"
        assert jan[3][0] == 10 and np.isclose(jan[3][1], 10 / 30)


def test_cutoff(data):
    d = DEC + 10 * W.DAY
    base = [(d - 2 * W.DAY, 1, 0.25, 40, 1, 9), (d - 2 * W.DAY, 1, 0.75, -20, 1, 9),
            (d - 2 * W.DAY, 1, 0.5, -10, 2, 9)]

    def run(name, extra):
        write(data / name, [(1, 1, d, 1)], base + extra)
        with W.session(data / name) as db:
            W.load(db, data / name)
            db.execute("""CREATE TEMP TABLE skill AS SELECT 0 AS month, i AS idx, (i + 1)::UBIGINT AS wallet
                          FROM range(2) r(i)""")
            W.build_positions(db)
            p = db.execute("SELECT row, idx, w FROM positions ORDER BY row, idx").fetchnumpy()
            return p["w"], W.signal(p["row"], p["idx"], p["w"], np.array([0.3, -0.1]), 2)

    w, s = run("base", [])
    # Wallet 1: net +20 at vwap (40*.25 + 20*.75)/60. Wallet 2: net -10, paid 0.5.
    expected = np.array([np.sqrt(20 * 25 / 60), -np.sqrt(5)])
    assert np.allclose(w, np.tile(expected, 2)), w
    assert np.allclose(s, (0.3 * expected[0] - 0.1 * expected[1]) / np.abs(expected).sum())
    for k, lead in enumerate(W.HORIZONS.values()):
        _, after = run(f"after{k}", [(d - lead + 1, 1, 0.5, 100, 2, 9)])
        _, at = run(f"at{k}", [(d - lead, 1, 0.5, 100, 2, 9)])
        assert after[k] == s[k], "trade after the cutoff changed the signal"
        assert at[k] != s[k], "trade at the cutoff was ignored"


def simulate(data, skilled):
    rng = np.random.default_rng(7)
    markets, trades = [], []
    for start in (W.BOUNDS[1], DEC, JAN):
        for _ in range(400):
            i, y = len(markets), int(rng.integers(2))
            d = start + int(rng.integers(2, 26)) * W.DAY
            markets.append((i, i, d, y))
            picks = rng.choice(200, 12, replace=False).tolist()
            for a, b in zip(picks[:6], picks[6:]):
                edge = (0.3 if a < 30 else 0) - (0.3 if b < 30 else 0) if skilled else 0
                side = 1 if (y == 1) == (rng.random() < 0.5 + edge) else -1
                trades.append((d - 2 * W.DAY, i, 0.5, 10.0 * side, a, b))
    write(data, markets, trades)
    with contextlib.redirect_stdout(io.StringIO()):
        return W.score(data, data / "results")


def test_end_to_end(data):
    r = simulate(data / "skilled", True)
    for c in r["test2"].values():
        assert c["gain"] > 0.02, c
        assert abs(c["shuffle_control"]["mean_gain"]) < 0.01, c
    assert r["decision"] == "go"
    path = data / "skilled" / "results" / "score.json"
    assert json.loads(path.read_text()) == r
    try:
        W.score(data / "skilled", path.parent)
    except FileExistsError:
        pass
    else:
        assert False, "score accepted a second run"
    assert simulate(data / "noise", False)["decision"] == "stop"


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        test_eligible_utc_day(Path(tmp) / "utc-day")
        test_skill(Path(tmp) / "skill")
        test_cutoff(Path(tmp) / "cutoff")
        test_end_to_end(Path(tmp) / "e2e")
    print("All wallet tests passed")
