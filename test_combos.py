# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["duckdb", "numpy", "pytz"]
# ///
"""Synthetic checks for combos.py. --explore scores July/August only."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

import combos as C

BUYER = C.BUYER
START, END = C.epoch("2026-09-01"), C.epoch("2026-09-16")
LEGS_END = C.epoch("2026-12-16")


def le_hex(amount):
    return int(round(amount * 1e6)).to_bytes(32, "little").hex().upper()


def write_table(path, rows, cols):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        decl = ", ".join(f"{n} {t}" for n, t in cols)
        db.execute(f"CREATE TABLE t ({decl})")
        if rows:
            marks = ", ".join("?" for _ in cols)
            db.executemany(f"INSERT INTO t VALUES ({marks})", rows)
        db.execute(f"COPY t TO {C.sql_path(path)} (FORMAT PARQUET)")


def market_row(mid, event, end, closed, fin):
    prices = "[]" if fin is None else f"['{fin}', '{1 - fin if fin in (0, 1) else 0.5}']"
    return (str(mid), str(event), closed, end, prices)


def write_markets(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.execute("SET timezone = 'UTC'")
        db.execute("CREATE TABLE m (id VARCHAR, event_id VARCHAR, closed UTINYINT, end_epoch BIGINT, outcome_prices VARCHAR)")
        db.executemany("INSERT INTO m VALUES (?, ?, ?, ?, ?)", rows)
        db.execute(f"""
            COPY (SELECT id, event_id, closed, to_timestamp(end_epoch) AS end_date, outcome_prices FROM m)
            TO {C.sql_path(path)} (FORMAT PARQUET)""")


def combo_row(cid, token1, token2, markets, events, outcomes):
    n = len(markets)
    return (cid, token1, token2, n, [str(m) for m in markets], [str(e) for e in events], outcomes)


def write_combos(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.execute("""CREATE TABLE c (combo_id VARCHAR, token1 VARCHAR, token2 VARCHAR, n_legs UINTEGER,
                       leg_market_id VARCHAR[], leg_event_id VARCHAR[], leg_outcome VARCHAR[])""")
        db.executemany("INSERT INTO c VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        db.execute(f"COPY c TO {C.sql_path(path)} (FORMAT PARQUET)")


def fill_row(ts, asset, usd, tok, taker=BUYER):
    return (ts, asset, le_hex(usd), le_hex(tok), taker)


def write_fills(path, rows):
    write_table(path, rows, (("ts", "BIGINT"), ("asset", "VARCHAR"), ("usd", "VARCHAR"),
                             ("tok", "VARCHAR"), ("taker", "VARCHAR")))


def write_trades(folder, month, rows):
    write_table(Path(folder) / f"{month}.parquet", rows,
                (("market_id", "INTEGER"), ("price", "FLOAT"), ("ts", "BIGINT")))


def run_score(data, fills, combos, results, start=START, end=END, legs_end=LEGS_END):
    return C.score(data, str(fills), combos, start, end, legs_end, results)


def base_world(data):
    """Three settled YES markets, one 3-leg combo, one purchase at 0.40."""
    data = Path(data)
    write_markets(data / "markets.parquet", [
        market_row(1, 10, START + 10 * C.DAY, 1, 1),
        market_row(2, 20, START + 10 * C.DAY, 1, 1),
        market_row(3, 30, START + 10 * C.DAY, 1, 1),
        market_row(4, 40, START + 10 * C.DAY, 1, 0),
    ])
    write_combos(data / "combos.parquet", [
        combo_row("c3", "yes3", "no3", [1, 2, 3], [10, 20, 30], ["token1", "token1", "token1"]),
    ])
    write_fills(data / "fills.parquet", [fill_row(START + 3600, "yes3", 0.40, 1.0)])
    write_trades(data / "trades", "2026-08", [(1, 0.5, START - 100), (2, 0.5, START - 100), (3, 0.5, START - 100)])
    write_trades(data / "trades", "2026-09", [(1, 0.5, START + 10), (2, 0.5, START + 10), (3, 0.5, START + 10)])
    return data


def test_hex(data):
    data = Path(data)
    write_markets(data / "markets.parquet", [
        market_row(1, 10, START + C.DAY, 1, 1),
        market_row(2, 20, START + C.DAY, 1, 1),
        market_row(3, 30, START + C.DAY, 1, 1),
    ])
    write_combos(data / "combos.parquet", [
        combo_row("h", "yes", "no", [1, 2, 3], [10, 20, 30], ["token1"] * 3)])
    # 0.969563 USDC for 1 token, same hex as the July explorer sample.
    write_fills(data / "fills.parquet", [(START + 10, "yes",
        "5BCB0E0000000000000000000000000000000000000000000000000000000000",
        le_hex(1.0), BUYER)])
    write_trades(data / "trades", "2026-08", [])
    write_trades(data / "trades", "2026-09", [(1, 0.5, START), (2, 0.5, START), (3, 0.5, START)])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["main"]["n"] == 1, r["main"]
    assert abs(r["main"]["price"] - 0.969563) < 1e-9, r["main"]["price"]


def test_yes_only(data):
    data = base_world(data)
    write_fills(data / "fills.parquet", [
        fill_row(START + 3600, "yes3", 0.40, 1.0),
        fill_row(START + 3600, "no3", 0.90, 1.0),
        fill_row(START + 3600, "yes3", 0.40, 1.0, taker="0xabc"),
    ])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["counts"]["yes"] == 1, r["counts"]
    assert r["main"]["n"] == 1 and abs(r["main"]["price"] - 0.40) < 1e-12


def test_same_event(data):
    data = Path(data)
    write_markets(data / "markets.parquet", [
        market_row(1, 10, START + C.DAY, 1, 1),
        market_row(2, 10, START + C.DAY, 1, 1),
        market_row(3, 30, START + C.DAY, 1, 1),
    ])
    write_combos(data / "combos.parquet", [
        combo_row("same", "yes", "no", [1, 2, 3], [10, 10, 30], ["token1"] * 3)])
    write_fills(data / "fills.parquet", [fill_row(START + 10, "yes", 0.2, 1)])
    write_trades(data / "trades", "2026-08", [])
    write_trades(data / "trades", "2026-09", [])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["counts"]["cross_event"] == 0 and r["main"]["n"] == 0, r["counts"]
    assert r["markup"]["price_over_product"] is None, r["markup"]


def test_no_leg(data):
    data = Path(data)
    write_markets(data / "markets.parquet", [
        market_row(1, 10, START + C.DAY, 1, 1),
        market_row(2, 20, START + C.DAY, 1, 1),
        market_row(3, 30, START + C.DAY, 1, 0),
    ])
    write_combos(data / "combos.parquet", [
        combo_row("no", "yes", "no", [1, 2, 3], [10, 20, 30], ["token1", "token1", "token2"])])
    write_fills(data / "fills.parquet", [fill_row(START + 10, "yes", 0.2, 1)])
    write_trades(data / "trades", "2026-08", [])
    write_trades(data / "trades", "2026-09", [(1, 0.6, START), (2, 0.6, START), (3, 0.4, START)])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["main"]["n"] == 1 and r["main"]["win"] == 1, r["main"]


def test_first_purchase(data):
    data = base_world(data)
    write_fills(data / "fills.parquet", [
        fill_row(START + 100, "yes3", 0.20, 1.0),
        fill_row(START + 200, "yes3", 0.80, 1.0),
    ])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["main"]["n"] == 1 and abs(r["main"]["price"] - 0.20) < 1e-12, r["main"]
    assert r["every_purchase"]["n"] == 2


def test_unsettled_and_late(data):
    data = Path(data)
    write_markets(data / "markets.parquet", [
        market_row(1, 10, START + C.DAY, 1, 1),
        market_row(2, 20, START + C.DAY, 1, 1),
        market_row(3, 30, START + C.DAY, 0, None),
        market_row(4, 40, START + C.DAY, 1, 1),
        market_row(5, 50, START + C.DAY, 1, 1),
        market_row(6, 60, LEGS_END + C.DAY, 1, 1),
    ])
    write_combos(data / "combos.parquet", [
        combo_row("u", "u", "nu", [1, 2, 3], [10, 20, 30], ["token1"] * 3),
        combo_row("late", "l", "nl", [4, 5, 6], [40, 50, 60], ["token1"] * 3),
        combo_row("ok", "o", "no", [1, 2, 4], [10, 20, 40], ["token1"] * 3),
    ])
    write_fills(data / "fills.parquet", [
        fill_row(START + 10, "u", 0.2, 1),
        fill_row(START + 10, "l", 0.2, 1),
        fill_row(START + 10, "o", 0.2, 1),
    ])
    write_trades(data / "trades", "2026-08", [])
    write_trades(data / "trades", "2026-09", [])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["counts"]["unsettled"] == 1, r["counts"]
    assert r["counts"]["late"] == 1, r["counts"]
    assert r["before_listed_end"]["n"] == 2, r["before_listed_end"]
    assert r["main"]["n"] == 1, r["main"]


def test_split(data):
    data = Path(data)
    write_markets(data / "markets.parquet", [
        market_row(1, 10, START + C.DAY, 1, 1),
        market_row(2, 20, START + C.DAY, 1, 1),
        market_row(3, 30, START + C.DAY, 1, 0.4),
    ])
    write_combos(data / "combos.parquet", [
        combo_row("s", "yes", "no", [1, 2, 3], [10, 20, 30], ["token1"] * 3)])
    write_fills(data / "fills.parquet", [fill_row(START + 10, "yes", 0.25, 1)])
    write_trades(data / "trades", "2026-08", [])
    write_trades(data / "trades", "2026-09", [])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["counts"]["split"] == 1 and r["main"]["n"] == 0, r
    assert r["split_as_win"]["n"] == 1 and r["split_as_win"]["win"] == 1, r["split_as_win"]


def test_future_trade(data):
    data = base_world(data)
    buy = START + 3600
    write_fills(data / "fills.parquet", [fill_row(buy, "yes3", 0.40, 1.0)])
    write_trades(data / "trades", "2026-08", [])
    write_trades(data / "trades", "2026-09", [
        (1, 0.20, buy - 10), (2, 0.20, buy - 10), (3, 0.20, buy - 10),
        (1, 0.90, buy + 10), (2, 0.90, buy + 10), (3, 0.90, buy + 10),
    ])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["markup"]["n"] == 1, r["markup"]
    # 0.20 ** 3 = 0.008, not 0.90 ** 3
    assert abs(r["markup"]["price_over_product"] - 0.40 / 0.008) < 1e-4, r["markup"]


def test_markup_ratio(data):
    data = base_world(data)
    buy = START + 3600
    write_combos(data / "combos.parquet", [
        combo_row("c3", "yes3", "no3", [1, 2, 3], [10, 20, 30], ["token1"] * 3),
        combo_row("c4", "yes4", "no4", [1, 2, 4], [10, 20, 40], ["token1", "token1", "token2"]),
    ])
    write_fills(data / "fills.parquet", [
        fill_row(buy, "yes3", 0.40, 1), fill_row(buy, "yes4", 0.20, 1),
    ])
    write_trades(data / "trades", "2026-09", [
        (mid, price, buy - 10) for mid, price in enumerate((0.5, 0.5, 0.5, 1 - 2**-10), 1)
    ])
    r = run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    assert r["markup"]["n"] == 2, r["markup"]
    ratio = r["markup"]["price_over_product"]
    product, tiny = 0.5**3, 0.5**2 * 2**-10
    assert np.isclose(ratio, (0.40 + 0.20) / (product + tiny)), ratio
    assert not np.isclose(ratio, (0.40 / product + 0.20 / tiny) / 2), ratio


def planted(data, fair):
    data = Path(data)
    rng = np.random.default_rng(7)
    markets, combos, fills = [], [], []
    trades = []
    n = 800
    for i in range(n):
        mid = i + 1
        win = int(rng.random() < 0.50)
        markets += [market_row(3 * i + 1, 3 * i + 1, START + 12 * C.DAY, 1, 1),
                    market_row(3 * i + 2, 3 * i + 2, START + 12 * C.DAY, 1, 1),
                    market_row(3 * i + 3, 3 * i + 3, START + 12 * C.DAY, 1, win)]
        token = f"y{i}"
        combos.append(combo_row(f"c{i}", token, f"n{i}", [3 * i + 1, 3 * i + 2, 3 * i + 3],
                                [3 * i + 1, 3 * i + 2, 3 * i + 3], ["token1"] * 3))
        price = 0.50 if fair else 0.55
        ts = START + int(i % 12) * C.DAY + 100
        fills.append(fill_row(ts, token, price, 1.0))
        trades += [(3 * i + 1, 0.5, ts - 10), (3 * i + 2, 0.5, ts - 10), (3 * i + 3, 0.5, ts - 10)]
    write_markets(data / "markets.parquet", markets)
    write_combos(data / "combos.parquet", combos)
    write_fills(data / "fills.parquet", fills)
    write_trades(data / "trades", "2026-08", [])
    write_trades(data / "trades", "2026-09", trades)
    return run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")


def test_bootstrap(data):
    over = planted(Path(data) / "over", False)
    lo, hi = over["main"]["range_95"]
    assert over["main"]["n"] == 800
    assert over["main"]["overpay"] > 0.03, over["main"]
    assert lo > 0, over["main"]
    fair = planted(Path(data) / "fair", True)
    lo, hi = fair["main"]["range_95"]
    assert lo <= 0 <= hi, fair["main"]


def test_second_score(data):
    data = base_world(data)
    run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    try:
        run_score(data, data / "fills.parquet", data / "combos.parquet", data / "out")
    except FileExistsError:
        return
    raise AssertionError("second score was accepted")


def convert_explore(src_glob, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.execute(f"""
            COPY (SELECT ts, ta AS asset, mq AS usd, tq AS tok, taker
                  FROM read_parquet({C.sql_path(src_glob)}) WHERE ma = '0')
            TO {C.sql_path(dest)} (FORMAT PARQUET)""")


def test_explore():
    root = Path("data")
    private = root / "combo-explore"
    if not private.is_dir():
        raise SystemExit(f"Missing private exploration data: {private}")
    combos = private / "combos.parquet"
    cases = [
        ("july", "data/combo-explore/raw*.parquet", "2026-07-06", "2026-07-20", 40484, 0.0231),
        ("august", "data/combo-explore/aug/raw*.parquet", "2026-08-10", "2026-08-24", 37168, 0.0160),
    ]
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, src, start, end, n, over in cases:
            fills = tmp / f"{name}.parquet"
            convert_explore(src, fills)
            r = C.score(root, str(fills), combos, C.epoch(start), C.epoch(end),
                        C.epoch("2026-12-16"), tmp / name)
            got_n, got_o = r["before_listed_end"]["n"], r["before_listed_end"]["overpay"]
            print(f"{name}\t{got_n}\t{got_o:+.4f}\tmain {r['main']['n']} {r['main']['overpay']:+.4f}")
            assert got_n == n, (name, got_n, n)
            assert abs(got_o - over) < 5e-5, (name, got_o, over)


def break_one(label, before, after, test):
    source = Path("combos.py").read_text()
    if source.count(before) != 1:
        raise RuntimeError(f"Update mutation for {label}")
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "combos.py").write_text(source.replace(before, after))
        shutil.copy("test_combos.py", tmp / "test_combos.py")
        run = subprocess.run([sys.executable, "-B", "test_combos.py", "--one", test],
                             cwd=tmp, capture_output=True, text=True, timeout=120)
        if run.returncode == 0:
            raise AssertionError(f"{label} survived\n{run.stdout}\n{run.stderr}")
        print(f"Caught {label}")


def run_unit():
    tests = [
        ("hex", test_hex), ("yes", test_yes_only), ("same", test_same_event),
        ("no", test_no_leg), ("first", test_first_purchase),
        ("drop", test_unsettled_and_late), ("split", test_split),
        ("future", test_future_trade), ("boot", test_bootstrap),
        ("markup", test_markup_ratio),
        ("again", test_second_score),
    ]
    with TemporaryDirectory() as tmp:
        for name, fn in tests:
            fn(Path(tmp) / name)
            print(f"ok {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--one")
    args = parser.parse_args()
    if args.one:
        with TemporaryDirectory() as tmp:
            {"hex": test_hex, "yes": test_yes_only, "same": test_same_event, "no": test_no_leg,
             "first": test_first_purchase, "drop": test_unsettled_and_late, "split": test_split,
             "future": test_future_trade, "boot": test_bootstrap, "markup": test_markup_ratio,
             "again": test_second_score}[args.one](Path(tmp))
    elif args.explore:
        test_explore()
    else:
        run_unit()
        break_one("token2 meaning",
                  "(l.o = 'token2' AND m.fin <= 0.01)",
                  "(l.o = 'token2' AND m.fin >= 0.99)",
                  "no")
        break_one("future leg trades",
                  "ASOF LEFT JOIN tape t ON j.mid = t.market_id AND j.ts >= t.ts",
                  "ASOF LEFT JOIN tape t ON j.mid = t.market_id AND j.ts <= t.ts",
                  "future")
        print("All combo tests passed")
