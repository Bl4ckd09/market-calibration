# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["duckdb", "numpy", "pytz"]
# ///
"""Combo overpayment: fetch weekly fills, score COMBO_PLAN.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import glob
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import urllib.request

import duckdb
import numpy as np

SOURCE = "https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/v2026-12-24.1/2026-12-24"
BUYER = "0xe3333700ca9d93003f00f0f71f8515005f6c00aa"
DAY, WEEK, HOUR = 86400, 604800, 3600
START, END = "2026-09-01", "2026-12-16"
# 32-byte little-endian uint256 hex, 6 decimals.
LE = """(('0x' || array_to_string(list_reverse([substr({col}, 1+2*i, 2) FOR i IN range(32)]), ''))::UHUGEINT)/1e6"""
FINAL = r"""try_cast(regexp_extract(outcome_prices, '^\s*\[\s*[''"]?([^,''"\]\s]+)', 1) AS DOUBLE)"""


def epoch(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


def sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


@contextlib.contextmanager
def session(data, memory="6GB", remote=False):
    Path(data).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data, prefix="tmp-") as tmp:
        db = duckdb.connect(config={"memory_limit": memory, "threads": 6, "timezone": "UTC",
                                    "temp_directory": tmp, "preserve_insertion_order": False})
        try:
            db.execute("SET enable_progress_bar = false")
            if remote:
                db.execute("INSTALL httpfs; LOAD httpfs; SET http_retries = 8; SET http_retry_wait_ms = 2000")
            yield db
        finally:
            db.close()


def fetch(data):
    data = Path(data)
    data.mkdir(exist_ok=True)
    combos = data / "combos.parquet"
    if not combos.exists():
        part = combos.with_suffix(".parquet.part")
        urllib.request.urlretrieve(f"{SOURCE}/combos.parquet", part)
        part.rename(combos)
        print(combos, flush=True)
    out = data / "combo_fills"
    out.mkdir(exist_ok=True)
    start, end = epoch(START), epoch(END)

    def week(a):
        path = out / f"fills-{a}.parquet"
        if path.exists():
            return
        part = path.with_suffix(".parquet.part")
        for attempt in range(5):
            try:
                began = time.time()
                with session(data, "2500MB", remote=True) as db:
                    db.execute(f"""
                        COPY (SELECT timestamp::BIGINT AS ts, taker_asset_id AS asset,
                                     hex(maker_amount_filled) AS usd, hex(taker_amount_filled) AS tok, taker
                              FROM '{SOURCE}/orderfilled.parquet'
                              WHERE contract = 'CTF_EXCHANGE_V3' AND maker_asset_id = '0'
                                AND timestamp >= {a} AND timestamp < {min(a + WEEK, end)})
                        TO {sql_path(part)} (FORMAT PARQUET)""")
                part.rename(path)
                print(f"{path}\t{time.time() - began:.0f} s", flush=True)
                return
            except Exception as exc:
                part.unlink(missing_ok=True)
                print(f"{path}\ttry {attempt}\t{str(exc)[:150]}", flush=True)
                time.sleep(30)
        raise SystemExit(1)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(week, range(start, end, WEEK)))


def ensure_trades(data):
    trades = Path(data) / "trades"
    if trades.exists():
        return trades
    src = Path.home() / "market-calibration-rescore/data/trades"
    if not src.exists():
        raise FileNotFoundError(f"Missing {trades} and {src}")
    trades.symlink_to(src)
    return trades


def month_files(trades, start, end):
    t0 = datetime.fromtimestamp(start - HOUR, timezone.utc)
    t1 = datetime.fromtimestamp(end - 1, timezone.utc)
    files, y, m = [], t0.year, t0.month
    while (y, m) <= (t1.year, t1.month):
        path = trades / f"{y}-{m:02d}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
        files.append(path)
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return files


def blocks_ci(over, ts, start, rng, draws=2000):
    block = ((ts // DAY) - (start // DAY)) // 3
    keys, inv = np.unique(block, return_inverse=True)
    total = np.bincount(inv, over, len(keys))
    count = np.bincount(inv, minlength=len(keys)).astype(float)
    sample = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=draws)
    means = (sample @ total) / (sample @ count)
    return np.quantile(means, [0.025, 0.975]).tolist()


def measure(price, win, usd, ts, start, rng):
    over = price - win
    n = int(len(price))
    if n == 0:
        return {"n": 0}
    p, w = float(price.mean()), float(win.mean())
    lo, hi = blocks_ci(over, ts, start, rng)
    out = {"n": n, "price": p, "win": w, "overpay": float(over.mean()), "range_95": [lo, hi],
           "dollar_overpay": float(np.average(over, weights=usd)),
           "return_per_dollar": float((usd / price * win).sum() / usd.sum())}
    return out


def verdict(main):
    if main["n"] == 0:
        return "not shown"
    lo, hi = main["range_95"]
    if lo <= 0 <= hi:
        return "not shown"
    if lo > 0:
        large = main["win"] > 0 and main["price"] >= 1.05 * main["win"]
        return "overpay large" if large else "overpay"
    return "no overpay"


def score(data, fills, combos, start, end, legs_end, results):
    data, results, combos = Path(data), Path(results), Path(combos)
    path = results / "score.json"
    if path.exists():
        raise FileExistsError(f"Refusing to score again: {path} exists")
    files = sorted(glob.glob(fills))
    if not files:
        raise FileNotFoundError(f"No fills match {fills}")
    if not combos.exists():
        raise FileNotFoundError(f"Missing {combos}")
    markets = data / "markets.parquet"
    if not markets.exists():
        raise FileNotFoundError(f"Missing {markets}")
    trades = month_files(ensure_trades(data), start, end)
    results.mkdir(parents=True, exist_ok=True)
    with path.open("x") as report:
        report.write('{"status": "incomplete"}\n')
        report.flush()
        rng = np.random.default_rng(1606)
        with session(data) as db:
            listed = ", ".join(sql_path(f) for f in files)
            db.execute(f"""
                CREATE TEMP TABLE fills AS
                SELECT ts::BIGINT AS ts, asset::VARCHAR AS asset, taker::VARCHAR AS taker,
                       {LE.format(col='usd')} AS usd, {LE.format(col='tok')} AS tok
                FROM read_parquet([{listed}])
                WHERE ts >= {start} AND ts < {end}""")
            n_fills = db.execute("SELECT count(*) FROM fills").fetchone()[0]
            db.execute(f"CREATE TEMP TABLE buys AS SELECT * FROM fills WHERE taker = '{BUYER}' AND tok > 0")
            n_buys = db.execute("SELECT count(*) FROM buys").fetchone()[0]
            db.execute(f"""
                CREATE TEMP TABLE yes AS
                SELECT row_number() OVER () AS id, b.ts, b.usd, b.tok, b.usd / b.tok AS price,
                       c.combo_id, c.n_legs, c.leg_market_id, c.leg_event_id, c.leg_outcome
                FROM buys b JOIN read_parquet({sql_path(combos)}) c ON b.asset = c.token1""")
            n_yes = db.execute("SELECT count(*) FROM yes").fetchone()[0]
            db.execute("CREATE TEMP TABLE priced AS SELECT * FROM yes WHERE price BETWEEN 0.001 AND 0.999")
            n_price = db.execute("SELECT count(*) FROM priced").fetchone()[0]
            db.execute("CREATE TEMP TABLE ge3 AS SELECT * FROM priced WHERE n_legs >= 3")
            n_ge3 = db.execute("SELECT count(*) FROM ge3").fetchone()[0]
            db.execute("""CREATE TEMP TABLE cross3 AS
                          SELECT * FROM ge3 WHERE len(list_distinct(leg_event_id)) = n_legs""")
            n_cross = db.execute("SELECT count(*) FROM cross3").fetchone()[0]
            db.execute("CREATE TEMP TABLE two AS SELECT * FROM priced WHERE n_legs = 2 AND len(list_distinct(leg_event_id)) = n_legs")
            db.execute(f"""
                CREATE TEMP TABLE mk AS
                SELECT try_cast(id AS INTEGER) AS mid, closed, end_date, {FINAL} AS fin
                FROM read_parquet({sql_path(markets)})""")
            db.execute("""
                CREATE TEMP TABLE legs AS
                SELECT id, ts, combo_id, n_legs, i,
                       try_cast(leg_market_id[i] AS INTEGER) AS mid,
                       leg_event_id[i] AS eid, leg_outcome[i] AS o
                FROM (SELECT * FROM cross3 UNION ALL SELECT * FROM two),
                     unnest(range(1, len(leg_market_id) + 1)) u(i)""")
            db.execute("""
                CREATE TEMP TABLE judged AS
                SELECT l.*, m.fin, m.end_date, m.closed,
                    CASE WHEN m.closed = 1 AND (m.fin <= 0.01 OR m.fin >= 0.99) THEN 1 ELSE 0 END AS settled,
                    CASE WHEN m.closed = 1 AND m.fin > 0.01 AND m.fin < 0.99 THEN 1 ELSE 0 END AS split,
                    CASE WHEN m.closed = 1 AND m.fin IS NOT NULL AND (
                            (l.o = 'token1' AND m.fin >= 0.99) OR (l.o = 'token2' AND m.fin <= 0.01)
                         ) THEN 1 ELSE 0 END AS won
                FROM legs l LEFT JOIN mk m ON l.mid = m.mid""")
            db.execute("""
                CREATE TEMP TABLE grouped AS
                SELECT id, combo_id, n_legs,
                    count(*) AS nleg, sum(settled) AS nset, sum(split) AS nsplit,
                    sum(CASE WHEN settled = 0 AND split = 0 THEN 1 ELSE 0 END) AS nunset,
                    bool_and(won = 1) AS win,
                    bool_and(won = 1 OR split = 1) AS win_split,
                    bool_or(end_date IS NULL OR end_date >= to_timestamp(?)) AS late
                FROM judged GROUP BY id, combo_id, n_legs""", [legs_end])
            db.execute("""
                CREATE TEMP TABLE kept AS
                SELECT p.id, p.ts, p.usd, p.price, p.combo_id, p.n_legs, g.win, g.win_split,
                       g.nunset, g.nsplit, g.nset, g.nleg, g.late
                FROM priced p JOIN grouped g USING (id)""")

            def nwhere(where):
                return db.execute(f"SELECT count(*) FROM kept WHERE {where}").fetchone()[0]

            n_unset = nwhere("n_legs >= 3 AND nunset > 0")
            n_split = nwhere("n_legs >= 3 AND nunset = 0 AND nsplit > 0")
            n_settled = nwhere("n_legs >= 3 AND nset = nleg")
            n_late = nwhere("n_legs >= 3 AND nset = nleg AND late")
            db.execute("""
                CREATE TEMP TABLE main0 AS
                SELECT * FROM kept WHERE n_legs >= 3 AND nset = nleg
                QUALIFY row_number() OVER (PARTITION BY combo_id ORDER BY ts, id) = 1""")
            db.execute("""
                CREATE TEMP TABLE main AS
                SELECT * FROM kept WHERE n_legs >= 3 AND nset = nleg AND NOT late
                QUALIFY row_number() OVER (PARTITION BY combo_id ORDER BY ts, id) = 1""")
            n_first0 = db.execute("SELECT count(*) FROM main0").fetchone()[0]
            n_first = db.execute("SELECT count(*) FROM main").fetchone()[0]

            tlist = ", ".join(sql_path(f) for f in trades)
            db.execute(f"""
                CREATE TEMP TABLE tape AS
                SELECT market_id, ts::BIGINT AS ts, avg(price)::DOUBLE AS price
                FROM read_parquet([{tlist}])
                WHERE market_id IN (SELECT mid FROM legs) AND ts >= {start - HOUR} AND ts < {end}
                GROUP BY market_id, ts""")
            db.execute("""
                CREATE TEMP TABLE marked AS
                SELECT j.id, j.i,
                    CASE WHEN j.o = 'token1' THEN t.price ELSE 1 - t.price END AS lp,
                    j.ts - t.ts AS age
                FROM judged j
                ASOF LEFT JOIN tape t ON j.mid = t.market_id AND j.ts >= t.ts""")
            db.execute(f"""
                CREATE TEMP TABLE prod AS
                SELECT id, product(lp) AS product, max(age) AS age, count(lp) AS nlp
                FROM marked GROUP BY id""")

            def pull(sql):
                t = db.execute(sql).fetchnumpy()
                return {k: np.asarray(v) for k, v in t.items()}

            def pack(table, extra=""):
                d = pull(f"SELECT price, win::DOUBLE AS win, usd, ts FROM {table} {extra}")
                if len(d.get("price", [])) == 0:
                    return {"n": 0}
                return measure(d["price"].astype(float), d["win"].astype(float),
                               d["usd"].astype(float), d["ts"].astype(np.int64), start, rng)

            before = pack("main0")
            main = pack("main")
            by_legs = {str(k): pack("main", f"WHERE n_legs = {k}") for k in (3, 4, 5)}
            by_legs["6+"] = pack("main", "WHERE n_legs >= 6")
            db.execute("""
                CREATE TEMP TABLE two_first AS
                SELECT * FROM kept WHERE n_legs = 2 AND nset = nleg AND NOT late
                QUALIFY row_number() OVER (PARTITION BY combo_id ORDER BY ts, id) = 1""")
            two = pack("two_first")
            every_rows = db.execute("""
                SELECT price, win::DOUBLE AS win, usd, ts FROM kept
                WHERE n_legs >= 3 AND nset = nleg AND NOT late""").fetchnumpy()
            every = measure(np.asarray(every_rows["price"], float), np.asarray(every_rows["win"], float),
                            np.asarray(every_rows["usd"], float), np.asarray(every_rows["ts"], np.int64),
                            start, rng) if len(every_rows["price"]) else {"n": 0}
            months = {}
            for row in db.execute("SELECT DISTINCT strftime(to_timestamp(ts), '%Y-%m') FROM main ORDER BY 1").fetchall():
                months[row[0]] = pack("main", f"WHERE strftime(to_timestamp(ts), '%Y-%m') = '{row[0]}'")
            mk = db.execute("""
                SELECT avg(m.price - p.product), avg(m.price) / avg(p.product), count(*)
                FROM main m JOIN prod p USING (id)
                WHERE p.nlp = m.n_legs AND p.age <= 3600 AND p.product > 0""").fetchone()
            sens = db.execute("""
                SELECT price, win_split::DOUBLE AS win, usd, ts FROM kept
                WHERE n_legs >= 3 AND nunset = 0 AND NOT late
                QUALIFY row_number() OVER (PARTITION BY combo_id ORDER BY ts, id) = 1""").fetchnumpy()
            sensitivity = measure(np.asarray(sens["price"], float), np.asarray(sens["win"], float),
                                  np.asarray(sens["usd"], float), np.asarray(sens["ts"], np.int64), start, rng) if len(sens["price"]) else {"n": 0}

            counts = {"fills": n_fills, "buys": n_buys, "yes": n_yes, "price": n_price,
                      "legs_ge3": n_ge3, "cross_event": n_cross, "unsettled": n_unset,
                      "split": n_split, "settled": n_settled, "late": n_late,
                      "first_before_listed_end": n_first0, "first": n_first}
            result = {"counts": counts, "before_listed_end": before, "main": main,
                      "by_legs": by_legs, "two_legs": two, "every_purchase": every,
                      "months": months, "markup": {"n": int(mk[2] or 0),
                                                   "price_minus_product": None if mk[0] is None else float(mk[0]),
                                                   "price_over_product": None if mk[1] is None else float(mk[1])},
                      "split_as_win": sensitivity, "verdict": verdict(main),
                      "start": start, "end": end, "legs_end": legs_end}
            report.seek(0)
            report.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
            report.truncate()
    show(result)
    return result


def show(r):
    c, m = r["counts"], r["main"]
    print("step\tn")
    for k, v in c.items():
        print(f"{k}\t{v}")
    if m["n"]:
        lo, hi = m["range_95"]
        print(f"main\tn {m['n']}\toverpay {m['overpay']:+.4f}\t95% [{lo:+.4f}, {hi:+.4f}]\t"
              f"price {m['price']:.4f}\twin {m['win']:.4f}\t{r['verdict']}")
        b = r["before_listed_end"]
        print(f"before_listed_end\tn {b['n']}\toverpay {b['overpay']:+.4f}")
        mk = r["markup"]
        if mk["n"]:
            print(f"markup\tn {mk['n']}\tprice-product {mk['price_minus_product']:+.4f}")
    else:
        print("main\tn 0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fetch", "score"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--fills", default="data/combo-test/fills-*.parquet")
    parser.add_argument("--combos", type=Path, default=Path("data/combos.parquet"))
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--legs-end", default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("results-combo"))
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            fetch(args.data_dir)
        else:
            start, end = epoch(args.start), epoch(args.end)
            legs = epoch(args.legs_end or args.end)
            score(args.data_dir, args.fills, args.combos, start, end, legs, args.results_dir)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
