# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["duckdb", "numpy", "pytz"]
# ///
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import duckdb
import numpy as np

from calibrate import SNAPSHOTS, connect, logistic, logit, sigmoid, sql_path

SOURCE = "https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data/resolve/v2026-12-24.1/2026-12-24"
# Whose YES direction quant.side records, as proven by `check-side`.
SIDE_IS = "taker"
DAY = 86400
LAG = 3 * DAY


def epoch(text):
    return int(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp())


BOUNDS = [epoch(d) for d in ("2025-10-01", "2025-11-01", "2025-12-01", "2026-01-01", "2026-02-01")]
MONTHS = ("2025-10", "2025-11", "2025-12", "2026-01")
DEC, JAN, END = BOUNDS[2:]
STARTS = (DEC, JAN)  # train on December, test on January
HORIZONS = {"1d": DAY, "1h": 3600}


@contextlib.contextmanager
def session(data, memory="4GB", remote=False):
    with TemporaryDirectory(dir=data, prefix="tmp-") as tmp, connect(Path(tmp)) as db:
        db.execute(f"SET memory_limit = '{memory}'; SET enable_progress_bar = false")
        if remote:
            db.execute("INSTALL httpfs; LOAD httpfs; SET http_retries = 8; SET http_retry_wait_ms = 2000")
        yield db


def check_side(data):
    # Every December row group spans half the month and transaction_hash is 22 MB per group,
    # so the windows also read only the first December row group. Both files are aligned.
    windows = " OR ".join(f"(timestamp >= {epoch(d) + 43200} AND timestamp < {epoch(d) + 46800})"
                          for d in ("2025-12-03", "2025-12-08", "2025-12-12"))

    def read(name, columns):
        with session(data, remote=True) as db:
            url = f"'{SOURCE}/{name}.parquet'"
            first, n = db.execute(f"""
                SELECT first, n FROM (
                    SELECT (sum(row_group_num_rows) OVER (ORDER BY row_group_id) - row_group_num_rows)::BIGINT AS first,
                           row_group_num_rows AS n, stats_min_value::BIGINT AS lo
                    FROM parquet_metadata({url}) WHERE path_in_schema = 'timestamp')
                WHERE lo >= {DEC} ORDER BY first LIMIT 1""").fetchone()
            return db.execute(f"""
                SELECT transaction_hash, log_index, {columns} FROM read_parquet({url}, file_row_number = true)
                WHERE file_row_number >= {first} AND file_row_number < {first + n} AND ({windows})""").fetchnumpy()

    with ThreadPoolExecutor(2) as pool, session(data) as db:
        jobs = {"q": pool.submit(read, "quant", "side"),
                "t": pool.submit(read, "trades", "maker_direction, taker_direction, nonusdc_side")}
        for name, job in jobs.items():
            db.register(name, job.result())

        def rate(who):
            return f"""avg(coalesce(side IN ('BUY', 'SELL') AND {who}_direction IN ('BUY', 'SELL')
                AND nonusdc_side IN ('token1', 'token2')
                AND (side = 'BUY') = (({who}_direction = 'BUY') = (nonusdc_side = 'token1')), false)::INT)"""

        n, tokens, maker, taker = db.execute(f"""
            SELECT count(*), count(DISTINCT nonusdc_side) FILTER (WHERE nonusdc_side IN ('token1', 'token2')),
                   {rate('maker')}, {rate('taker')}
            FROM q JOIN t USING (transaction_hash, log_index)""").fetchone()
    print(f"rows\t{n}\nmaker match\t{maker}\ntaker match\t{taker}")
    if n < 2000 or tokens < 2:
        raise ValueError("Need at least 2000 joined rows covering token1 and token2")
    rates = {"maker": maker, "taker": taker}
    found = [who for who, r in rates.items() if r >= 0.999 and min(rates.values()) <= 0.001]
    if not found:
        raise ValueError("quant.side matches neither maker nor taker cleanly")
    if found[0] != SIDE_IS:
        raise ValueError(f"quant.side is the {found[0]}'s but SIDE_IS is {SIDE_IS!r}")
    print(f"quant.side is the {found[0]}'s YES direction")


def eligible(db, data):
    """Same rules as calibrate.snapshots(), cut at 2026-02-01."""
    db.execute(r"""
        CREATE TEMP TABLE markets AS
        WITH source AS (
            SELECT try_cast(id AS INTEGER) AS market_id, nullif(event_id, '') AS event_id,
                closed, end_date,
                try_cast(regexp_extract(event_slug,
                    '(?:^|[^0-9])([0-9]{4}-[0-9]{2}-[0-9]{2})(?:[^0-9]|$)', 1) AS DATE)::TIMESTAMPTZ AS day,
                CASE WHEN closed THEN try_cast(regexp_extract(outcome_prices,
                    '^\s*\[\s*[''"]?([^,''"\]\s]+)', 1) AS DOUBLE) END AS final
            FROM read_parquet(?)
        ), timed AS (
            SELECT *, day IS NOT NULL AND (end_date IS NULL OR end_date < day
                OR end_date > day + INTERVAL '36 hours') AS fallback
            FROM source
        ), scheduled AS (
            SELECT market_id, event_id, closed,
                CASE WHEN final BETWEEN 0 AND 0.01 THEN 0 WHEN final BETWEEN 0.99 AND 1 THEN 1 END AS outcome,
                CASE WHEN fallback THEN day + INTERVAL '12 hours' ELSE end_date END AS sched_ts
            FROM timed
        ), spanned AS (
            SELECT *, min(sched_ts) OVER e AS first,
                date_trunc('month', min(sched_ts) OVER e) = date_trunc('month', max(sched_ts) OVER e) AS whole
            FROM scheduled
            WHERE coalesce(closed, false) AND outcome IS NOT NULL AND sched_ts < TIMESTAMPTZ '2026-12-16'
                AND market_id IS NOT NULL AND event_id IS NOT NULL
            WINDOW e AS (PARTITION BY event_id)
        )
        SELECT market_id, event_id, outcome, sched_ts, epoch(sched_ts) AS deadline,
            (dense_rank() OVER (ORDER BY event_id))::INTEGER AS event,
            floor(epoch(first) / 86400)::INTEGER AS day,
            CASE WHEN NOT whole OR sched_ts < TIMESTAMPTZ '2025-12-01' THEN -1
                 WHEN sched_ts < TIMESTAMPTZ '2026-01-01' THEN 0 ELSE 1 END::INTEGER AS month
        FROM spanned WHERE sched_ts < TIMESTAMPTZ '2026-02-01'
        """, [str(data / "markets.parquet")])
    assert db.execute(f"SELECT count(*) FROM markets WHERE deadline >= {END}").fetchone()[0] == 0
    shared, bad = db.execute("""
        SELECT count(*), count(*) FILTER (WHERE s.sched_ts IS DISTINCT FROM m.sched_ts
            OR s.event_id IS DISTINCT FROM m.event_id OR s.outcome IS DISTINCT FROM m.outcome)
        FROM read_parquet(?) s JOIN markets m USING (market_id)""", [str(data / SNAPSHOTS)]).fetchone()
    assert shared and not bad, f"{bad} of {shared} snapshot rows disagree with markets"


def fetch(data):
    out = data / "wallet_trades"
    out.mkdir(exist_ok=True)
    todo = [i for i, m in enumerate(MONTHS) if not (out / f"{m}.parquet").exists()]
    if not todo:
        return
    buys, sells = ("BUY", "SELL") if SIDE_IS == "maker" else ("SELL", "BUY")
    with TemporaryDirectory(dir=data, prefix="tmp-") as tmp:
        table = sql_path(Path(tmp) / "markets.parquet")
        with session(data) as db:
            eligible(db, data)
            db.execute(f"COPY (SELECT market_id::VARCHAR AS id, market_id, deadline - 3600 AS cutoff FROM markets) TO {table}")

        def month(i):
            path = out / f"{MONTHS[i]}.parquet"
            part = path.with_suffix(".parquet.part")
            for attempt in range(4):
                try:
                    began = time.time()
                    with session(data, "5GB", remote=True) as db:
                        db.execute(f"""
                            COPY (
                                SELECT t.timestamp::BIGINT AS ts, m.market_id, t.price::FLOAT AS price,
                                    (CASE t.side WHEN '{buys}' THEN t.token_amount WHEN '{sells}' THEN -t.token_amount
                                        ELSE error('unknown side') END)::FLOAT AS q,
                                    hash(t.maker)::UBIGINT AS maker, hash(t.taker)::UBIGINT AS taker
                                FROM (SELECT timestamp, market_id, price, token_amount, side, maker, taker
                                      FROM read_parquet('{SOURCE}/quant.parquet')
                                      WHERE timestamp >= {BOUNDS[i]} AND timestamp < {BOUNDS[i + 1]}
                                        AND price BETWEEN 0.02 AND 0.98) t
                                JOIN read_parquet({table}) m ON t.market_id = m.id
                                WHERE t.timestamp <= m.cutoff
                            ) TO {sql_path(part)} (FORMAT PARQUET, COMPRESSION ZSTD)""")
                    part.rename(path)
                    print(f"{path}\t{path.stat().st_size / 1e6:.0f} MB\t{time.time() - began:.0f} s", flush=True)
                    return
                except duckdb.Error as exc:
                    part.unlink(missing_ok=True)
                    if attempt == 3:
                        raise
                    print(f"{path}\tretry after {str(exc)[:200]}", flush=True)
                    time.sleep(30)

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(month, todo[::-1]))


def load(db, data):
    files = [data / "wallet_trades" / f"{m}.parquet" for m in MONTHS]
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"Missing {f}; run fetch first")
    eligible(db, data)
    db.execute(f"""
        CREATE TEMP VIEW legs AS
        WITH t AS (SELECT ts, market_id, price::DOUBLE AS price, q::DOUBLE AS q, maker, taker
                   FROM read_parquet([{', '.join(map(sql_path, files))}]) WHERE q <> 0)
        SELECT ts, market_id, price, maker AS wallet, q FROM t
        UNION ALL
        SELECT ts, market_id, price, taker AS wallet, -q AS q FROM t;

        CREATE TEMP TABLE sample AS
        SELECT (row_number() OVER (ORDER BY s.market_id, s.horizon) - 1)::INTEGER AS row,
            s.market_id, m.event, m.day, m.month, s.horizon, s.price::DOUBLE AS price, m.outcome,
            m.deadline - CASE s.horizon WHEN '1d' THEN {HORIZONS['1d']} ELSE {HORIZONS['1h']} END AS cutoff
        FROM read_parquet({sql_path(data / SNAPSHOTS)}) s JOIN markets m USING (market_id)
        WHERE s.part = 'older' AND s.horizon IN ('1d', '1h') AND m.month >= 0;
        """)
    assert db.execute(f"SELECT count(*) FROM sample JOIN markets USING (market_id) WHERE deadline >= {END}").fetchone()[0] == 0


def history(db):
    """Sum z's two terms per wallet, event and the first month start that may use the market."""
    db.execute(f"""
        CREATE TEMP TABLE history AS
        SELECT wallet, event, month, stage, max(deadline) AS last,
            sum(q * (outcome - price)) AS num, sum(abs(q) * sqrt(price * (1 - price))) AS den
        FROM legs JOIN (SELECT *, CASE WHEN deadline + {LAG} < {STARTS[0]} THEN 0
                                       WHEN deadline + {LAG} < {STARTS[1]} THEN 1 ELSE 2 END AS stage
                        FROM markets) USING (market_id)
        GROUP BY wallet, event, month, stage""")


def event_z(where):
    return f"""SELECT wallet, event, sum(num) / sum(den) AS z, max(last) AS last
               FROM history WHERE {where} GROUP BY wallet, event"""


def build_skill(db):
    db.execute("CREATE TEMP TABLE skill (month INTEGER, idx INTEGER, wallet UBIGINT, events INTEGER, skill DOUBLE)")
    for month, start in enumerate(STARTS):
        db.execute(f"CREATE OR REPLACE TEMP TABLE used AS {event_z(f'last + {LAG} < {start}')}")
        assert db.execute(f"SELECT count(*) FROM used WHERE last + {LAG} >= {start}").fetchone()[0] == 0
        db.execute(f"""
            INSERT INTO skill
            SELECT {month}, row_number() OVER (ORDER BY wallet) - 1, wallet, count(*), sum(z) / (count(*) + 20)
            FROM used GROUP BY wallet HAVING count(*) >= 10""")
    db.execute("DROP TABLE used")


def build_positions(db):
    db.execute("""
        CREATE TEMP TABLE positions AS
        WITH netted AS (
            SELECT row, idx, sum(q) AS net, sum(abs(q) * l.price) / sum(abs(q)) AS vwap, max(ts) AS last
            FROM legs l JOIN sample s USING (market_id) JOIN skill k ON k.month = s.month AND k.wallet = l.wallet
            WHERE ts <= cutoff
            GROUP BY row, idx)
        SELECT row, idx, last, sign(net) * sqrt(abs(net) * CASE WHEN net > 0 THEN vwap ELSE 1 - vwap END) AS w
        FROM netted WHERE net <> 0""")
    assert db.execute("SELECT count(*) FROM positions JOIN sample USING (row) WHERE last > cutoff").fetchone()[0] == 0


def signal(row, idx, w, skill, n):
    total = np.bincount(row, np.abs(w), n)
    return np.bincount(row, w * skill[idx], n) / np.where(total > 0, total, 1)


def shuffle(skill, events, rng):
    out = skill.copy()
    for group in np.array_split(np.argsort(events, kind="stable"), 10):
        out[group] = skill[rng.permutation(group)]
    return out


def fit(x, y, w):
    """calibrate.logistic for several predictors."""
    design = np.column_stack((np.ones(len(y)), x))
    beta = np.zeros(design.shape[1])
    for _ in range(50):
        z = design @ beta
        p = sigmoid(z)
        hessian = design.T @ ((w * p * sigmoid(-z))[:, None] * design)
        step = np.linalg.lstsq(hessian, design.T @ (w * (y - p)), rcond=None)[0]
        beta += step / max(1, np.max(np.abs(design @ step)) / 5)
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta


def loss(z, y):
    return np.logaddexp(0, (1.0 - 2.0 * y) * z)


def redraw(n, rng):
    return rng.multinomial(n, np.full(n, 1 / n), size=1000).astype(float)


def interval(draws):
    return np.quantile(draws, [0.025, 0.975]).tolist()


def persistence(db, rng):
    """Test 1. Deciles over every wallet scored on 1 January; mean z over (wallet, event) pairs."""
    cells = db.execute(f"""
        WITH ranked AS (
            SELECT wallet, ((row_number() OVER (ORDER BY skill, wallet) - 1) * 10 // count(*) OVER ())::INTEGER AS decile
            FROM skill WHERE month = 1),
        days AS (SELECT DISTINCT event, day FROM markets WHERE month = 1)
        SELECT day, decile, sum(z) AS total, count(*)::DOUBLE AS n
        FROM ({event_z('month = 1')}) JOIN ranked USING (wallet) JOIN days USING (event)
        GROUP BY ALL ORDER BY ALL""").fetchnumpy()
    days, d = np.unique(cells["day"], return_inverse=True)
    total, n = np.zeros((len(days), 10)), np.zeros((len(days), 10))
    total[d, cells["decile"]], n[d, cells["decile"]] = cells["total"], cells["n"]
    means = total.sum(0) / n.sum(0)
    m = redraw(len(days), rng)
    t, c = m @ total[:, [0, 9]], m @ n[:, [0, 9]]
    low, high = interval(t[:, 1] / c[:, 1] - t[:, 0] / c[:, 0])
    return {"pairs": int(n.sum()), "dates": len(days), "decile_mean_z": means.tolist(),
            "top_minus_bottom": float(means[9] - means[0]), "range_95": [low, high], "passed": low > 0}


def blend(sample, mask, signals, rng):
    """Test 2 for one horizon. signals: [real, flat, *shuffles] x rows."""
    price, y, month = sample["price"][mask], sample["outcome"][mask].astype(float), sample["month"][mask]
    if not np.all((0 < price) & (price < 1)):
        raise ValueError("Raw log loss requires prices strictly between zero and one")
    x, signals = logit(price, clip=True), signals[:, mask]
    _, group, counts = np.unique(sample["event"][mask], return_inverse=True, return_counts=True)
    w = 1 / counts[group]
    train, test = month == 0, month == 1
    a, b = logistic(x[train], y[train], w[train])
    platt = loss(a + b * x[test], y[test])

    def run(s):
        s = s / (s[train].std() or 1.0)
        beta = fit(np.column_stack((x[train], s[train])), y[train], w[train])
        return beta, loss(beta[0] + beta[1] * x[test] + beta[2] * s[test], y[test])

    mean = lambda v: float(np.average(v, weights=w[test]))
    beta, blended = run(signals[0])
    flat = mean(platt - run(signals[1])[1])
    shuffles = np.array([mean(platt - run(s)[1]) for s in signals[2:]])
    gain = mean(platt - blended)
    days, d = np.unique(sample["day"][mask][test], return_inverse=True)
    m = redraw(len(days), rng)
    draws = (m @ np.bincount(d, (platt - blended) * w[test])) / (m @ np.bincount(d, w[test]))
    beaten = int((gain > shuffles).sum())
    beats = bool(gain > shuffles.mean() and beaten >= 19)
    return {"rows": int(test.sum()), "events": len(np.unique(group[test])), "dates": len(days),
            "raw_loss": mean(loss(logit(price[test]), y[test])), "platt_loss": mean(platt),
            "blend_loss": mean(blended), "gain": gain, "gain_percent": 100 * gain / mean(platt),
            "range_95": interval(draws), "platt_coefficients": {"intercept": a, "slope": b},
            "coefficients": dict(zip(("intercept", "slope", "s"), beta.tolist())),
            "share_nonzero_s": float((signals[0, test] != 0).mean()),
            "shuffle_control": {"mean_gain": float(shuffles.mean()), "max_gain": float(shuffles.max()),
                                "beaten": beaten, "passed": beats},
            "flat_control": {"gain": flat, "passed": gain > flat},
            "passed": bool(gain >= 0.001 and beats and gain > flat)}


def score(data, results):
    path = results / "score.json"
    if path.exists():
        raise FileExistsError(f"Refusing to score again: {path} exists")
    rng = np.random.default_rng(1606)
    with session(data) as db:
        load(db, data)
        results.mkdir(parents=True, exist_ok=True)
        with path.open("x") as report:
            report.write('{"status": "incomplete"}\n')
            report.flush()
            history(db)
            build_skill(db)
            build_positions(db)
            sample = db.execute("SELECT event, day, month, horizon = '1d' AS daily, price, outcome FROM sample ORDER BY row").fetchnumpy()
            signals = np.zeros((22, len(sample["price"])))
            counts = {}
            for month, name in enumerate(("december", "january")):
                k = db.execute(f"SELECT events, skill FROM skill WHERE month = {month} ORDER BY idx").fetchnumpy()
                p = db.execute(f"SELECT row, idx, w FROM positions JOIN sample USING (row) WHERE month = {month}").fetchnumpy()
                variants = [k["skill"], np.ones_like(k["skill"])] + [shuffle(k["skill"], k["events"], rng) for _ in range(20)]
                for i, v in enumerate(variants):
                    signals[i] += signal(p["row"], p["idx"], p["w"], v, signals.shape[1])
                here = sample["month"] == month
                counts[name] = {"rows": int(here.sum()), "events": len(np.unique(sample["event"][here])),
                                "dates": len(np.unique(sample["day"][here])), "wallets_scored": len(k["skill"])}
            test1 = persistence(db, rng)
            test2 = {h: blend(sample, sample["daily"] == (h == "1d"), signals, rng) for h in HORIZONS}
            go = test1["passed"] and any(r["passed"] for r in test2.values())
            result = {"counts": counts, "test1": test1, "test2": test2, "decision": "go" if go else "stop"}
            report.seek(0)
            report.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
            report.truncate()
    show(result)
    return result


def show(r):
    span = lambda v: f"[{v[0]:+.5f}, {v[1]:+.5f}]"
    print("month\trows\tevents\tdates\twallets")
    for name, c in r["counts"].items():
        print(name, *c.values(), sep="\t")
    t = r["test1"]
    print(f"test1\ttop-bottom {t['top_minus_bottom']:+.5f}\t95% {span(t['range_95'])}\t{'pass' if t['passed'] else 'fail'}")
    print("deciles\t" + " ".join(f"{v:+.4f}" for v in t["decile_mean_z"]))
    print("test2\traw\tplatt\tblend\tgain\t%\t95% by date\ta,b,s\tS!=0\tshuffle mean/max (beaten)\tflat")
    for h, c in r["test2"].items():
        s = c["shuffle_control"]
        print(h, *(f"{c[k]:.5f}" for k in ("raw_loss", "platt_loss", "blend_loss", "gain")), f"{c['gain_percent']:.2f}",
              span(c["range_95"]), ",".join(f"{v:.3f}" for v in c["coefficients"].values()), f"{c['share_nonzero_s']:.3f}",
              f"{s['mean_gain']:+.5f}/{s['max_gain']:+.5f} ({s['beaten']}/20)", f"{c['flat_control']['gain']:+.5f}", sep="\t")
    print(f"decision\t{r['decision']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check-side", "fetch", "score"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results-wallet"))
    args = parser.parse_args()
    try:
        if args.command == "check-side":
            check_side(args.data_dir)
        elif args.command == "fetch":
            fetch(args.data_dir)
        else:
            score(args.data_dir, args.results_dir)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
