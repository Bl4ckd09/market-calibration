# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["duckdb", "numpy", "matplotlib", "pytz"]
# ///
import argparse
import csv
import json
from pathlib import Path
import re

import duckdb
import numpy as np

METHOD = "causal-v2"
SNAPSHOTS = "snapshots-v2.parquet"
HORIZONS = ("30d", "7d", "1d", "1h")
SPORTS = """epl nba wnba nbasl nhl nfl mlb mls nwsl cbb cwbb cfb ncaab ncaaf ufc f1
atp wta itf utr ppa pga kft dpwt indycar nascar boxing zuffa chess pdcdarts pdc ucl uel
uwcl unl lal elc sea col clf arg fl1 bra es2 bun mex enl el1 el2 bra2 argpn ere modus
itsb spl col1 ahl tur fif por uslc usl1 nor hok jap bl2 ja2 fr2 serc chi kor per1 rou1
rus cze1 scop swe bol1 tur2 ned2 gtm ukr1 pol mar1 egy1 khl den ptc j2100 chi1 fifwc
swe2 ecu1 bel1 col2 uru1 svk1 nor2 cdr cde kbo idn1 idn2 srb kor2 chl2 hr1 fpd nirl1
conl bul ven1 chi2 uzb1 sui efl sud kaz1 scoc es3 aus gre1 euroleague aut fin1 acle
isr hun isp lib aze1 aze2 bel2 wsl wsl2 saf1 slo tha1 npb dehl snhl bra3 cehl lec
est1 irl1 shl j1100 isl1 dfb uae1 nls u20wwc lva1 atc canpl qat1 mlp bl3 nln ja3
wwcquefa afcq ltu1 brco liiga grc acl2 itc par1 sclc auc cpbl cafcl pt2 craus mex2
rutopft blr1 uef fro1 ruurc crsou crban skc caf aflw afl crind argcopa cfl hockeychl
crwt20wcgq rusrp aseanc geo1 asean acn uwec cru19wc cruae wch ipl tpe1 pll rueuchamp
rlnrl rlsuper ruprem wbc daviscup crwpl20 crwncl cof chfa mwoh"""
COINS = r"(?:bitcoin|btc|ether(?:eum)?|eth|solana|sol|xrp|ripple|dogecoin|doge|bnb|hype|hyperliquid|zcash|zec|cardano|ada|litecoin|ltc|sui|avax|pepe|link)"
ASSETS = r"(?:xau|xag|wti|brent|natgas|crude-oil|gold|silver|spx|spy|qqq|nasdaq|dow|aapl|amzn|googl?|msft|nvda|meta|tsla|mstr|coin|pltr|amd|nflx|intc|s-p-500)"
RULES = tuple((label, re.compile(pattern)) for label, pattern in (
    ("esports", r"^(?:cs2|lol|dota2|val|valorant|r6siege|mlbb|ow|sc2|nlc|codmw|rl|dreamleague|worlds-20\d\d|lck|lpl|vct|iem)-|-(?:league-of-legends|counter-strike|valorant|dota-2)-"),
    ("weather", r"\b(?:temperature|rainfall|snowfall|weather|heat-index|hurricane|tropical-storm|precipitation|wind-speed)\b"),
    ("posts and culture", r"\b(?:tweets?|tweet-count|social-media-posts|box-office|spotify|billboard|grammys?|oscars?|emmys?|eurovision|rotten-tomatoes|met-gala|youtube-views|of-posts|blue-checkmark)\b"),
    ("sports", r"^(?:" + "|".join(SPORTS.split()) + r"|setka[a-z]+|cric[a-z0-9]+|bk[a-z0-9]+|vb[a-z0-9]+|hb[a-z0-9]+|wtt[a-z]*)-(?:[a-z0-9]+-[a-z0-9]+-\d{4}-\d{2}-\d{2}\b)"),
    ("sports", r"\b(?:nba|wnba|nhl|nfl|mlb|mls|nwsl|ncaab|ncaaf|cbb|cfb|ufc|f1|formula-1|atp|wta|epl|uefa|fifa|eurobasket|bundesliga|serie-a|la-liga|premier-league|champions-league|world-cup|super-bowl|stanley-cup|world-series|grand-prix|ballon-d-?or|golden-boot|pga|golf|pickleball|cricket|basketball|baseball|tennis|wimbledon|olympics|gold-medal|march-madness|copa-am[eé]rica|carabao-cup|play-in-tournament|pro-football|head-coach|touchdown-scorers?|starting-qb|point-streak|fights?-to-go-the-distance)\b"),
    ("crypto up or down", rf"\b(?:polyv2)?{COINS}-(?:updown|up-or-down)\b"),
    ("crypto price levels", rf"^(?:will-)?{COINS}-(?:\d[\dkpt]*\b|(?:(?!\b(?:etf|election)\b).)*\b(?:price|above|below|reach|hit|dip|close|highest|lowest|market-cap|all-time-high|candle)\b)|\b(?:price-of|market-cap-of)-{COINS}\b"),
    ("stocks and commodities", rf"^(?:will-)?{ASSETS}-(?:updown|up-or-down|above|below|prices?|close[ds]?|hit|reach|dip|all-time-high|highest|lowest|market-cap)\b|\b(?:stock-price|stocks?|federal-reserve|fed-interest-rates|interest-rate|treasury-yield|nonfarm-payrolls|unemployment-rate|inflation|cpi|oil-price|earnings)\b"),
    ("politics and world", r"\b(?:elections?|electoral|primar(?:y|ies)|president(?:ial)?|senate|congress|parliament|governor|mayor|prime-minister|supreme-court|joint-chiefs-of-staff|nominee|impeach[a-z]*|ceasefire|invasion|sanctions|government|tariffs?|trump|biden|harris|putin|zelenskyy?|ukraine|russia|israel|iran|gaza|hamas|nato|taiwan|republicans?|democrats?|cabinet|shutdown|referendum|netanyahu|khamenei|white-house)\b"),
))


def topic(event_slug, question):
    slug = (event_slug or "").lower()
    title = re.sub(r"\s+", "-", (question or "").lower())
    for label, pattern in RULES:
        if pattern.search(slug) or pattern.search(title):
            return label
    return "other"


def connect(data):
    return duckdb.connect(config={"memory_limit": "8GB", "threads": 6, "timezone": "UTC",
                                   "temp_directory": str(data / "tmp"), "preserve_insertion_order": False})


def sql_path(path):
    return "'" + str(path).replace("'", "''") + "'"


def snapshots(data):
    months = sorted((data / "trades").glob("????-??.parquet"))
    if not months:
        raise ValueError("No completed monthly trade files")
    with connect(data) as db:
        db.execute(r"""
            CREATE TEMP TABLE scheduled AS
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
            )
            SELECT market_id, event_id, closed, fallback,
                CASE WHEN final BETWEEN 0 AND 0.01 THEN 0 WHEN final BETWEEN 0.99 AND 1 THEN 1 END AS outcome,
                CASE WHEN fallback THEN day + INTERVAL '12 hours' ELSE end_date END AS sched_ts
            FROM timed
            """, [str(data / "markets.parquet")])
        db.execute("""
            CREATE TEMP TABLE filtered AS
            SELECT *, CASE WHEN NOT coalesce(closed, false) THEN 'not closed'
                           WHEN outcome IS NULL THEN 'not decisive'
                           WHEN sched_ts IS NULL THEN 'missing schedule'
                           WHEN sched_ts >= TIMESTAMPTZ '2026-12-16' THEN 'after 2026-12-15'
                           WHEN market_id IS NULL OR event_id IS NULL THEN 'missing market or event id'
                      END AS reason
            FROM scheduled
            """)
        db.execute("""
            CREATE TEMP TABLE eligible AS
            WITH parts AS (
                SELECT event_id, CASE WHEN max(sched_ts) < TIMESTAMPTZ '2026-07-01' THEN 'older'
                    WHEN min(sched_ts) >= TIMESTAMPTZ '2026-07-01' THEN 'newer' ELSE 'dropped' END AS part
                FROM scheduled WHERE event_id IS NOT NULL GROUP BY event_id
            )
            SELECT market_id, event_id, outcome, sched_ts, epoch(sched_ts) AS deadline, fallback, part
            FROM filtered JOIN parts USING (event_id) WHERE reason IS NULL
            """)
        removed = dict(db.execute("""
            SELECT reason, count(*) FROM filtered WHERE reason IS NOT NULL GROUP BY reason
            UNION ALL SELECT 'cross-split event', count(*) FROM eligible WHERE part = 'dropped'
            """).fetchall())
        for label in ("not closed", "not decisive", "missing schedule", "after 2026-12-15",
                      "missing market or event id", "cross-split event"):
            print(f"markets\t{label}\t{removed.get(label, 0)}")
        db.execute("DROP TABLE filtered; DROP TABLE scheduled")
        db.execute("""
            CREATE TEMP TABLE slots AS
            SELECT * FROM (VALUES (1,'30d',2592000,172800), (2,'7d',604800,86400),
                                  (3,'1d',86400,21600), (4,'1h',3600,3600)) s(slot,horizon,seconds,max_age);
            CREATE TEMP TABLE monthly (market_id INTEGER, slot INTEGER,
                ts BIGINT, price_sum DOUBLE, n BIGINT, volume DOUBLE, prior DOUBLE);
            """)
        # Aggregate each trade once. Only the current bucket can contain trades exactly at its cutoff.
        for month in months:
            db.execute("""
                INSERT INTO monthly
                WITH matched AS (
                    SELECT t.market_id, t.ts::BIGINT AS ts, t.price, t.usd, m.deadline,
                        CASE WHEN t.ts <= m.deadline - 2592000 THEN 1
                             WHEN t.ts <= m.deadline - 604800 THEN 2
                             WHEN t.ts <= m.deadline - 86400 THEN 3 ELSE 4 END AS slot
                    FROM read_parquet(?) t JOIN eligible m USING (market_id)
                    WHERE t.ts <= m.deadline - 3600
                ), timed AS (
                    SELECT *, max(ts) FILTER (WHERE price IS NOT NULL)
                        OVER (PARTITION BY market_id, slot) AS latest
                    FROM matched
                )
                SELECT market_id, slot, latest,
                    sum(price::DOUBLE) FILTER (WHERE ts = latest),
                    count(price) FILTER (WHERE ts = latest),
                    sum(usd::DOUBLE), sum(usd::DOUBLE) FILTER (WHERE ts < deadline - seconds)
                FROM timed JOIN slots USING (slot) GROUP BY market_id, slot, latest
                """, [str(month)])
        db.execute("""
            CREATE TEMP TABLE candidates AS
            WITH latest AS (
                SELECT *, max(ts) OVER (PARTITION BY market_id, slot) AS final_ts FROM monthly
            ), totals AS (
                SELECT market_id, slot,
                    CASE WHEN final_ts IS NOT NULL THEN struct_pack(ts := final_ts,
                        price := sum(price_sum) FILTER (WHERE ts = final_ts)
                               / sum(n) FILTER (WHERE ts = final_ts)) END AS last,
                    sum(volume) AS volume, sum(prior) AS prior
                FROM latest GROUP BY market_id, slot, final_ts
            ), cumulative AS (
                SELECT market_id, horizon, part, event_id, sched_ts, outcome, fallback, max_age,
                    last_value(last IGNORE NULLS) OVER w AS last_trade,
                    coalesce(sum(volume) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)
                        + coalesce(prior, 0) AS usd_before,
                    deadline - seconds AS cutoff
                FROM eligible CROSS JOIN slots LEFT JOIN totals USING (market_id, slot)
                WINDOW w AS (PARTITION BY market_id ORDER BY slot)
            )
            SELECT market_id, event_id, horizon, last_trade.price AS price, outcome, usd_before,
                cutoff - last_trade.ts AS age_seconds, sched_ts, fallback, part,
                CASE WHEN fallback AND horizon = '1h' THEN 'fallback excludes 1h'
                     WHEN last_trade IS NULL THEN 'no prior price'
                     WHEN part = 'newer' AND least(cutoff, last_trade.ts) < epoch(TIMESTAMPTZ '2026-07-01')
                         THEN 'before July boundary'
                     WHEN cutoff - last_trade.ts > max_age THEN 'stale price'
                     WHEN usd_before < 1000 THEN 'under 1000 prior USD' END AS reason
            FROM cumulative
            """)
        removed = {(reason, horizon): count for reason, horizon, count in db.execute("""
            SELECT reason, horizon, count(*) FROM candidates WHERE reason IS NOT NULL
            GROUP BY reason, horizon
            """).fetchall()}
        for horizon in HORIZONS:
            for reason in ("fallback excludes 1h", "no prior price", "before July boundary", "stale price", "under 1000 prior USD"):
                print(f"markets\t{reason}\t{horizon}\t{removed.get((reason, horizon), 0)}")
        db.create_function("classify", topic, [str, str], str, null_handling="special")
        db.execute("""
            CREATE TEMP TABLE labels AS
            WITH ids AS (SELECT DISTINCT market_id FROM candidates WHERE reason IS NULL)
            SELECT market_id, classify(event_slug, question) AS topic
            FROM ids JOIN read_parquet(?) m ON try_cast(m.id AS INTEGER) = ids.market_id
            """, [str(data / "markets.parquet")])
        count, = db.execute("""
            DELETE FROM candidates USING labels WHERE candidates.market_id = labels.market_id
            AND reason IS NULL AND topic = 'esports' AND horizon = '1h'
            """).fetchone()
        print(f"markets\tesports excludes 1h\t1h\t{count}")
        db.execute(f"""
            COPY (SELECT market_id, event_id, topic, horizon, price, outcome, usd_before,
                         age_seconds, sched_ts, fallback, part
                  FROM candidates JOIN labels USING (market_id) WHERE reason IS NULL)
            TO {sql_path(data / SNAPSHOTS)} (FORMAT PARQUET)
            """)
        for label, horizon, part, count in db.execute("""
            SELECT topic, horizon, part, count(*) FROM candidates JOIN labels USING (market_id)
            WHERE reason IS NULL GROUP BY ALL ORDER BY topic, horizon, part
            """).fetchall():
            print(f"rows\t{label}\t{horizon}\t{part}\t{count}")


def topics_sample(data):
    with connect(data) as db:
        db.execute(f"""
            COPY (WITH sample AS (
                      SELECT DISTINCT market_id, topic FROM read_parquet(?)
                      ORDER BY hash(market_id, 1606), market_id LIMIT 200
                  )
                  SELECT topic, event_slug, question FROM sample
                  JOIN read_parquet(?) m ON try_cast(m.id AS INTEGER) = sample.market_id
                  ORDER BY hash(market_id, 1606), market_id)
            TO {sql_path(data / 'topics_sample-v2.csv')} (HEADER)
            """, [str(data / SNAPSHOTS), str(data / "markets.parquet")])


def logit(price, *, clip=False):
    p = np.clip(price, 0.005, 0.995) if clip else price
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def logistic(x, y, w):
    design = np.column_stack((np.ones_like(x), x))
    beta = np.zeros(2)
    for _ in range(50):
        z = design @ beta
        p = sigmoid(z)
        hessian = design.T @ ((w * p * sigmoid(-z))[:, None] * design)
        step = np.linalg.lstsq(hessian, design.T @ (w * (y - p)), rcond=None)[0]
        beta += step / max(1, np.max(np.abs(design @ step)) / 5)
        if np.max(np.abs(step)) < 1e-8:
            break
    return beta.tolist()


def load_part(db, data, part):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE observations AS
        SELECT topic, horizon, price::DOUBLE AS price, outcome,
            dense_rank() OVER (ORDER BY event_id) - 1 AS event
        FROM read_parquet(?) WHERE part = ?
        """, [str(data / SNAPSHOTS), part])
    return db.execute("SELECT DISTINCT topic, horizon FROM observations ORDER BY ALL").fetchall()


def cell(db, label, horizon):
    condition, args = ("horizon = ?", [horizon]) if label is None else ("topic = ? AND horizon = ?", [label, horizon])
    sample = db.execute(f"SELECT price, outcome, event FROM observations WHERE {condition}", args).fetchnumpy()
    events, group, counts = np.unique(sample["event"], return_inverse=True, return_counts=True)
    return sample["price"], sample["outcome"], events, group, counts


def fit_cell(price, y, group, counts):
    return logistic(logit(price, clip=True), y, 1 / counts[group])


def bands(label, horizon, price, y, group):
    indices = np.minimum((price * 10).astype(int), 9)
    for i in range(10):
        mask = indices == i
        rows = int(mask.sum())
        _, inv, counts = np.unique(group[mask], return_inverse=True, return_counts=True)
        weights = 1 / counts[inv]
        yield {"topic": label, "horizon": horizon, "band_low": i / 10, "band_high": (i + 1) / 10,
               "rows": rows, "events": len(counts),
               "mean_price": float(np.average(price[mask], weights=weights)) if rows else None,
               "win_rate": float(np.average(y[mask], weights=weights)) if rows else None}


def write_bands(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, ["topic", "horizon", "band_low", "band_high", "rows", "events", "mean_price", "win_rate"])
        writer.writeheader()
        writer.writerows(rows)


def fit(data, results):
    if (results / "score.json").exists():
        raise FileExistsError("Cannot replace a fit after scoring")
    fits, pooled, rows = {}, {}, []
    with connect(data) as db:
        keys = load_part(db, data, "older")
        for label, horizon in keys:
            if horizon not in pooled:
                p, y, _, group, counts = cell(db, None, horizon)
                pooled[horizon] = dict(zip(("intercept", "slope"), fit_cell(p, y, group, counts))) | {"events": len(counts)}
            p, y, events, group, counts = cell(db, label, horizon)
            use_pool = len(events) < 200
            a, b = ((pooled[horizon][k] for k in ("intercept", "slope")) if use_pool else fit_cell(p, y, group, counts))
            fits.setdefault(label, {})[horizon] = {"intercept": a, "slope": b, "events": len(events), "used_pooled": use_pool}
            rows.extend(bands(label, horizon, p, y, group))
    results.mkdir(parents=True, exist_ok=True)
    (results / "fit.json").write_text(json.dumps(fit_record(data, fits, pooled), indent=2, allow_nan=False) + "\n")
    write_bands(results / "older_bands.csv", rows)


def bootstrap(cells, n_events):
    rng = np.random.default_rng(1606)
    draws = []
    for _ in range(1000):
        multiplicity = np.bincount(rng.integers(n_events, size=n_events), minlength=n_events)
        draws.append(np.mean([np.average(values, weights=multiplicity[events]) for events, values in cells]))
    return np.quantile(draws, [0.025, 0.975]).tolist()


def plot(path, older, newer):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    topics = sorted({row["topic"] for row in older + newer})
    fig, axes = plt.subplots(max(1, (len(topics) + 2) // 3), 3, figsize=(11, max(1, (len(topics) + 2) // 3) * 3.4),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, label in zip(axes.flat, topics):
        ax.set_visible(True)
        ax.set(title=label, xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.plot([0, 1], [0, 1], color="0.75")
        for i, horizon in enumerate(HORIZONS):
            for rows, style in ((older, "--"), (newer, "-")):
                points = [(r["mean_price"], r["win_rate"]) for r in rows
                          if r["topic"] == label and r["horizon"] == horizon and r["rows"]]
                if points:
                    ax.plot(*zip(*points), style, color=f"C{i}", marker=".")
    fig.supxlabel("Mean raw price")
    fig.supylabel("Win rate")
    fig.legend(handles=[Line2D([], [], color=f"C{i}", label=h) for i, h in enumerate(HORIZONS)] +
                       [Line2D([], [], color="0.3", linestyle=s, label=l) for s, l in (("--", "older"), ("-", "newer"))],
               loc="outside upper center", ncol=6)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def loss_gain(p, y, intercept, slope):
    """Compare unmodified market odds to the fitted correction, in nats."""
    if not np.all((0 < p) & (p < 1)):
        raise ValueError("Raw log loss requires finite prices strictly between zero and one")
    x = logit(p)
    # Only the predictor used by the fitted model was trained on clipped odds.
    z = intercept + slope * logit(p, clip=True)
    signed = 1.0 - 2.0 * y
    # For y=1 the loss is softplus(-logit), and for y=0 it is softplus(logit).
    # Keep both terms in log space even for a nearly certain prediction.
    # Positive differences favor the correction.
    delta = np.logaddexp(0, signed * x) - np.logaddexp(0, signed * z)
    return delta, z


def snapshot_digest(data):
    import hashlib
    with (data / SNAPSHOTS).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fit_record(data, cells, pooled):
    return {"method": METHOD, "snapshot_sha256": snapshot_digest(data), "cells": cells, "pooled": pooled}


def score(data, results, topic_matches):
    path = results / "score.json"
    if path.exists():
        raise FileExistsError(f"Refusing to score again: {path} exists")
    if topic_matches is None or not 190 <= topic_matches <= 200:
        raise ValueError("Audit 200 sampled topics by hand, then pass --topic-matches with the correct count (190 to 200)")
    fits = json.loads((results / "fit.json").read_text())
    if fits.get("method") != METHOD:
        raise ValueError("Rebuild snapshots and fit with the current method")
    if fits.get("snapshot_sha256") != snapshot_digest(data):
        raise ValueError("Snapshot changed since fitting")
    older_slopes, older_bands, newer_bands, values, qualified = {}, [], [], {}, []
    with connect(data) as db:
        for label, horizon in load_part(db, data, "older"):
            p, y, _, group, counts = cell(db, label, horizon)
            older_slopes.setdefault(label, {})[horizon] = fit_cell(p, y, group, counts)[1]
            older_bands.extend(bands(label, horizon, p, y, group))
        with path.open("x") as report:
            report.write('{"status": "incomplete"}\n')
            report.flush()
            keys = load_part(db, data, "newer")
            n_events = db.execute("SELECT coalesce(max(event) + 1, 0) FROM observations").fetchone()[0]
            for label, horizon in keys:
                p, y, events, group, counts = cell(db, label, horizon)
                newer_bands.extend(bands(label, horizon, p, y, group))
                f = fits["cells"].get(label, {}).get(horizon) or fits["pooled"].get(horizon)
                result = {"events": len(events), "older_diagnostic_slope": older_slopes.get(label, {}).get(horizon),
                          "applied_slope": f["slope"] if f else None,
                          "used_pooled": f.get("used_pooled", True) if f else None,
                          "newer_diagnostic_slope": fit_cell(p, y, group, counts)[1], "brier_raw": float(np.average((p - y)**2, weights=1 / counts[group])),
                          "brier_corrected": None, "log_loss_gain": None, "included": len(events) >= 100}
                if f is not None:
                    delta, z = loss_gain(p, y, f["intercept"], f["slope"])
                    gains = np.bincount(group, weights=delta) / counts
                    result.update(log_loss_gain=float(gains.mean()),
                                  brier_corrected=float(np.average((sigmoid(z) - y)**2, weights=1 / counts[group])))
                    if result["included"]:
                        qualified.append((events, gains))
                elif result["included"]:
                    raise ValueError(f"No older fit for eligible horizon {horizon}")
                values.setdefault(label, {})[horizon] = result
            for label, slopes in older_slopes.items():
                for horizon, slope in slopes.items():
                    values.setdefault(label, {}).setdefault(horizon, {"events": 0, "older_diagnostic_slope": slope,
                        "applied_slope": None, "used_pooled": None,
                        "newer_diagnostic_slope": None, "brier_raw": None, "brier_corrected": None,
                        "log_loss_gain": None, "included": False})
            interval = bootstrap(qualified, n_events) if qualified else None
            included = [r for horizons in values.values() for r in horizons.values() if r["included"]]
            summary = {key: float(np.mean([r[key] for r in included])) if included else None
                       for key in ("log_loss_gain", "brier_raw", "brier_corrected")}
            summary.update(method=METHOD, snapshot_sha256=fits["snapshot_sha256"], range_95=interval,
                           verdict="bias lasts" if interval and interval[0] > 0 else "bias not established",
                           topic_matches=topic_matches, cells=values)
            write_bands(results / "newer_bands.csv", newer_bands)
            plot(results / "calibration.png", older_bands, newer_bands)
            report.seek(0)
            report.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            report.truncate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("snapshots", "topics-sample", "fit", "score"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results-v2"))
    parser.add_argument("--topic-matches", type=int, help="Correct topics out of 200 checked by hand")
    args = parser.parse_args()
    try:
        if args.command == "snapshots":
            snapshots(args.data_dir)
        elif args.command == "topics-sample":
            topics_sample(args.data_dir)
        elif args.command == "fit":
            fit(args.data_dir, args.results_dir)
        else:
            score(args.data_dir, args.results_dir, args.topic_matches)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
