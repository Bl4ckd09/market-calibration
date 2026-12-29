# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["duckdb", "numpy", "matplotlib", "pytz"]
# ///
import contextlib
import csv
from datetime import datetime
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from calibrate import SNAPSHOTS, loss_gain, fit, logistic, score, sigmoid, snapshots, topic, topics_sample


def timestamp(value):
    return int(datetime.fromisoformat(value + "+00:00").timestamp())


def test_snapshots(data):
    (data / "trades").mkdir(parents=True)
    end = "2026-06-01 12:00:00"
    h = timestamp("2026-06-01 11:00:00")
    game = timestamp("2026-05-04 12:00:00")
    july = timestamp("2026-07-01 00:00:00")
    dec = timestamp("2026-12-15 23:59:59")
    after = timestamp("2026-12-16 12:00:00")
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE markets (id VARCHAR, event_id VARCHAR, event_slug VARCHAR, question VARCHAR,
                                  closed BOOLEAN, outcome_prices VARCHAR, end_date TIMESTAMPTZ);
            CREATE TABLE trades (market_id INTEGER, price FLOAT, ts BIGINT, usd FLOAT);
            """)
        db.executemany("INSERT INTO markets VALUES (?,?,?,?,?,?,?::TIMESTAMPTZ)", [
            (i, event, slug, slug, closed, final, date + "+00:00") for i, event, slug, closed, final, date in [
                (1, "a", "test", True, "['0.9995', '0.0005']", end),
                (2, "b", "test", True, "['0.005', '0.995']", end),
                (3, "c", "test", True, "[0.995, 0.005]", end),
                (4, "d", "test", True, "['1', '0']", "2026-12-16 12:00:00"),
                (5, "e", "epl-che-ars-2026-05-04", True, '["1", "0"]', "2026-05-11 18:00:00"),
                (6, "f", "test", True, "['1', '0']", "2026-06-30 20:00:00"),
                (7, "f", "test", False, "['0.5', '0.5']", "2026-07-01 00:00:00"),
                (8, "g", "test", True, "['0', '1']", "2026-12-15 23:59:59"),
                (9, "i", "test", True, "['0.5', '0.5']", end),
                (10, "j", "test", True, "['1', '0']", end),
                (12, "l", "test", True, "[1,0]", "2026-07-01 00:59:59"),
                (13, "m", "test", True, "[1,0]", "2026-07-01 01:00:00"),
                (14, "n", "test", True, "[1,0]", "2026-07-01 01:00:00"),
                (11, "k", "cs2-alpha-beta-2026-06-01", True, "['1', '0']", end),
            ]])
        db.executemany("INSERT INTO trades VALUES (?,?,?,?)", [
            (1, .1, h - 45000, 700), (1, .2, h - 90, 300), (1, .3, h, 10), (1, .25, h, 10),
            (12, .1, july - 2, 1100), (13, .2, july - 1, 1100),
            (14, .3, july - 1, 1100), (14, .7, july, 10),
            (1, .95, h + 1, 5000), (2, .2, h - 3601, 2000),
            (3, .2, h - 1, 600), (3, .3, h, 600), (3, .4, h + 1, 2000),
            (4, .4, after - 3601, 2000), (5, .45, game - 86401, 2000), (5, .5, game - 3601, 10),
            (6, .6, july - 5 * 3600 - 1, 1200), (7, .7, july - 3601, 1200),
            (8, .8, dec - 7200, 1000), (9, .9, h - 5, 2000), (10, .5, h - 3600, 1000),
            (11, .5, h - 23 * 3600 - 1, 1000), (11, .6, h - 1, 10),
        ])
        db.execute("COPY markets TO ? (FORMAT PARQUET)", [str(data / "markets.parquet")])
        for month, following in [("2026-05", "2026-06"), ("2026-06", "2026-07"), ("2026-07", "2026-08"), ("2026-12", "2027-01")]:
            db.execute(f"""
                COPY (SELECT * FROM trades WHERE ts >= {timestamp(month + '-01 00:00:00')}
                    AND ts < {timestamp(following + '-01 00:00:00')}) TO ? (FORMAT PARQUET)
                """, [str(data / "trades" / f"{month}.parquet")])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            snapshots(data)
        rows = db.execute("""
            SELECT market_id, horizon, price, outcome, usd_before, age_seconds, epoch(sched_ts), fallback, part
            FROM read_parquet(?)
            """, [str(data / SNAPSHOTS)]).fetchall()
    cells = {(i, horizon): rest for i, horizon, *rest in rows}
    assert len(cells) == len(rows)
    price, outcome, volume, age, *_ = cells[1, "1h"]
    assert np.isclose(price, .275) and age == 0, "average only the last second"
    assert (12, "1h") not in cells and (13, "1h") not in cells, "pre-split observation"
    assert np.isclose(cells[14, "1h"][0], .7) and cells[14, "1h"][-1] == "newer"
    assert volume == 1000 and outcome == 1
    assert {i for i, _ in cells}.isdisjoint({2, 3, 4, 7, 9})
    assert "stale price\t1h\t1" in output.getvalue()
    assert "under 1000 prior USD\t1h\t1" in output.getvalue()
    assert "after 2026-12-15\t1" in output.getvalue()
    assert cells[5, "1d"][4:] == [game, True, "older"]
    assert (5, "1h") not in cells
    assert cells[6, "1h"][-1] == "dropped"
    assert cells[8, "1h"][1] == 0 and cells[8, "1h"][-1] == "newer"
    assert cells[10, "1h"][3] == 3600
    assert (11, "1d") in cells and (11, "1h") not in cells
    assert output.getvalue().splitlines().count("markets\tesports excludes 1h\t1h\t1") == 1
    assert "rows\tesports\t1h\t" not in output.getvalue()
    topics_sample(data)
    sample = (data / "topics_sample-v2.csv").read_bytes()
    topics_sample(data)
    assert sample == (data / "topics_sample-v2.csv").read_bytes()
    with (data / "topics_sample-v2.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == ["topic", "event_slug", "question"]
        assert len(list(reader)) == len({i for i, _ in cells})


def test_topics():
    examples = {
        "sports": ("epl-ars-ast-2025-01-18", "setkameua-alieksi-ivasivv-2026-07-25",
                   "cbb-aamu-alst-2025-03-01", "wta-abbagna-burel-2026-07-20", "lal-ala-bar-2026-05-13",
                   "col-abe-noa-2025-11-27", "cricipl-che-del-2026-04-11", "atp-1000-montreal-winner-20260729172910266",
                   "champions-league-winner", "nba-2026-27-mvp", "100m-freestyle-w-gold-medal-winner",
                   "f1-drivers-champion", "world-cup-shirt-manufacturer-worn-by-champion-20260623192343445",
                   "dan-hurley-next-lakers-head-coach", "lebron-james-10-point-streak-broken-this-season"),
        "esports": ("cs2-100ra-bcg-2026-12-19", "dota2-1000re-l1ga-2026-01-22", "lol-100-hle1-2025-10-18",
                    "val-100t-blue-2026-02-27", "r6siege-100t-5f-2026-04-01", "dreamleague-season-29-qualify-to-playoffs"),
        "weather": ("highest-temperature-in-chongqing-on-july-12-2026", "highest-24-hour-rainfall-in-bangkok-october-4-10"),
        "crypto up or down": ("hype-up-or-down-april-1-2026-10am-et", "zec-updown-15m-1785879000", "polyv2sol-updown-15m-1794204900"),
        "crypto price levels": ("bitcoin-price-on-september-15-2026", "eth-1750-2023-05-13", "bnb-all-time-high-by-december-31"),
        "stocks and commodities": ("xau-updown-15m-1792699200", "wti-closes-above-on-april-17-2026", "nvda-above-in-april-2026", "fed-interest-rates-july-2023"),
        "politics and world": ("2028-presidential-election-arkansas-winner", "brazil-presidential-election-annulled-by-december-31-20261026114556736",
                               "another-us-joint-chiefs-of-staff-member-out-by-april-30"),
        "posts and culture": ("white-house-of-tweets-april-14-april-21-2026", "avatar-fire-and-ash-second-3-day-weekend-box-office",
                              "1-song-on-spotify-this-week-april-3", "cz-binance-of-tweets-october-13-october-20-2026",
                              "will-lebron-have-a-blue-checkmark-on-421"),
    }
    for expected, slugs in examples.items():
        for slug in slugs:
            assert topic(slug, "") == expected, slug
    assert topic("lebron-james-of-tweets-june-1-june-7", "How many tweets will LeBron James post?") == "posts and culture"
    assert topic("messi-meets-trump", "Will Lionel Messi meet Donald Trump?") == "politics and world"
    assert topic("lakers-nft-price", "Will a Lakers NFT sell?") == "other"
    assert topic("newcastle-election", "Who wins the Newcastle election?") == "politics and world"


def test_score(data, results, biased):
    data.mkdir()
    x = np.linspace(-2.4, 2.4, 9)
    prefix = results.name
    with duckdb.connect() as db:
        db.execute("CREATE TABLE snapshots (event_id VARCHAR, topic VARCHAR, horizon VARCHAR, price DOUBLE, outcome INTEGER, part VARCHAR)")
        rows = []
        for part in ("older", "newer"):
            probs = sigmoid(.2 + 1.5 * x) if part == "older" or biased else sigmoid(x)
            for i, (price, chance) in enumerate(zip(sigmoid(x), probs)):
                for j in range(160):
                    event = f"{part}-{i}-{j}"
                    y = int(j < round(160 * chance))
                    rows.append((event, "sports", "1h", price, y, part))
                    if i == 4 and j < 20:
                        rows.append((event, "esports", "1h", price, y, part))
        rows.append(("rare", "other", "1h", .001, 1, "newer"))
        db.executemany("INSERT INTO snapshots VALUES (?,?,?,?,?,?)", rows)
        db.execute("COPY snapshots TO ? (FORMAT PARQUET)", [str(data / SNAPSHOTS)])
    fit(data, results)
    trained = json.loads((results / "fit.json").read_text())
    sports = trained["cells"]["sports"]["1h"]
    assert abs(sports["intercept"] - .2) < .03 and abs(sports["slope"] - 1.5) < .03
    assert sports["events"] == 1440 and not sports["used_pooled"]
    assert trained["cells"]["esports"]["1h"]["used_pooled"]
    try:
        score(data, results, 189)
    except ValueError as exc:
        assert "190 to 200" in str(exc)
    else:
        assert False, "score accepted a failed topic audit"
    assert not (results / "score.json").exists()
    with TemporaryDirectory() as changed:
        (Path(changed) / SNAPSHOTS).write_bytes(b"different snapshot")
        with np.testing.assert_raises_regex(ValueError, "changed since fitting"):
            score(Path(changed), results, 190)
    score(data, results, 190)
    report = (results / "score.json").read_bytes()
    scored = json.loads(report)
    assert (scored["range_95"][0] > 0) == biased, (prefix, scored["range_95"])
    assert (scored["verdict"] == "bias lasts") == biased
    assert scored["snapshot_sha256"] == trained["snapshot_sha256"]
    rare = scored["cells"]["other"]["1h"]
    correction = trained["pooled"]["1h"]
    z = correction["intercept"] + correction["slope"] * np.log(.005 / .995)
    assert rare["used_pooled"]
    assert np.isclose(rare["log_loss_gain"], -np.log(.001) - np.logaddexp(0., -z))
    pooled = scored["cells"]["esports"]["1h"]
    assert not pooled["included"]
    assert pooled["used_pooled"] and pooled["applied_slope"] == trained["pooled"]["1h"]["slope"]
    assert pooled["older_diagnostic_slope"] != pooled["applied_slope"]
    assert scored["cells"]["sports"]["1h"]["applied_slope"] == sports["slope"]
    assert np.isclose(scored["log_loss_gain"], scored["cells"]["sports"]["1h"]["log_loss_gain"])
    assert (results / "calibration.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with (results / "newer_bands.csv").open(newline="") as file:
        assert sum(int(row["rows"]) for row in csv.DictReader(file)) == 1461
    try:
        score(data / "does-not-exist", results, 190)
    except FileExistsError:
        assert (results / "score.json").read_bytes() == report
    else:
        assert False, "score accepted a second run"


def test_raw_gain():
    p = np.array([.001, .999, .25, .75])
    y = np.array([1, 0, 1, 0])
    gain, z = loss_gain(p, y, 0., 1.)
    assert np.allclose(sigmoid(z), [.005, .995, .25, .75])
    assert np.allclose(gain, [np.log(5), np.log(5), 0, 0])
    for invalid in (0., 1., -1., np.nan, np.inf):
        with np.testing.assert_raises(ValueError):
            loss_gain(np.array([invalid]), np.array([1]), 0., 1.)


if __name__ == "__main__":
    test_raw_gain()
    test_topics()
    x = np.linspace(-3, 3, 30)
    assert np.allclose(logistic(x, sigmoid(.2 + 1.5 * x), np.linspace(1, 2, len(x))), [.2, 1.5])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        test_snapshots(root / "snapshots")
        test_score(root / "biased", root / "biased-results", True)
        test_score(root / "unbiased", root / "unbiased-results", False)
    print("All calibration tests passed")
