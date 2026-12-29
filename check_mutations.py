"""Check that calibration regressions fail at the intended assertions in scratch copies."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
CASES = [
    ("raw baseline", "x = logit(p)", "x = logit(p, clip=True)", "assert np.allclose(gain,"),
    ("timestamp tie", "sum(price::DOUBLE) FILTER (WHERE ts = latest),",
     "max(price::DOUBLE) FILTER (WHERE ts = latest) * count(price) FILTER (WHERE ts = latest),",
     "average only the last second"),
    ("observation boundary", "least(cutoff, last_trade.ts)", "cutoff", "pre-split observation"),
    ("reported slope", 'f["slope"] if f else None', 'older_slopes.get(label, {}).get(horizon)',
     'assert pooled["used_pooled"] and pooled["applied_slope"]'),
]


def check(name, before, after, marker):
    source = (ROOT / "calibrate.py").read_text()
    if source.count(before) != 1:
        raise RuntimeError(f"Update mutation for {name}")
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "calibrate.py").write_text(source.replace(before, after))
        shutil.copyfile(ROOT / "test_calibrate.py", Path(tmp) / "test_calibrate.py")
        run = subprocess.run([sys.executable, "-B", "test_calibrate.py"], cwd=tmp,
                             capture_output=True, text=True, timeout=120)
        if run.returncode != 1 or "AssertionError" not in run.stderr or marker not in run.stderr:
            raise RuntimeError(f"{name} survived or failed unexpectedly: {run.stderr}")
        print(f"Caught {name}")


if __name__ == "__main__":
    for case in CASES:
        check(*case)
