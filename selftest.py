#!/usr/bin/env python3
"""selftest - built-in test suite for gachaproof.

Generates pulls with fixed seeds from known distributions (fair and
deliberately rigged), runs gachaproof.py against them as a
subprocess, and checks verdicts, exit codes, error paths, the
chi-square survival function against published values, the exact
binomial test against hand-computable cases, and the sample-size
planner's monotonicity. Pure standard library, fully deterministic.
Exits non-zero on any failure.
"""

import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "gachaproof.py")
sys.path.insert(0, HERE)
import gachaproof  # noqa: E402

RESULTS = []

RATES = {"tiers": [{"name": "5-star", "rate": 0.006},
                   {"name": "4-star", "rate": 0.051},
                   {"name": "3-star", "rate": 0.943}]}
FAIR_PROBS = [0.006, 0.051, 0.943]
# 5-star halved; the freed probability mass redistributed in proportion.
_rig = [0.003, 0.051 * 0.997 / 0.994, 0.943 * 0.997 / 0.994]
_s = sum(_rig)
RIGGED_PROBS = [p / _s for p in _rig]
NAMES = ["5-star", "4-star", "3-star"]
FAIR_SEED = 2     # verified: audit p ~ 0.88, CONSISTENT
RIGGED_SEED = 1   # verified: audit p ~ 3e-05, INCONSISTENT, dev = 5-star
N_BIG = 20000     # plan math: >5922 pulls detect a halved 0.006 rate


def check(name, condition, extra=""):
    RESULTS.append((name, bool(condition)))
    print("%s %s %s" % ("ok  " if condition else "FAIL", name, extra))


def run(*argv):
    return subprocess.run([sys.executable, TOOL, *argv],
                          capture_output=True, text=True)


def run_json(*argv):
    proc = run(*argv, "--json")
    try:
        return proc.returncode, json.loads(proc.stdout)
    except ValueError:
        return proc.returncode, None


def gen_counts(seed, probs, n):
    rng = random.Random(seed)
    counts = {name: 0 for name in NAMES}
    for _ in range(n):
        x = rng.random()
        acc = 0.0
        for name, p in zip(NAMES, probs):
            acc += p
            if x < acc:
                counts[name] += 1
                break
    return counts


def counts_to_log_lines(seed, probs, n):
    rng = random.Random(seed)
    lines = []
    for _ in range(n):
        x = rng.random()
        acc = 0.0
        for name, p in zip(NAMES, probs):
            acc += p
            if x < acc:
                lines.append(name)
                break
    return lines


def write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main():
    tmp = tempfile.mkdtemp(prefix="gachaproof-test-")
    rates_path = os.path.join(tmp, "rates.json")
    write(rates_path, json.dumps(RATES))

    # --- chi-square survival function against published values ---
    check("chi2 sf(3.841, df=1) ~= 0.05",
          abs(gachaproof.chi2_sf(3.841, 1) - 0.05) < 1e-3,
          "got %.6f" % gachaproof.chi2_sf(3.841, 1))
    check("chi2 sf(5.991, df=2) ~= 0.05",
          abs(gachaproof.chi2_sf(5.991, 2) - 0.05) < 1e-3,
          "got %.6f" % gachaproof.chi2_sf(5.991, 2))
    check("chi2 sf(0, df) == 1.0",
          all(gachaproof.chi2_sf(0, df) == 1.0 for df in (1, 2, 5, 10)))
    check("chi2 sf(10.828, df=1) ~= 0.001",
          abs(gachaproof.chi2_sf(10.828, 1) - 0.001) < 1e-3,
          "got %.6f" % gachaproof.chi2_sf(10.828, 1))

    # --- exact binomial against hand-computable cases ---
    check("binomial mode outcome gives p == 1.0",
          gachaproof.binomial_exact_two_sided(50, 100, 0.5) == 1.0)
    check("binomial extreme outcome gives p ~ 1.6e-30",
          abs(gachaproof.binomial_exact_two_sided(100, 100, 0.5)
              - 1.5777218104420236e-30) < 1e-32)

    # --- fair data audits CONSISTENT, exit 0 ---
    fair_counts = gen_counts(FAIR_SEED, FAIR_PROBS, N_BIG)
    fair_counts_path = os.path.join(tmp, "fair-counts.json")
    write(fair_counts_path, json.dumps(fair_counts))
    rc, out = run_json("audit", "--rates", rates_path,
                       "--counts", fair_counts_path)
    check("fair data -> exit 0", rc == 0, "rc=%d" % rc)
    check("fair data -> verdict CONSISTENT",
          out is not None and out["verdict"] == "CONSISTENT",
          "p=%s" % (out and out["p_value"]))
    check("fair data -> no insufficient-data flag",
          out is not None and out["insufficient_data"] is False)
    check("fair data -> rarest-tier test is exact at n=20000",
          out is not None
          and out["rarest_tier_test"]["method"] == "exact")

    # --- --log path agrees with --counts path on the same pulls ---
    log_path = os.path.join(tmp, "fair-log.txt")
    write(log_path, "# community pull log\n\n" + "\n".join(
        counts_to_log_lines(FAIR_SEED, FAIR_PROBS, N_BIG)) + "\n")
    rc_log, out_log = run_json("audit", "--rates", rates_path,
                               "--log", log_path)
    check("--log verdict equals --counts verdict",
          rc_log == rc and out_log is not None and out is not None
          and out_log["verdict"] == out["verdict"]
          and abs(out_log["p_value"] - out["p_value"]) < 1e-12)

    # --- rigged data (rarest rate halved) audits INCONSISTENT ---
    rigged_counts = gen_counts(RIGGED_SEED, RIGGED_PROBS, N_BIG)
    rigged_path = os.path.join(tmp, "rigged-counts.json")
    write(rigged_path, json.dumps(rigged_counts))
    rc, out = run_json("audit", "--rates", rates_path,
                       "--counts", rigged_path)
    check("rigged data -> exit 1", rc == 1, "rc=%d" % rc)
    check("rigged data -> verdict INCONSISTENT",
          out is not None and out["verdict"] == "INCONSISTENT",
          "p=%s" % (out and out["p_value"]))
    check("rigged data -> most deviating tier is the rigged one",
          out is not None and out["most_deviating_tier"] == "5-star")
    proc = run("audit", "--rates", rates_path, "--counts", rigged_path)
    check("verdict wording never claims intent or fraud",
          "fraud" not in proc.stdout.lower()
          and "statistically inconsistent" in proc.stdout)

    # --- tiny sample -> INSUFFICIENT DATA warning ---
    tiny_path = os.path.join(tmp, "tiny-counts.json")
    write(tiny_path, json.dumps(gen_counts(7, FAIR_PROBS, 30)))
    proc = run("audit", "--rates", rates_path, "--counts", tiny_path)
    check("tiny sample -> INSUFFICIENT DATA warning printed",
          "INSUFFICIENT DATA" in proc.stdout)
    rc, out = run_json("audit", "--rates", rates_path,
                       "--counts", tiny_path)
    check("tiny sample -> insufficient_data flag set in JSON",
          out is not None and out["insufficient_data"] is True)

    # --- counts with a missing tier count as zero, still audits ---
    partial_path = os.path.join(tmp, "partial-counts.json")
    write(partial_path, json.dumps({"3-star": 100}))
    proc = run("audit", "--rates", rates_path, "--counts", partial_path)
    check("missing tiers count as 0 (total pulls = 100)",
          "pulls:      100" in proc.stdout and proc.returncode in (0, 1))

    # --- plan: monotonic in detect size; rarest tier is hungriest ---
    n10 = gachaproof.required_pulls(0.006, 10)
    n25 = gachaproof.required_pulls(0.006, 25)
    n50 = gachaproof.required_pulls(0.006, 50)
    check("plan: bigger deviation needs fewer pulls",
          n10 > n25 > n50, "10%%=%d 25%%=%d 50%%=%d" % (n10, n25, n50))
    n_common = gachaproof.required_pulls(0.943, 25)
    check("plan: rarest tier needs more pulls than a common tier",
          n25 > n_common, "rare=%d common=%d" % (n25, n_common))
    proc = run("plan", "--rates", rates_path, "--tier", "5-star",
               "--detect", "50")
    check("plan CLI runs and names the tier",
          proc.returncode == 0 and "5-star" in proc.stdout
          and "pulls needed:" in proc.stdout)
    proc = run("plan", "--rates", rates_path, "--tier", "nope")
    check("plan with unknown tier -> exit 2", proc.returncode == 2)

    # --- error paths: all exit 2 with a naming message ---
    bad_rates = os.path.join(tmp, "bad-rates.json")
    write(bad_rates, json.dumps({"tiers": [
        {"name": "a", "rate": 0.45}, {"name": "b", "rate": 0.45}]}))
    proc = run("audit", "--rates", bad_rates, "--counts", fair_counts_path)
    check("rates summing to 0.9 -> exit 2",
          proc.returncode == 2 and "sum to 1.0" in proc.stderr)

    zero_rates = os.path.join(tmp, "zero-rates.json")
    write(zero_rates, json.dumps({"tiers": [
        {"name": "a", "rate": 0.0}, {"name": "b", "rate": 1.0}]}))
    proc = run("audit", "--rates", zero_rates, "--counts", fair_counts_path)
    check("a zero rate -> exit 2", proc.returncode == 2)

    bad_log = os.path.join(tmp, "bad-log.txt")
    write(bad_log, "3-star\n6-star\n")
    proc = run("audit", "--rates", rates_path, "--log", bad_log)
    check("unknown tier in log -> exit 2 naming it",
          proc.returncode == 2 and "6-star" in proc.stderr)

    bad_counts = os.path.join(tmp, "bad-counts.json")
    write(bad_counts, json.dumps({"5-star": 3, "6-star": 1}))
    proc = run("audit", "--rates", rates_path, "--counts", bad_counts)
    check("unknown key in counts -> exit 2 naming it",
          proc.returncode == 2 and "6-star" in proc.stderr)

    proc = run("audit", "--rates", os.path.join(tmp, "missing.json"),
               "--counts", fair_counts_path)
    check("missing rates file -> exit 2", proc.returncode == 2)

    empty_path = os.path.join(tmp, "empty-counts.json")
    write(empty_path, json.dumps({}))
    proc = run("audit", "--rates", rates_path, "--counts", empty_path)
    check("zero pulls -> exit 2", proc.returncode == 2)

    passed = sum(1 for _, ok in RESULTS if ok)
    print("selftest: %d/%d passed" % (passed, len(RESULTS)))
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
