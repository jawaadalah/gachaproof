#!/usr/bin/env python3
"""gachaproof - statistical fairness auditor for gacha / loot drop rates.

Publishers disclose drop rates because the law makes them. Nobody
checks the rates against reality. gachaproof does: it compares
observed pulls against the claimed rates with a chi-square
goodness-of-fit test, per-tier standardized residuals, and an exact
binomial test on the rarest tier, then says whether the data is
CONSISTENT with the claimed rates, SUSPICIOUS, or statistically
INCONSISTENT with them - and whether the sample is even big enough
to tell. The `plan` subcommand computes how many pulls you need
before a deviation of a given size becomes detectable at all.

Pure standard library (the chi-square survival function is an
incomplete-gamma implementation, Numerical Recipes style). No LLM,
no network, fully deterministic. Statistics can show inconsistency
with claimed rates; it can never prove intent.
"""

import argparse
import json
import math
import os
import statistics
import sys

VERSION = "1.0.0"

EXACT_BINOMIAL_MAX_N = 20000


class UsageError(Exception):
    """Bad input: reported on stderr, exit code 2."""


# ---------------------------------------------------------------------
# Chi-square survival function via the regularized upper incomplete
# gamma function Q(a, x) = Gamma(a, x) / Gamma(a). Series expansion
# for x < a + 1 (computes P, returns 1 - P), Lentz continued fraction
# otherwise (computes Q directly). Numerical Recipes, ch. 6.
# ---------------------------------------------------------------------

def _gamma_p_series(a, x):
    if x == 0.0:
        return 0.0
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(1000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) - math.lgamma(a))


def _gamma_q_fraction(a, x):
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b != 0.0 else 1.0 / tiny
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def gamma_q(a, x):
    """Regularized upper incomplete gamma function Q(a, x)."""
    if a <= 0.0:
        raise ValueError("a must be positive")
    if x < 0.0:
        raise ValueError("x must be non-negative")
    if x == 0.0:
        return 1.0
    if x < a + 1.0:
        return 1.0 - _gamma_p_series(a, x)
    return _gamma_q_fraction(a, x)


def chi2_sf(x, df):
    """Survival function P(X >= x) for a chi-square variable."""
    if df <= 0:
        raise ValueError("df must be positive")
    if x <= 0.0:
        return 1.0
    return gamma_q(df / 2.0, x / 2.0)


# ---------------------------------------------------------------------
# Binomial tests for a single tier.
# ---------------------------------------------------------------------

def binomial_exact_two_sided(k, n, p):
    """Exact two-sided binomial p-value: total probability of every
    outcome at most as probable as the observed k. Computed in log
    space and normalized, so large n cannot over/underflow."""
    if k < 0 or k > n:
        raise ValueError("k out of range")
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_n_fact = math.lgamma(n + 1)
    log_p = math.log(p)
    log_q = math.log1p(-p)
    logpmf = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * log_p + (n - i) * log_q
        for i in range(n + 1)
    ]
    peak = max(logpmf)
    weights = [math.exp(v - peak) for v in logpmf]
    total = sum(weights)
    threshold = logpmf[k] + 1e-7
    included = sum(w for v, w in zip(logpmf, weights) if v <= threshold)
    return min(1.0, included / total)


def _normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def binomial_normal_two_sided(k, n, p):
    """Two-sided binomial p-value by normal approximation with
    continuity correction. Used (and labelled) for large n."""
    mean = n * p
    sd = math.sqrt(n * p * (1.0 - p))
    if sd == 0.0:
        return 1.0 if k == mean else 0.0
    z = (abs(k - mean) - 0.5) / sd
    if z <= 0.0:
        return 1.0
    return min(1.0, 2.0 * (1.0 - _normal_cdf(z)))


def binomial_test(k, n, p):
    """Returns (p_value, method) - exact up to EXACT_BINOMIAL_MAX_N
    pulls, normal approximation above that."""
    if n <= EXACT_BINOMIAL_MAX_N:
        return binomial_exact_two_sided(k, n, p), "exact"
    return binomial_normal_two_sided(k, n, p), "normal approximation"


# ---------------------------------------------------------------------
# Input loading and validation. Every problem is a UsageError (exit 2)
# with a message that names the offending thing.
# ---------------------------------------------------------------------

def load_rates(path):
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        raise UsageError("rates file not found: %s" % path)
    except json.JSONDecodeError as exc:
        raise UsageError("rates file is not valid JSON: %s (%s)"
                         % (path, exc))
    if not isinstance(data, dict) or not isinstance(data.get("tiers"), list):
        raise UsageError('rates file must be a JSON object with a '
                         '"tiers" list: %s' % path)
    tiers = []
    seen = set()
    for entry in data["tiers"]:
        if not isinstance(entry, dict) or "name" not in entry \
                or "rate" not in entry:
            raise UsageError('each tier must be an object with "name" '
                             'and "rate": %r' % (entry,))
        name = entry["name"]
        rate = entry["rate"]
        if not isinstance(name, str) or not name:
            raise UsageError("tier name must be a non-empty string: %r"
                             % (name,))
        if name in seen:
            raise UsageError("duplicate tier name: %s" % name)
        seen.add(name)
        if isinstance(rate, bool) or not isinstance(rate, (int, float)):
            raise UsageError("rate for tier %s must be a number: %r"
                             % (name, rate))
        if not rate > 0.0:
            raise UsageError("rate for tier %s must be > 0 (got %r); "
                             "a tier that cannot drop cannot be audited"
                             % (name, rate))
        tiers.append({"name": name, "rate": float(rate)})
    if len(tiers) < 2:
        raise UsageError("at least 2 tiers are required to audit "
                         "(got %d)" % len(tiers))
    total = sum(t["rate"] for t in tiers)
    if abs(total - 1.0) > 1e-6:
        raise UsageError("tier rates must sum to 1.0 within 1e-6 "
                         "(they sum to %.9f)" % total)
    return tiers


def load_counts_from_log(path, tiers):
    known = {t["name"] for t in tiers}
    counts = {t["name"]: 0 for t in tiers}
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except FileNotFoundError:
        raise UsageError("pulls log not found: %s" % path)
    for lineno, raw in enumerate(lines, 1):
        name = raw.strip()
        if not name or name.startswith("#"):
            continue
        if name not in known:
            raise UsageError("unknown tier %r in pulls log %s (line %d); "
                             "known tiers: %s"
                             % (name, path, lineno,
                                ", ".join(sorted(known))))
        counts[name] += 1
    return counts


def load_counts_from_json(path, tiers):
    known = {t["name"] for t in tiers}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        raise UsageError("counts file not found: %s" % path)
    except json.JSONDecodeError as exc:
        raise UsageError("counts file is not valid JSON: %s (%s)"
                         % (path, exc))
    if not isinstance(data, dict):
        raise UsageError("counts file must be a JSON object mapping "
                         "tier names to counts: %s" % path)
    counts = {t["name"]: 0 for t in tiers}
    for name, value in data.items():
        if name not in known:
            raise UsageError("unknown tier %r in counts file %s; "
                             "known tiers: %s"
                             % (name, path, ", ".join(sorted(known))))
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or int(value) != value or value < 0:
            raise UsageError("count for tier %s must be a non-negative "
                             "integer (got %r)" % (name, value))
        counts[name] = int(value)
    return counts


# ---------------------------------------------------------------------
# Audit.
# ---------------------------------------------------------------------

def run_audit(tiers, counts):
    total = sum(counts.values())
    if total == 0:
        raise UsageError("no pulls observed - nothing to audit")
    rows = []
    chi2 = 0.0
    insufficient = False
    for tier in tiers:
        expected = total * tier["rate"]
        observed = counts[tier["name"]]
        residual = (observed - expected) / math.sqrt(expected)
        chi2 += (observed - expected) ** 2 / expected
        if expected < 5.0:
            insufficient = True
        rows.append({
            "name": tier["name"],
            "rate": tier["rate"],
            "observed": observed,
            "expected": expected,
            "residual": residual,
        })
    df = len(tiers) - 1
    p_value = chi2_sf(chi2, df)
    if p_value >= 0.05:
        verdict, exit_code = "CONSISTENT", 0
    elif p_value >= 0.01:
        verdict, exit_code = "SUSPICIOUS", 1
    else:
        verdict, exit_code = "INCONSISTENT", 1
    most_deviating = max(rows, key=lambda r: abs(r["residual"]))
    rarest = min(tiers, key=lambda t: t["rate"])
    b_p, b_method = binomial_test(counts[rarest["name"]], total,
                                  rarest["rate"])
    return {
        "total_pulls": total,
        "tiers": rows,
        "chi2": chi2,
        "df": df,
        "p_value": p_value,
        "verdict": verdict,
        "exit_code": exit_code,
        "insufficient_data": insufficient,
        "most_deviating_tier": most_deviating["name"],
        "rarest_tier_test": {
            "tier": rarest["name"],
            "observed": counts[rarest["name"]],
            "pulls": total,
            "claimed_rate": rarest["rate"],
            "p_value": b_p,
            "method": b_method,
        },
    }


def verdict_sentence(result):
    v = result["verdict"]
    if v == "CONSISTENT":
        text = ("CONSISTENT - the observed drops are consistent with "
                "the claimed rates (p = %.4f)" % result["p_value"])
    elif v == "SUSPICIOUS":
        text = ("SUSPICIOUS - the observed drops deviate from the "
                "claimed rates more than chance usually explains "
                "(p = %.4f); collect more pulls before concluding "
                "anything" % result["p_value"])
    else:
        text = ("INCONSISTENT - the observed drops are statistically "
                "inconsistent with the claimed rates (p = %.4g); this "
                "shows inconsistency, never intent"
                % result["p_value"])
    if result["insufficient_data"]:
        text += (" [INSUFFICIENT DATA: at least one tier expects "
                 "fewer than 5 drops, so the chi-square test is "
                 "unreliable - treat this verdict as indicative only]")
    return text


def print_audit(result, rates_path):
    print("gachaproof %s - audit" % VERSION)
    print("  rates:      %s (%d tiers)" % (rates_path, len(result["tiers"])))
    print("  pulls:      %d" % result["total_pulls"])
    print("  %-14s %9s %9s %10s %9s" % ("tier", "claimed", "observed",
                                        "expected", "residual"))
    for row in result["tiers"]:
        print("  %-14s %9.4f %9d %10.2f %+9.2f"
              % (row["name"], row["rate"], row["observed"],
                 row["expected"], row["residual"]))
    print("  chi-square: %.4f (df = %d), p = %.4g"
          % (result["chi2"], result["df"], result["p_value"]))
    bt = result["rarest_tier_test"]
    print("  rarest tier: %s - observed %d of %d pulls at claimed "
          "rate %.4f, binomial p = %.4g (%s)"
          % (bt["tier"], bt["observed"], bt["pulls"],
             bt["claimed_rate"], bt["p_value"], bt["method"]))
    print("  most deviating tier: %s" % result["most_deviating_tier"])
    if result["insufficient_data"]:
        print("  WARNING: INSUFFICIENT DATA - at least one tier "
              "expects fewer than 5 drops; chi-square is unreliable "
              "at this sample size")
    print("  verdict: %s" % verdict_sentence(result))


def cmd_audit(args):
    tiers = load_rates(args.rates)
    if args.log:
        counts = load_counts_from_log(args.log, tiers)
    else:
        counts = load_counts_from_json(args.counts, tiers)
    result = run_audit(tiers, counts)
    if args.json:
        out = {k: v for k, v in result.items() if k != "exit_code"}
        out["verdict_text"] = verdict_sentence(result)
        print(json.dumps(out, indent=2, sort_keys=True))
    else:
        print_audit(result, args.rates)
    return result["exit_code"]


# ---------------------------------------------------------------------
# Plan: how many pulls before a deviation is even detectable?
# Normal-approximation sample size for a one-proportion test,
# two-sided. The deviation may be up or down; the direction needing
# more pulls wins, so the plan holds either way.
# ---------------------------------------------------------------------

def required_pulls(rate, detect_pct, power=0.8, alpha=0.05):
    if rate <= 0.0 or rate >= 1.0:
        raise UsageError("tier rate must be between 0 and 1 (got %r)"
                         % rate)
    if detect_pct <= 0.0:
        raise UsageError("--detect must be a positive percentage "
                         "(got %r)" % detect_pct)
    if not 0.0 < power < 1.0:
        raise UsageError("--power must be between 0 and 1 (got %r)"
                         % power)
    if not 0.0 < alpha < 1.0:
        raise UsageError("--alpha must be between 0 and 1 (got %r)"
                         % alpha)
    dist = statistics.NormalDist()
    z_alpha = dist.inv_cdf(1.0 - alpha / 2.0)
    z_power = dist.inv_cdf(power)
    d = detect_pct / 100.0
    best = None
    for p1 in (rate * (1.0 + d), rate * (1.0 - d)):
        if p1 <= 0.0 or p1 >= 1.0:
            continue
        num = (z_alpha * math.sqrt(rate * (1.0 - rate))
               + z_power * math.sqrt(p1 * (1.0 - p1))) ** 2
        n = num / (p1 - rate) ** 2
        best = n if best is None else max(best, n)
    if best is None:
        raise UsageError("no valid alternative rate for a %g%% "
                         "deviation from %.4f" % (detect_pct, rate))
    return math.ceil(best)


def cmd_plan(args):
    tiers = load_rates(args.rates)
    if args.tier is not None:
        match = [t for t in tiers if t["name"] == args.tier]
        if not match:
            raise UsageError("unknown tier %r in rates file; known "
                             "tiers: %s"
                             % (args.tier,
                                ", ".join(t["name"] for t in tiers)))
        tier = match[0]
    else:
        tier = min(tiers, key=lambda t: t["rate"])
    n = required_pulls(tier["rate"], args.detect, args.power, args.alpha)
    print("gachaproof %s - plan" % VERSION)
    print("  tier:   %s (claimed rate %.4f)" % (tier["name"], tier["rate"]))
    print("  goal:   detect a %g%% relative deviation (true rate "
          "%.4f or %.4f)"
          % (args.detect, tier["rate"] * (1.0 - args.detect / 100.0),
             tier["rate"] * (1.0 + args.detect / 100.0)))
    print("  power %.2f, alpha %.2f (two-sided), normal approximation"
          % (args.power, args.alpha))
    print("  pulls needed: %d" % n)
    print("  by deviation size for this tier:")
    for pct in (10, 25, 50):
        print("    %3d%% -> %d pulls"
              % (pct, required_pulls(tier["rate"], pct,
                                     args.power, args.alpha)))
    return 0


# ---------------------------------------------------------------------
# Entry point.
# ---------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="gachaproof",
        description="Audit gacha and loot drop rates against the "
                    "publisher's claimed rates - chi-square proof, "
                    "per-tier residuals and minimum-sample planning.")
    sub = parser.add_subparsers(dest="command")

    au = sub.add_parser("audit", help="compare observed pulls against "
                                      "the claimed rates")
    au.add_argument("--rates", required=True,
                    help="JSON file with the claimed tier rates")
    src = au.add_mutually_exclusive_group(required=True)
    src.add_argument("--log", help="text file, one dropped tier name "
                                   "per line")
    src.add_argument("--counts", help="JSON file mapping tier names "
                                      "to observed counts")
    au.add_argument("--json", action="store_true",
                    help="machine-readable output")

    pl = sub.add_parser("plan", help="minimum pulls needed to detect "
                                     "a rate deviation")
    pl.add_argument("--rates", required=True,
                    help="JSON file with the claimed tier rates")
    pl.add_argument("--tier", default=None,
                    help="tier to plan for (default: the rarest)")
    pl.add_argument("--detect", type=float, default=25.0,
                    help="relative deviation to detect, in percent "
                         "(default: 25)")
    pl.add_argument("--power", type=float, default=0.8,
                    help="statistical power (default: 0.8)")
    pl.add_argument("--alpha", type=float, default=0.05,
                    help="significance level, two-sided (default: 0.05)")

    sub.add_parser("selftest", help="run the built-in test suite")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    if args.command == "selftest":
        here = os.path.dirname(os.path.abspath(__file__))
        target = os.path.join(here, "selftest.py")
        if not os.path.exists(target):
            print("error: selftest.py not found beside gachaproof.py",
                  file=sys.stderr)
            return 2
        import subprocess
        return subprocess.run([sys.executable, target]).returncode
    try:
        if args.command == "audit":
            return cmd_audit(args)
        if args.command == "plan":
            return cmd_plan(args)
    except UsageError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
