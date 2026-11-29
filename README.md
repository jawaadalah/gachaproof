<p align="center">
  <img src="assets/logo.png" alt="gachaproof logo" width="160">
</p>

<h1 align="center">gachaproof</h1>

<p align="center">
  <strong>Publishers disclose the drop rates. gachaproof checks them.</strong><br>
  A chi-square audit of observed pulls against the claimed rates — with per-tier
  residuals, an exact test on the rarest tier, and a planner that tells you
  when a sample is even big enough to judge.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-stdlib%20only-blue" alt="stdlib only">
  <img src="https://img.shields.io/badge/dependencies-0-brightgreen" alt="zero dependencies">
  <img src="https://img.shields.io/badge/LLM-not%20required-brightgreen" alt="no LLM">
  <img src="https://img.shields.io/badge/API%20key-none-brightgreen" alt="no API key">
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0">
  <img src="https://img.shields.io/badge/version-1.0.0-orange" alt="v1.0.0">
  <img src="https://img.shields.io/badge/selftest-28%2F28%20passing-brightgreen" alt="selftest">
</p>

---

## What is gachaproof?

In many jurisdictions, gacha and loot-box publishers must disclose
their drop rates. Disclosure is not verification: the published
number is a claim, and until someone compares it against a large
body of observed pulls, it stays a claim. Community pull logs exist
for most big games — what has been missing is a rigorous,
no-nonsense way to test them.

gachaproof is a single-file, pure-stdlib Python tool that runs that
test:

- **Chi-square goodness-of-fit** of observed vs. expected counts
  across every tier (the survival function is implemented in-file
  via the incomplete gamma function — no SciPy, no dependencies).
- **Per-tier standardized residuals**, so you can see *which* tier
  deviates and in which direction, not just that something is off.
- **An exact two-sided binomial test on the rarest tier** — the
  tier players care about and the easiest one to quietly shave
  (normal approximation, labelled as such, above 20,000 pulls).
- **A sample-size planner**: how many pulls you need before a
  deviation of a given size is detectable at all, so "I did 200
  pulls and got nothing" stops being treated as evidence.

The verdict wording is careful on purpose: statistics can show
that data is *inconsistent with the claimed rates*. It can never
show intent, and gachaproof never claims it does.

## Input formats

**Claimed rates** (`rates.json`) — rates must each be > 0 and sum
to 1.0 within 1e-6, or the tool exits with an error naming the
problem:

```json
{"tiers": [{"name": "5-star", "rate": 0.006},
           {"name": "4-star", "rate": 0.051},
           {"name": "3-star", "rate": 0.943}]}
```

**Observations**, either of:

- `--log pulls.txt` — one dropped tier name per line; blank lines
  and `#` comments are ignored; an unknown tier name is an error
  that names it.
- `--counts counts.json` — a JSON object mapping tier names to
  counts, e.g. `{"5-star": 116, "4-star": 1031, "3-star": 18853}`.
  Tiers missing from the object count as 0; unknown keys are an
  error.

## Verdicts

| Verdict | Meaning | Exit |
|---|---|---|
| `CONSISTENT` | p ≥ 0.05 — data is consistent with the claimed rates | 0 |
| `SUSPICIOUS` | 0.01 ≤ p < 0.05 — deviates more than chance usually explains; get more data | 1 |
| `INCONSISTENT` | p < 0.01 — statistically inconsistent with the claimed rates (inconsistency, never intent) | 1 |
| error | bad rates, unknown tier, unreadable input, zero pulls | 2 |

If any tier's expected count is below 5, the chi-square test is
unreliable, so the audit prints an **INSUFFICIENT DATA** warning
and the verdict is explicitly downgraded to indicative-only.

## Quickstart

No installation, no dependencies — just Python 3.10+:

```bash
git clone https://github.com/jawaadalah/gachaproof
cd gachaproof
python3 gachaproof.py selftest        # 28/28 checks, runs in seconds
```

Or install the `gachaproof` command with pip:

```bash
pip install git+https://github.com/jawaadalah/gachaproof
gachaproof audit --rates rates.json --log pulls.txt
gachaproof audit --rates rates.json --counts counts.json --json
gachaproof plan  --rates rates.json --tier 5-star --detect 25
```

The full selftest suite runs from a repo checkout — after cloning,
run `python3 selftest.py`.

## Demo (real output)

The claimed rates for all three runs below are the `rates.json`
shown above. The pull data is generated from known distributions,
so the right answer is known before the audit runs.

**A fair game** — 20,000 pulls generated at exactly the claimed
rates:

```text
$ python3 gachaproof.py audit --rates rates.json --log pulls-fair.txt
gachaproof 1.0.0 - audit
  rates:      rates.json (3 tiers)
  pulls:      20000
  tier             claimed  observed   expected  residual
  5-star            0.0060       116     120.00     -0.37
  4-star            0.0510      1031    1020.00     +0.34
  3-star            0.9430     18853   18860.00     -0.05
  chi-square: 0.2546 (df = 2), p = 0.8805
  rarest tier: 5-star - observed 116 of 20000 pulls at claimed rate 0.0060, binomial p = 0.7487 (exact)
  most deviating tier: 5-star
  verdict: CONSISTENT - the observed drops are consistent with the claimed rates (p = 0.8805)
```

**A rigged game** — the same 20,000 pulls, but the 5-star's true
rate was secretly halved to 0.003. The audit catches it, and the
residual names the tier:

```text
$ python3 gachaproof.py audit --rates rates.json --counts pulls-rigged.json
gachaproof 1.0.0 - audit
  rates:      rates.json (3 tiers)
  pulls:      20000
  tier             claimed  observed   expected  residual
  5-star            0.0060        71     120.00     -4.47
  4-star            0.0510      1044    1020.00     +0.75
  3-star            0.9430     18885   18860.00     +0.18
  chi-square: 20.6062 (df = 2), p = 3.353e-05
  rarest tier: 5-star - observed 71 of 20000 pulls at claimed rate 0.0060, binomial p = 1.782e-06 (exact)
  most deviating tier: 5-star
  verdict: INCONSISTENT - the observed drops are statistically inconsistent with the claimed rates (p = 3.353e-05); this shows inconsistency, never intent
```

**Planning a community audit** — how many pulls before a 25%
shave on the 5-star rate is even detectable (power 0.8,
alpha 0.05)? Far more than most threads collect:

```text
$ python3 gachaproof.py plan --rates rates.json
gachaproof 1.0.0 - plan
  tier:   5-star (claimed rate 0.0060)
  goal:   detect a 25% relative deviation (true rate 0.0045 or 0.0075)
  power 0.80, alpha 0.05 (two-sided), normal approximation
  pulls needed: 22296
  by deviation size for this tier:
     10% -> 133846 pulls
     25% -> 22296 pulls
     50% -> 5922 pulls
```

(Paths trimmed for display; every number is from the actual runs.)

## Honest limits

- **Inconsistency is not intent.** A failed audit proves the data
  does not fit the claimed rates. It cannot distinguish a rigged
  game from a misrecorded log, a misunderstood banner, or a rate
  that changed mid-collection. gachaproof's wording never crosses
  that line, and neither should yours.
- **Independent pulls are assumed — pity systems break that.**
  Chi-square and binomial tests assume every pull is independent
  with the same rates. Pity/guarantee systems (a guaranteed rare
  drop every N pulls) violate independence by design and inflate
  the rare tier near the guarantee. Exclude guaranteed pulls from
  your log, or interpret results near a pity threshold with care.
- **Small samples cannot convict.** With any tier's expected count
  under 5, chi-square is unreliable; the tool warns and downgrades
  instead of pretending otherwise. The `plan` subcommand exists
  because most "the rates are rigged" samples are orders of
  magnitude too small to show anything.
- **Community logs can be selection-biased.** Players post lucky
  and unlucky streaks more than boring ones, and logs stitched
  across banners or patches mix different rate regimes. The audit
  is exact about the data it is given; it cannot vouch for how the
  data was collected.
- **The rarest-tier test is exact up to 20,000 pulls.** Above
  that it switches to a normal approximation with continuity
  correction, and the output labels it as an approximation.

## License

Apache-2.0. See [LICENSE](LICENSE).
