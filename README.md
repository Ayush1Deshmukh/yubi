# bondengine — High-Precision Bond Pricing Engine

**Yubi Engineering Campus Challenge · Problem 1 – High-Precision Bond Pricing Engine**

A deterministic, high-throughput fixed-income pricing engine. It ingests term sheets and
market quotes, generates convention-exact schedules and cash flows, and solves price ↔ yield
in 34-digit decimal arithmetic. It also produces risk analytics (duration, convexity, DV01,
yield elasticity, key-rate durations), prices **callable bonds to yield-to-worst**, bootstraps zero
curves, computes Z-spreads, and estimates the **price elasticity of demand**, which it uses to price a
new issue at its market-clearing level. A live market-data tape is repriced tick by tick (~390 µs
p50), and a NumPy batch engine reprices whole books under stress scenarios at more than 3M prices/s.

---

## One-command execution

```bash
make run          # docker build + docker run: sample book -> 5k-bond stress book -> benchmarks -> live tape (~35 s)
```

No Docker? Use the same routine against a local virtualenv:

```bash
make local        # creates .venv from pinned requirements.txt, runs the identical demo (~35 s)
make test         # 194 automated tests (unit, edge-case, property-based, fuzz, golden-file), ~15 s
make test-docker  # the same suite inside the container
make lint coverage  # pyflakes + 90% coverage gate (pip install -r requirements-dev.txt first); CI runs both
```

Raw equivalents: `docker build -t yubi-bondengine:1.0.0 . && docker run --rm yubi-bondengine:1.0.0`.

---

## Architectural execution flow

```
 term sheets (JSON) ──► termsheet.Bond (frozen, validated) ──────┐  rejected_termsheets.csv
 holiday calendars ───► holiday_calendar.CalendarRegistry ───────┤
                                                                  ▼
                       schedule.build_schedule  (backward from maturity, EOM, stubs, BDC roll)
                                                                  ▼
                       cashflows.build_cashflows (day-count exact, amortisation; LRU-memoised)
                                                                  ▼
 quotes (CSV) ──► market_data.validate_quotes ──► pricing.position(settle)   accrued, ex-coupon,
   reason-coded rejections ◄──┘   (dedupe, stale,      ▼                   period-times t_k
   rejected_quotes.csv             crossed, bounds)  pricing.solve_yield / analytics   (Decimal-34)
                                                       │    safeguarded Newton, fixed-point money
                                                       ▼
                       workout.yield_to_worst (callables: one truncated bond per call date)
                                                       ▼
                                 curve.bootstrap (per currency, benchmarks) ──► z_spread, key-rate durations
                                                       ▼
 demand obs (CSV) ──► elasticity.fit_demand (log-log OLS, HC1 CI) ──► new-issue clearing price/yield
                                                       ▼
                    analytics.csv/json · cashflows.csv · curves.json · key_rate_durations.csv · elasticity.json
                    report.md · manifest.json (SHA-256 per file = determinism proof)

 stream.LiveBook (per-tick validate -> warm-started solve -> analytics; monotone event time)
 vectorized.BatchBook (float64, flow-count buckets) ── scenario grids / bulk yield solves
 server.py (stdlib ThreadingHTTPServer) ── POST /v1/price, GET /healthz
```

| Module | Responsibility |
|---|---|
| `conventions.py` | Enums, fixed `Decimal` context (prec 34, HALF_EVEN) applied per call (thread-local) |
| `dates.py`, `holiday_calendar.py` | Month arithmetic with EOM rule; data-driven holiday calendars; FOLLOWING / MODIFIED_FOLLOWING / PRECEDING |
| `daycount.py` | ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA (exact rationals; short and long stubs), 30/360-US, 30E/360, 30E/360-ISDA |
| `termsheet.py` | Immutable validated term sheet (zero-coupon, amortising, odd first coupon, ex-coupon, redemption, call schedule); strict parsing |
| `schedule.py`, `cashflows.py` | Coupon grid, stubs, payment-date rolling, coupon/principal flows |
| `pricing.py` | Positioning at settlement, accrued, street-yield pricing, safeguarded Newton, duration/convexity/DV01/elasticity |
| `curve.py` | Sequential bootstrap (log-linear DFs), Z-spread via bracketed Newton, analytic Ho key-rate durations |
| `workout.py` | Callable bonds: yield-to-call per date, yield-to-worst, price from a YTW quote |
| `stream.py` | Live tape replay: incremental repricing, warm-started Newton, latency stats |
| `market_data.py` | Quote validation with explicit reason codes; order-independent de-duplication |
| `elasticity.py` | Constant-elasticity demand fit, HC1 robust CI, clearing-price inversion, yield chain rule |
| `vectorized.py` | Bucketed float64 batch engine: prices, scenario grids, vectorised yield solver |
| `pipeline.py` | Batch orchestration, process-pool fan-out, outputs and manifest |
| `synthetic.py`, `bench.py` | Seeded out-of-sample universe with adversarial quotes; latency/throughput/parity benchmarks |
| `server.py`, `cli.py` | JSON HTTP API; command-line interface |

---

## CLI

```bash
export PYTHONPATH=src   # or: pip install -e .
python -m bondengine run      --data data/sample --out out/sample [--workers 4]
python -m bondengine generate --n 20000 --seed 42 --out out/ood_data      # unseen universe
python -m bondengine run      --data out/ood_data --out out/ood --workers 8 --no-cashflows
python -m bondengine bench    --n 5000 --out out/bench.json
python -m bondengine replay   --data out/ood_data --ticks 50000 --out out/replay.json   # live tape
python -m bondengine serve    --port 8080 --calendars data/sample/calendars.json
python -m bondengine demo     # what `make run` executes
```

Run directory format (`--data`): `config.json` (as-of, trade date, quote max age, optional new issue),
`termsheets.json`, `quotes.csv` (`bond_id,timestamp,bid,ask,quote_type,source`; `quote_type` is
`PRICE` = clean per 100 or `YIELD` = decimal YTM), optional `calendars.json` and `demand.csv`.

### HTTP API

```bash
curl -s localhost:8080/v1/price -d '{
  "termsheet": {"bond_id":"X","issue_date":"2024-01-15","maturity_date":"2034-01-15",
                "coupon_rate":"0.07","frequency":2,"day_count":"30/360-US"},
  "trade_date": "2026-12-03", "clean_price": "101.25"}'
```

Returns YTM, clean, dirty, accrued, Macaulay and modified duration, convexity, DV01, yield elasticity,
the next coupon date and the ex-coupon flag. Errors return HTTP 400 with a typed message.

---

## Outputs (`out/sample/`)

| File | Content |
|---|---|
| `analytics.csv` / `.json` | Per bond: settle, clean, accrued, dirty, YTM, durations, convexity, DV01, yield elasticity, Z-spread, YTW with workout type and date, solver iterations |
| `key_rate_durations.csv` | KRDs at 1/2/3/5/7/10/15/20/30 y per bond, plus their sum (= effective duration) |
| `cashflows.csv` | Every remaining flow with accrual dates, payment date, year fraction, notional and period-time |
| `curves.json` | Bootstrapped zero pillars per currency |
| `elasticity.json` | Demand fit (elasticity, HC1 s.e., 95% CI, R²) and the new issue's clearing price, yield and Z-spread |
| `rejected_quotes.csv`, `rejected_termsheets.csv` | Every rejection with a reason code; nothing is dropped silently |
| `manifest.json`, `report.md` | SHA-256 of each output, a combined fingerprint and a human-readable summary |

## Conventions (summary)

* Street yield: `P = Σ CF_k (1 + y/f)^-t_k`, where `t_1 = f·YF(settle, end_1)` and `t_k = t_{k-1} + f·YF(period_k)`.
  Zero-coupon bonds compound at `yield_frequency` (default annual).
* Accrual dates are unadjusted. Payment dates are rolled. A coupon falling on the settlement date belongs to the seller.
* Ex-coupon: inside the record window the buyer forgoes the coupon and accrued interest is negative.
* Settlement amounts are fixed-point at 1e-24 per unit face, so `clean + accrued == dirty` holds exactly.
  Published outputs keep the identity too: dirty = rounded clean + rounded accrued.
* Callable bonds: call dates must be coupon dates. A `YIELD` quote on a callable is a yield-to-worst.
  Analytics are to maturity, and the `ytw` / `workout_*` columns give the worst case.
* Sample holiday lists in `data/sample/calendars.json` are illustrative. Production should load official calendars.

See [SUBMISSION.md](SUBMISSION.md) for the technical write-up.
