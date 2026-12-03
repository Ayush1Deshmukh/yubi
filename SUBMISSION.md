**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Ayush Deshmukh
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE11255
**GitHub Repository Link:** https://github.com/Ayush1Deshmukh/yubi
**Target Commit Hash:** e5d6d14a590458582973be6942155e07be771d42

## 1. Problem Definition
Turn term sheets and noisy market data into reproducible, settlement-grade prices and risk across conventions (day counts, calendars, stubs, ex-coupon, amortisation, calls), fast enough for book-wide stress runs and live ticks, and linked to investor demand.

## 2. Solution Approach with Use Case
1. A desk drops term sheets, quotes and calendars into a folder; invalid records get reason codes.
2. Each bond is positioned at T+n. The engine solves price ↔ yield and returns accrued, durations, convexity, DV01 and yield elasticity. Callable bonds also get yield-to-worst and the workout date.
3. Per-currency zero curves are bootstrapped from benchmark bonds, giving Z-spreads and key-rate durations.
4. Demand data yields the price elasticity of demand and a new issue's clearing price and yield.
5. A live tape is repriced tick by tick, and a vectorised engine runs scenario grids.

**Trade-off:** 34-digit Decimal is the truth; a float64 batch engine shares its cash flows and is parity-tested.

## 3. User Interface
CLI (`run/replay/bench/serve/demo`), JSON HTTP API, Markdown report, CSV/JSON outputs.

## 4. System Architecture & Technical Approach
- **Pricing:** `P(y)=Σ CF_k(1+y/f)^{-t_k}`, `t_k=t_{k-1}+f·YF(period_k)`. ICMA fractions accumulate as exact rationals, which handles stubs.
- **Solver:** P is strictly decreasing and convex in y, so safeguarded Newton converges unconditionally. The iterates prove feasibility lazily, saving two pricing passes per solve.
- **Discount factors:** `DF_k=DF_{k−1}·exp(−Δt_k ln b)`, with `exp` memoised per distinct period length.
- **Yield-to-worst:** each call becomes a truncated bond (its flows asserted to be a prefix of the original's); YTW is the minimum over workouts.
- **Key-rate durations:** Ho tent shifts at 9 tenors, computed analytically in one numpy pass.
- **Batch engine:** bonds are bucketed by flow count (padding 13.9× → 1.28×, 7.7× faster).
- **Elasticity:** `ln Q=a+ε ln P`, OLS with HC1 confidence intervals; `ε_y=ε·(−D_mod·y)`.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed** by 194 tests (95% line coverage, CI-gated), including Hypothesis property suites:
- `clean+accrued==dirty` exactly, internally (1e-24 fixed point) and in published outputs.
- Yield round-trips to <1e-18; price is strictly monotone and convex.
- YTW ≤ YTM, and YTW↔price are exact inverses.
- KRDs sum to effective duration and match bump-and-reprice (<1e-6).
- Σ principal equals face; benchmarks reprice to Z-spread <1e-9.
- Outputs are bitwise identical across runs, worker counts and row order (SHA-256 manifest plus a golden file).
- Warm-started ticks match cold solves; out-of-order ticks never roll state back.
- Fuzzed parsers, validator and API raise only typed errors.

**Edge cases:** ISDA examples, EOM drift, Feb-29, final-period ex-coupon, negative yields, 50-year monthly bonds, off-grid calls, adversarial quotes, concurrent API bursts.

## 6. Empirical Benchmarks
**Environment:** Apple M1, one core, CPython 3.13.2, NumPy 2.1.3; seeded 5,000-bond universe, every convention, ≤347 flows per bond.

| Metric | Result |
|---|---|
| Decimal yield solve p50/p95/p99 | 362/890/1,505 µs |
| Live tick→analytics p50/p99 | 387/1,730 µs (2,272 ticks/s/core) |
| Warm vs cold start | 3.73 vs 4.80 Newton iterations; p50 387 vs 474 µs |
| Vectorised pricing / 101-scenario grid | 3.2M / 3.5M prices/s |
| Vectorised yield solve | 315k/s, 8 iterations |
| Float↔Decimal parity | 6.3e-12 price, 1.8e-12 yield |
| 4,613-bond stress book (4 workers) | 3.8 s |
| Full demo, local / Docker | 35 s / 34.6 s (limit 180 s) |
| Elasticity CI coverage (300 seeds) | 92–98% |

## 7. Trade-Off Analysis & Scalability Limits
- **Decimal vs float:** Decimal is ~130× slower but exact: trades and ticks use it; books and scenarios use float64.
- **Deterministic YTW** is the quoting convention; option-adjusted spread would need a stochastic rate model.
- **At 10× scale:**
  1. Schedule build (~0.5 ms/bond). Remedy: persisted columnar cash flows per `(bond, settle)`.
  2. GIL-bound Decimal ticks. Remedy: shard the tape by bond across processes, then a Rust (`rust_decimal`/PyO3) kernel.
  3. Grid memory. Remedy: stream buckets in float32.

## 8. AI Assistance Audit Log
**Tools:** An agentic LLM coding assistant (CLI). All output was reviewed and test-verified.

1. **Vectorised Newton returned wrong roots.** At convergence `nxt==x==lo` tripped the bracket guard, bisecting the answer away while the residual check marked it done. The parity invariant exposed yield errors of 4.9. Fix: freeze converged `x` before the bracket update.
2. **Curve pillar on maturity.** A Sunday maturity paid Monday, so its last flow fell into the next segment (−0.15 bp repricing error). Fix: pillar on the adjusted payment date.
3. **Rounding broke the published identity.** Independently rounded columns showed `clean+accrued≠dirty` by 1e-8. Fix: dirty = rounded clean + rounded accrued, as markets settle.
