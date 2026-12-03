"""Command-line entry point: ``python -m bondengine <command>``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

from . import __version__


def _cmd_run(a) -> int:
    from .pipeline import run

    t0 = time.perf_counter()
    res = run(Path(a.data), Path(a.out), workers=a.workers, emit_cashflows=not a.no_cashflows)
    dt = time.perf_counter() - t0
    print(f"[run] {a.data}: priced {len(res.analytics)} bonds, "
          f"{len(res.quote_rejections)} quote rejections, "
          f"{len(res.termsheet_rejections)} term-sheet rejections, curves={list(res.curves)} "
          f"in {dt:.2f}s")
    print(f"[run] outputs -> {a.out}  fingerprint={res.manifest['combined_sha256'][:16]}")
    return 0


def _cmd_generate(a) -> int:
    from .synthetic import generate

    stats = generate(Path(a.out), a.n, a.seed, date.fromisoformat(a.trade_date), a.adversarial_rate)
    print(f"[generate] {stats} -> {a.out}")
    return 0


def _cmd_bench(a) -> int:
    from .bench import main

    res = main(Path(a.out), a.n, a.seed)
    print(json.dumps(res, indent=1))
    return 0


def _cmd_replay(a) -> int:
    from .stream import run_replay

    print(json.dumps(run_replay(Path(a.data), a.ticks, a.seed, Path(a.out)), indent=1))
    return 0


def _cmd_price(a) -> int:
    from .holiday_calendar import CalendarRegistry
    from .server import price_request

    payload = json.loads(Path(a.request).read_text()) if a.request != "-" else json.load(sys.stdin)
    cals = CalendarRegistry.from_file(Path(a.calendars)) if a.calendars else CalendarRegistry()
    print(json.dumps(price_request(payload, cals), indent=1))
    return 0


def _cmd_serve(a) -> int:
    from .holiday_calendar import CalendarRegistry
    from .server import serve

    cals = CalendarRegistry.from_file(Path(a.calendars)) if a.calendars else CalendarRegistry()
    srv = serve(a.host, a.port, cals)
    print(f"[serve] listening on http://{a.host}:{srv.server_address[1]}  (POST /v1/price, GET /healthz)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def _cmd_demo(a) -> int:
    """The one-command end-to-end routine used by `make run` / `docker run`."""
    from .bench import main as bench_main
    from .pipeline import run
    from .stream import run_replay
    from .synthetic import generate

    out = Path(a.out)
    t0 = time.perf_counter()
    print(f"== bondengine {__version__}: end-to-end demo ==")

    r1 = run(Path(a.data), out / "sample")
    print(f"[1/5] sample book: priced {len(r1.analytics)} bonds, rejected {len(r1.quote_rejections)} quotes, "
          f"curves={list(r1.curves)}")
    print((out / "sample" / "report.md").read_text())

    stress_dir = out / "stress_data"
    stats = generate(stress_dir, a.stress_n, a.seed, date.fromisoformat("2026-12-03"))
    print(f"[2/5] generated out-of-sample universe: {stats}")

    t = time.perf_counter()
    r2 = run(stress_dir, out / "stress", workers=a.workers, emit_cashflows=False)
    print(f"[3/5] stress book: priced {len(r2.analytics)} bonds, rejected {len(r2.quote_rejections)} quotes "
          f"in {time.perf_counter() - t:.2f}s (workers={a.workers})")

    b = bench_main(out / "bench.json", a.bench_n, a.seed)
    v, d, p = b["vectorized"], b["decimal_yield_solve_us"], b["parity"]
    print(f"[4/5] bench n={b['params']['n_bonds']}: decimal yield-solve p50={d['p50']}us p99={d['p99']}us; "
          f"vectorised {v['prices_per_s']:.0f} prices/s, {v['scenario_prices_per_s']:.0f} scenario-prices/s, "
          f"solve speedup x{v['speedup_vs_decimal_solve']}; parity price={p['max_abs_price_diff_per_100']:.2e} "
          f"yield={p['max_abs_yield_diff']:.2e}")
    rp = run_replay(stress_dir, a.ticks, a.seed, out / "replay.json")
    w, c = rp["warm_start"], rp["cold_start"]
    print(f"[5/5] live tape {a.ticks} ticks: tick->analytics p50={w['tick_to_analytics_us']['p50']}us "
          f"p99={w['tick_to_analytics_us']['p99']}us, {w['ticks_per_s_single_core']} ticks/s/core, "
          f"Newton iters warm {w['mean_newton_iterations']} vs cold {c['mean_newton_iterations']}, "
          f"rejected {w['rejected']}")
    print(f"== done in {time.perf_counter() - t0:.1f}s; outputs in {out} ==")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondengine", description="Deterministic high-precision bond pricing engine")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="price a book: <data>/{config.json,termsheets.json,quotes.csv,...}")
    r.add_argument("--data", default="data/sample")
    r.add_argument("--out", default="out/sample")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--no-cashflows", action="store_true")
    r.set_defaults(fn=_cmd_run)

    g = sub.add_parser("generate", help="generate a seeded synthetic universe (stress / out-of-sample)")
    g.add_argument("--out", default="out/stress_data")
    g.add_argument("--n", type=int, default=5000)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--trade-date", default="2026-12-03")
    g.add_argument("--adversarial-rate", type=float, default=0.05)
    g.set_defaults(fn=_cmd_generate)

    b = sub.add_parser("bench", help="latency / throughput / parity benchmarks")
    b.add_argument("--out", default="out/bench.json")
    b.add_argument("--n", type=int, default=5000)
    b.add_argument("--seed", type=int, default=7)
    b.set_defaults(fn=_cmd_bench)

    rp = sub.add_parser("replay", help="replay a synthetic market-data tape, repricing tick by tick")
    rp.add_argument("--data", default="out/stress_data")
    rp.add_argument("--ticks", type=int, default=20000)
    rp.add_argument("--seed", type=int, default=7)
    rp.add_argument("--out", default="out/replay.json")
    rp.set_defaults(fn=_cmd_replay)

    pr = sub.add_parser("price", help="price one bond from a JSON request file ('-' for stdin)")
    pr.add_argument("request")
    pr.add_argument("--calendars", default="")
    pr.set_defaults(fn=_cmd_price)

    s = sub.add_parser("serve", help="JSON pricing API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--calendars", default="")
    s.set_defaults(fn=_cmd_serve)

    d = sub.add_parser("demo", help="end-to-end: sample book + stress book + benchmarks")
    d.add_argument("--data", default="data/sample")
    d.add_argument("--out", default="out")
    d.add_argument("--stress-n", type=int, default=5000)
    d.add_argument("--bench-n", type=int, default=5000)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--ticks", type=int, default=20000)
    d.set_defaults(fn=_cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
