"""End-to-end batch pipeline: term sheets + quotes -> analytics, curves, demand.

Stages (each failure is isolated to the offending record, never the batch):

1. load + validate term sheets          -> rejected_termsheets.csv
2. validate / de-duplicate quotes       -> rejected_quotes.csv
3. price every quoted bond (Decimal)    -> analytics.csv / analytics.json
   (optionally fanned out over a process pool; output order is by bond_id, so
   results are byte-identical for any worker count)
4. bootstrap one zero curve per currency from benchmark bonds -> curves.json
5. Z-spread of every priced bond over its currency curve
6. fit price elasticity of demand, price the new issue at its clearing level
7. manifest.json: SHA-256 of every output (determinism proof)
"""
from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

from .holiday_calendar import CalendarRegistry, HolidayCalendar
from .conventions import q
from .curve import KEY_TENORS, BootstrapInstrument, ZeroCurve, bootstrap, key_rate_durations, z_spread
from .elasticity import ElasticityError, fit_demand, yield_elasticity_of_demand
from .market_data import Quote, QuoteType, Reject, Rejection, ValidationConfig, read_quotes_csv, validate_quotes
from .pricing import Analytics, BondPricer, PricingError, position
from .termsheet import Bond, TermSheetError
from .workout import Workout, is_callable, price_from_ytw, yield_to_worst


@dataclass(frozen=True)
class RunConfig:
    as_of: datetime
    trade_date: date
    max_quote_age: timedelta = timedelta(hours=24)
    new_issue: Optional[dict] = None

    @classmethod
    def from_file(cls, path: Path) -> "RunConfig":
        raw = json.loads(Path(path).read_text())
        as_of = datetime.fromisoformat(raw["as_of"])
        return cls(
            as_of=as_of,
            trade_date=date.fromisoformat(raw.get("trade_date", as_of.date().isoformat())),
            max_quote_age=timedelta(hours=float(raw.get("max_quote_age_hours", 24))),
            new_issue=raw.get("new_issue"),
        )


@dataclass
class RunResult:
    analytics: dict[str, Analytics] = field(default_factory=dict)
    z_spreads: dict[str, float] = field(default_factory=dict)
    curves: dict[str, ZeroCurve] = field(default_factory=dict)
    quote_rejections: list[Rejection] = field(default_factory=list)
    termsheet_rejections: list[tuple[str, str]] = field(default_factory=list)
    quotes: dict[str, Quote] = field(default_factory=dict)
    elasticity: Optional[dict] = None
    manifest: dict[str, str] = field(default_factory=dict)
    workouts: dict[str, Workout] = field(default_factory=dict)  # yield-to-worst for callables
    key_rates: dict[str, list[tuple[float, float]]] = field(default_factory=dict)


def load_termsheets(path: Path) -> tuple[dict[str, Bond], list[tuple[str, str]]]:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected a JSON array of term sheets")
    bonds: dict[str, Bond] = {}
    errors: list[tuple[str, str]] = []
    for item in raw:
        bid = str(item.get("bond_id", "?")) if isinstance(item, dict) else "?"
        try:
            bond = Bond.from_dict(item)
        except TermSheetError as exc:
            errors.append((bid, str(exc)))
            continue
        if bond.bond_id in bonds:
            errors.append((bid, "duplicate bond_id"))
            continue
        bonds[bond.bond_id] = bond
    return bonds, errors


PriceResult = tuple[str, Optional[Analytics], str, Optional[Workout]]


def _price_one(task: tuple[Bond, HolidayCalendar, str, str, date]) -> PriceResult:
    """Price one quoted bond. Callable bonds also get yield-to-worst; a yield
    quote on a callable is interpreted as a yield-to-worst (market convention)."""
    bond, cal, quote_type, mid, trade_date = task
    pricer = BondPricer(bond, cal)
    try:
        settle = pricer.settlement_date(trade_date)
        if quote_type == QuoteType.PRICE.value:
            clean = Decimal(mid)
        elif is_callable(bond):
            clean = price_from_ytw(bond, cal, settle, Decimal(mid))[0].analytics.clean
        else:
            return bond.bond_id, pricer.from_yield(settle, Decimal(mid)), "", None
        an = pricer.from_clean(settle, clean)
        worst = yield_to_worst(bond, cal, settle, clean)[0] if is_callable(bond) else None
        return bond.bond_id, an, "", worst
    except (PricingError, TermSheetError) as exc:
        return bond.bond_id, None, str(exc), None


def price_quoted(
    bonds: dict[str, Bond],
    calendars: CalendarRegistry,
    quotes: dict[str, Quote],
    trade_date: date,
    workers: int = 1,
) -> tuple[dict[str, Analytics], list[Rejection], dict[str, Workout]]:
    tasks = []
    errors: list[Rejection] = []
    for bond_id in sorted(quotes):
        bond = bonds[bond_id]
        try:
            cal = calendars.get(bond.calendar)
        except KeyError as exc:
            errors.append(Rejection(quotes[bond_id].row, bond_id, Reject.UNPRICEABLE, str(exc)))
            continue
        qt = quotes[bond_id]
        tasks.append((bond, cal, qt.quote_type.value, str(qt.mid), trade_date))

    if workers > 1 and len(tasks) > 64:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_price_one, tasks, chunksize=max(1, len(tasks) // (workers * 8))))
    else:
        results = [_price_one(t) for t in tasks]

    out: dict[str, Analytics] = {}
    workouts: dict[str, Workout] = {}
    for bond_id, an, err, wk in results:
        if an is None:
            errors.append(Rejection(quotes[bond_id].row, bond_id, Reject.UNPRICEABLE, err))
            continue
        out[bond_id] = an
        if wk is not None:
            workouts[bond_id] = wk
    return out, errors, workouts


def build_curves(
    bonds: dict[str, Bond], calendars: CalendarRegistry, analytics: dict[str, Analytics], ref_date: date
) -> dict[str, ZeroCurve]:
    by_ccy: dict[str, list[BootstrapInstrument]] = {}
    for bond_id, an in sorted(analytics.items()):
        bond = bonds[bond_id]
        if bond.benchmark:
            by_ccy.setdefault(bond.currency, []).append(
                BootstrapInstrument(bond, calendars.get(bond.calendar), an.settle, float(an.dirty))
            )
    return {ccy: bootstrap(ref_date, insts, ccy) for ccy, insts in sorted(by_ccy.items())}


def _fmt(x: Decimal, places: int) -> str:
    return str(q(x, places))


ANALYTICS_COLUMNS = [
    "bond_id", "currency", "quote_type", "settle", "next_coupon", "clean", "accrued", "dirty",
    "ytm", "macaulay_duration", "modified_duration", "convexity", "dv01", "yield_elasticity",
    "z_spread_bp", "ytw", "workout_type", "workout_date", "ex_coupon", "n_flows", "solver_iterations",
]


def _analytics_row(
    bond: Bond, an: Analytics, quote: Optional[Quote], zs: Optional[float], wk: Optional[Workout] = None
) -> dict[str, Any]:
    return {
        "bond_id": an.bond_id,
        "currency": bond.currency,
        "quote_type": quote.quote_type.value if quote else "",
        "settle": an.settle.isoformat(),
        "next_coupon": an.next_coupon_date.isoformat(),
        # Market practice: round clean and accrued, settle on their sum, so the
        # published identity clean + accrued == dirty holds digit-for-digit.
        "clean": _fmt(an.clean, 8),
        "accrued": _fmt(an.accrued, 8),
        "dirty": str(q(an.clean, 8) + q(an.accrued, 8)),
        "ytm": _fmt(an.ytm, 10),
        "macaulay_duration": _fmt(an.macaulay_duration, 8),
        "modified_duration": _fmt(an.modified_duration, 8),
        "convexity": _fmt(an.convexity, 8),
        "dv01": _fmt(an.dv01, 10),
        "yield_elasticity": _fmt(an.yield_elasticity, 8),
        "z_spread_bp": "" if zs is None else f"{round(zs * 1e4, 4) + 0.0:.4f}",
        # non-callable bonds: worst case is maturity, so YTW == YTM
        "ytw": _fmt(wk.analytics.ytm if wk else an.ytm, 10),
        "workout_type": wk.kind if wk else "MATURITY",
        "workout_date": (wk.workout_date if wk else bond.maturity_date).isoformat(),
        "ex_coupon": str(an.ex_coupon).lower(),
        "n_flows": an.n_flows,
        "solver_iterations": an.iterations,
    }


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(data_dir: Path, out_dir: Path, workers: int = 1, emit_cashflows: bool = True) -> RunResult:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig.from_file(data_dir / "config.json")
    cal_path = data_dir / "calendars.json"
    calendars = CalendarRegistry.from_file(cal_path) if cal_path.exists() else CalendarRegistry()
    res = RunResult()

    bonds, res.termsheet_rejections = load_termsheets(data_dir / "termsheets.json")

    vcfg = ValidationConfig(as_of=cfg.as_of, max_age=cfg.max_quote_age)
    res.quotes, res.quote_rejections = validate_quotes(read_quotes_csv(data_dir / "quotes.csv"), set(bonds), vcfg)

    res.analytics, price_errors, res.workouts = price_quoted(bonds, calendars, res.quotes, cfg.trade_date, workers)
    res.quote_rejections = sorted(res.quote_rejections + price_errors, key=lambda r: (r.row, r.reason.value))

    res.curves = build_curves(bonds, calendars, res.analytics, cfg.trade_date)
    for bond_id, an in sorted(res.analytics.items()):
        bond = bonds[bond_id]
        curve = res.curves.get(bond.currency)
        if curve is not None:
            pos = position(bond, calendars.get(bond.calendar), an.settle)
            try:
                res.z_spreads[bond_id] = z_spread(curve, pos, an.dirty)
            except PricingError:
                continue
            res.key_rates[bond_id] = key_rate_durations(curve, pos, res.z_spreads[bond_id])

    demand_path = data_dir / "demand.csv"
    if cfg.new_issue and demand_path.exists():
        res.elasticity = _new_issue(cfg, bonds, calendars, demand_path, res.curves)

    # ---- outputs -------------------------------------------------------------------
    rows = [
        _analytics_row(bonds[b], an, res.quotes.get(b), res.z_spreads.get(b), res.workouts.get(b))
        for b, an in sorted(res.analytics.items())
    ]
    _write_csv(out_dir / "analytics.csv", ANALYTICS_COLUMNS, rows)
    (out_dir / "analytics.json").write_text(json.dumps(rows, indent=1) + "\n")
    _write_csv(
        out_dir / "rejected_quotes.csv",
        ["row", "bond_id", "reason", "detail"],
        [{"row": r.row, "bond_id": r.bond_id, "reason": r.reason.value, "detail": r.detail} for r in res.quote_rejections],
    )
    _write_csv(
        out_dir / "rejected_termsheets.csv",
        ["bond_id", "error"],
        [{"bond_id": b, "error": e} for b, e in res.termsheet_rejections],
    )
    curves_json = {
        ccy: {
            "ref_date": c.ref_date.isoformat(),
            "pillars": [{"t": round(t, 10), "zero_cc": round(r, 12)} for t, r in zip(c.times, c.rates)],
        }
        for ccy, c in res.curves.items()
    }
    (out_dir / "curves.json").write_text(json.dumps(curves_json, indent=1) + "\n")
    _write_csv(
        out_dir / "key_rate_durations.csv",
        ["bond_id", "currency"] + [f"krd_{int(t)}y" for t in KEY_TENORS] + ["krd_sum"],
        [
            {"bond_id": b, "currency": bonds[b].currency,
             **{f"krd_{int(t)}y": f"{k:.8f}" for t, k in krs},
             "krd_sum": f"{sum(k for _, k in krs):.8f}"}
            for b, krs in sorted(res.key_rates.items())
        ],
    )
    if res.elasticity is not None:
        (out_dir / "elasticity.json").write_text(json.dumps(res.elasticity, indent=1) + "\n")
    if emit_cashflows:
        cf_rows = []
        for b, an in sorted(res.analytics.items()):
            pos = position(bonds[b], calendars.get(bonds[b].calendar), an.settle)
            for cf, t in zip(pos.flows, pos.times):
                cf_rows.append({
                    "bond_id": b,
                    "accrual_start": cf.accrual_start.isoformat(),
                    "accrual_end": cf.accrual_end.isoformat(),
                    "payment_date": cf.payment_date.isoformat(),
                    "year_fraction": _fmt(cf.year_fraction, 12),
                    "notional": _fmt(cf.notional, 8),
                    "coupon": _fmt(cf.coupon, 10),
                    "principal": _fmt(cf.principal, 10),
                    "t_periods": _fmt(t, 12),
                })
        _write_csv(
            out_dir / "cashflows.csv",
            ["bond_id", "accrual_start", "accrual_end", "payment_date", "year_fraction",
             "notional", "coupon", "principal", "t_periods"],
            cf_rows,
        )

    written = ["analytics.csv", "analytics.json", "rejected_quotes.csv", "rejected_termsheets.csv", "curves.json",
               "key_rate_durations.csv"]
    if res.elasticity is not None:
        written.append("elasticity.json")
    if emit_cashflows:
        written.append("cashflows.csv")
    outputs = sorted(out_dir / name for name in written)
    res.manifest = {p.name: _sha256(p) for p in outputs}
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in res.manifest.items()).encode()).hexdigest()
    (out_dir / "manifest.json").write_text(
        json.dumps({"files": res.manifest, "combined_sha256": combined}, indent=1) + "\n"
    )
    res.manifest["combined_sha256"] = combined
    _write_report(out_dir / "report.md", cfg, bonds, res)
    return res


def _new_issue(cfg: RunConfig, bonds, calendars, demand_path: Path, curves) -> dict:
    ni = cfg.new_issue or {}
    segment = ni.get("demand_segment")
    prices, qty = [], []
    with open(demand_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if segment and row.get("segment") != segment:
                continue
            try:
                prices.append(float(row["price"]))
                qty.append(float(row["quantity"]))
            except (KeyError, ValueError):
                continue
    out: dict[str, Any] = {"segment": segment}
    try:
        fit = fit_demand(prices, qty)
    except ElasticityError as exc:
        out["error"] = str(exc)
        return out
    out["fit"] = {k: round(v, 10) if isinstance(v, float) else v for k, v in fit.to_dict().items()}
    bond = bonds.get(ni.get("bond_id", ""))
    target = float(ni.get("target_quantity", 0))
    if bond is None or target <= 0:
        out["error"] = "new_issue bond_id unknown or target_quantity missing"
        return out
    clearing_clean = fit.clearing_price(target)
    pricer = BondPricer(bond, calendars.get(bond.calendar))
    settle = pricer.settlement_date(cfg.trade_date)
    try:
        an = pricer.from_clean(settle, Decimal(repr(round(clearing_clean, 8))))
    except PricingError as exc:
        out["error"] = f"clearing price {clearing_clean:.6f} not priceable: {exc}"
        return out
    out["new_issue"] = {
        "bond_id": bond.bond_id,
        "target_quantity": target,
        "clearing_clean_price": round(clearing_clean, 8),
        "clearing_ytm": _fmt(an.ytm, 10),
        "modified_duration": _fmt(an.modified_duration, 8),
        "yield_elasticity_of_price": _fmt(an.yield_elasticity, 8),
        "yield_elasticity_of_demand": round(
            yield_elasticity_of_demand(fit.elasticity, float(an.yield_elasticity)), 8
        ),
        "quantity_if_priced_1pct_higher": round(fit.quantity_at(clearing_clean * 1.01), 6),
    }
    curve = curves.get(bond.currency)
    if curve is not None:
        out["new_issue"]["z_spread_bp"] = round(
            z_spread(curve, position(bond, calendars.get(bond.calendar), settle), an.dirty) * 1e4, 4
        )
    return out


def _write_report(path: Path, cfg: RunConfig, bonds: dict[str, Bond], res: RunResult) -> None:
    by_reason: dict[str, int] = {}
    for r in res.quote_rejections:
        by_reason[r.reason.value] = by_reason.get(r.reason.value, 0) + 1
    lines = [
        "# Bond Pricing Run Report",
        "",
        f"- as_of: `{cfg.as_of.isoformat()}`  trade_date: `{cfg.trade_date}`",
        f"- term sheets loaded: **{len(bonds)}** (rejected: {len(res.termsheet_rejections)})",
        f"- quotes accepted: **{len(res.quotes)}**  bonds priced: **{len(res.analytics)}**",
        f"- quote rejections: {len(res.quote_rejections)} "
        + (", ".join(f"{k}={v}" for k, v in sorted(by_reason.items())) or "none"),
        f"- curves built: {', '.join(f'{c} ({len(v.times)} pillars)' for c, v in res.curves.items()) or 'none'}",
        f"- determinism fingerprint (combined SHA-256): `{res.manifest.get('combined_sha256', '')}`",
        "",
    ]
    if len(res.analytics) <= 50:
        lines += [
            "| bond | clean | accrued | YTM % | mod dur | convexity | DV01 | Z-spread bp |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for b, an in sorted(res.analytics.items()):
            zs = res.z_spreads.get(b)
            lines.append(
                f"| {b} | {q(an.clean, 4)} | {q(an.accrued, 4)} | {q(an.ytm * 100, 4)} | "
                f"{q(an.modified_duration, 4)} | {q(an.convexity, 3)} | {q(an.dv01, 5)} | "
                f"{'' if zs is None else f'{zs * 1e4:.2f}'} |"
            )
        lines.append("")
    if res.elasticity and "new_issue" in res.elasticity:
        fit, ni = res.elasticity["fit"], res.elasticity["new_issue"]
        lines += [
            "## Demand elasticity & new-issue pricing",
            "",
            f"- price elasticity of demand: **{fit['elasticity']:.3f}** "
            f"(95% CI {fit['ci95_low']:.3f} .. {fit['ci95_high']:.3f}, HC1 s.e., n={fit['n']}, R^2={fit['r2']:.3f})",
            f"- `{ni['bond_id']}` clears {ni['target_quantity']:g} units at clean "
            f"**{ni['clearing_clean_price']:.4f}** -> YTM **{float(ni['clearing_ytm']) * 100:.4f}%**",
            f"- yield elasticity of demand: {ni['yield_elasticity_of_demand']:.3f}",
            "",
        ]
    path.write_text("\n".join(lines))
