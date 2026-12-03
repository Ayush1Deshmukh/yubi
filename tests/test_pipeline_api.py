"""End-to-end pipeline, determinism, concurrency and the HTTP API."""
from __future__ import annotations

import csv
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine.cli import main as cli_main
from bondengine.holiday_calendar import CalendarRegistry
from bondengine.pipeline import run
from bondengine.server import price_request, serve
from bondengine.synthetic import generate

from .conftest import SAMPLE


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_sample_run_outputs_and_invariants(tmp_path):
    res = run(SAMPLE, tmp_path)
    rows = {r["bond_id"]: r for r in _read(tmp_path / "analytics.csv")}
    assert len(rows) == 22
    reasons = {r["reason"] for r in _read(tmp_path / "rejected_quotes.csv")}
    assert {"CROSSED", "STALE", "MALFORMED", "NON_POSITIVE", "UNKNOWN_BOND", "FUTURE_TIMESTAMP",
            "WIDE_SPREAD", "OUT_OF_BOUNDS", "SUPERSEDED"} <= reasons
    assert {r["bond_id"] for r in _read(tmp_path / "rejected_termsheets.csv")} == {
        "BAD-MATURITY", "BAD-DAYCOUNT", "BAD-AMORT"}
    for r in rows.values():
        assert Decimal(r["clean"]) + Decimal(r["accrued"]) - Decimal(r["dirty"]) == 0
    # every benchmark reprices on its own curve: Z-spread == 0
    for bid in ("INGOV-7.10-2028", "INGOV-7.25-2053", "USGOV-4.00-2027", "EUGOV-2.50-2035"):
        assert abs(float(rows[bid]["z_spread_bp"])) < 0.01
    # credit bonds price wide of the sovereign curve
    assert float(rows["CORP-AA-AMORT-9.25-2030"]["z_spread_bp"]) > 100
    # ex-coupon bond trades with negative accrued
    assert rows["CORP-AAA-EXCPN-2027"]["ex_coupon"] == "true" and Decimal(rows["CORP-AAA-EXCPN-2027"]["accrued"]) < 0
    el = json.loads((tmp_path / "elasticity.json").read_text())
    assert el["fit"]["ci95_low"] < el["fit"]["elasticity"] < el["fit"]["ci95_high"] < 0
    assert 0.05 < float(el["new_issue"]["clearing_ytm"]) < 0.12
    assert set(res.curves) == {"INR", "USD", "EUR"}


def test_pipeline_is_bitwise_deterministic(tmp_path):
    a = run(SAMPLE, tmp_path / "a")
    b = run(SAMPLE, tmp_path / "b")
    assert a.manifest == b.manifest


def test_parallel_and_serial_outputs_identical(tmp_path):
    data = tmp_path / "data"
    generate(data, 300, seed=11, trade_date=date(2026, 12, 3))
    serial = run(data, tmp_path / "s", workers=1)
    parallel = run(data, tmp_path / "p", workers=3)
    assert serial.manifest == parallel.manifest
    assert len(serial.analytics) > 250


def test_stress_universe_adversarial_quotes_all_rejected(tmp_path):
    data = tmp_path / "data"
    stats = generate(data, 400, seed=99, trade_date=date(2026, 12, 3), adversarial_rate=0.2)
    res = run(data, tmp_path / "out", emit_cashflows=False)
    adv = [r for r in _read(data / "quotes.csv") if r["source"].startswith("ADV")]
    assert len(adv) == stats["adversarial"]
    rejected_rows = {r.row for r in res.quote_rejections}
    all_rows = _read(data / "quotes.csv")
    for i, r in enumerate(all_rows, start=1):
        if r["source"].startswith("ADV"):
            assert i in rejected_rows, r
    assert len(res.analytics) + len({r.bond_id for r in res.quote_rejections if r.reason.value == "UNPRICEABLE"}) \
        == stats["bonds"]


def test_cli_run(tmp_path, capsys):
    assert cli_main(["run", "--data", str(SAMPLE), "--out", str(tmp_path)]) == 0
    assert "priced 22 bonds" in capsys.readouterr().out
    assert (tmp_path / "report.md").exists()


# ---- API -------------------------------------------------------------------------

REQ = {
    "termsheet": {"bond_id": "API", "issue_date": "2024-01-15", "maturity_date": "2034-01-15",
                  "coupon_rate": "0.07", "frequency": 2, "day_count": "30/360-US"},
    "trade_date": "2026-12-03",
}


def test_price_request_roundtrip():
    cals = CalendarRegistry()
    a = price_request({**REQ, "yield": "0.0675"}, cals)
    b = price_request({**REQ, "clean_price": a["clean"]}, cals)
    assert abs(Decimal(b["ytm"]) - Decimal("0.0675")) < Decimal("1e-10")
    with pytest.raises(ValueError):
        price_request({**REQ, "yield": "0.05", "clean_price": "100"}, cals)


def test_http_server_concurrent_requests():
    srv = serve("127.0.0.1", 0, CalendarRegistry())
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with urllib.request.urlopen(url + "/healthz") as r:
            assert json.loads(r.read())["status"] == "ok"

        def call(y: str) -> dict:
            body = json.dumps({**REQ, "yield": y}).encode()
            req = urllib.request.Request(url + "/v1/price", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read())

        ys = [f"0.0{k:02d}" for k in range(1, 41)]
        with ThreadPoolExecutor(8) as ex:
            concurrent = list(ex.map(call, ys))
        serial = [call(y) for y in ys]
        assert concurrent == serial  # thread-local Decimal contexts: no cross-talk

        bad = urllib.request.Request(url + "/v1/price", b"{not json", {"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400
        for body in (b"[1, 2]", b'{"termsheet": [1]}', b'"x"'):
            with pytest.raises(urllib.error.HTTPError) as e3:
                urllib.request.urlopen(urllib.request.Request(url + "/v1/price", body))
            assert e3.value.code == 400
        bad_len = urllib.request.Request(url + "/v1/price", b"{}", {"Content-Length": "abc"})
        with pytest.raises(urllib.error.HTTPError) as e4:
            urllib.request.urlopen(bad_len)
        assert e4.value.code == 400
        bad2 = urllib.request.Request(url + "/v1/price", json.dumps({**REQ, "clean_price": "-3"}).encode())
        with pytest.raises(urllib.error.HTTPError) as e2:
            urllib.request.urlopen(bad2)
        assert e2.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_subcommands_smoke(tmp_path, capsys):
    """Every CLI entry point runs end-to-end on a tiny workload."""
    data = tmp_path / "gen"
    assert cli_main(["generate", "--n", "40", "--seed", "3", "--out", str(data)]) == 0
    assert cli_main(["bench", "--n", "60", "--seed", "3", "--out", str(tmp_path / "b.json")]) == 0
    bench = json.loads((tmp_path / "b.json").read_text())
    assert bench["parity"]["max_abs_price_diff_per_100"] < 1e-9 and bench["parity"]["grid_strictly_monotone"]
    assert cli_main(["replay", "--data", str(data), "--ticks", "300", "--out", str(tmp_path / "r.json")]) == 0
    rp = json.loads((tmp_path / "r.json").read_text())
    assert rp["warm_start"]["accepted"] == rp["cold_start"]["accepted"] > 0
    req = tmp_path / "req.json"
    req.write_text(json.dumps({**REQ, "yield": "0.07"}))
    capsys.readouterr()
    assert cli_main(["price", str(req)]) == 0
    priced = json.loads(capsys.readouterr().out)
    assert Decimal(priced["ytm"]) == Decimal("0.07")
    assert cli_main(["demo", "--out", str(tmp_path / "demo"), "--stress-n", "40", "--bench-n", "40",
                     "--ticks", "200", "--workers", "1"]) == 0
    assert (tmp_path / "demo" / "replay.json").exists() and (tmp_path / "demo" / "sample" / "manifest.json").exists()
