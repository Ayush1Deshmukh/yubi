"""Minimal JSON-over-HTTP pricing API (stdlib only, no framework dependency).

    GET  /healthz
    POST /v1/price   {"termsheet": {...}, "trade_date": "YYYY-MM-DD",
                      "settle": optional, "clean_price" | "dirty_price" | "yield": "..."}

ThreadingHTTPServer handles requests concurrently; this is safe because every
engine entry point runs inside its own thread-local Decimal context and all
shared state (the cash-flow cache) is immutable.
"""
from __future__ import annotations

import json
from datetime import date
from decimal import Decimal, InvalidOperation
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .holiday_calendar import CalendarRegistry
from .conventions import q
from .pricing import Analytics, BondPricer, PricingError
from .termsheet import Bond, TermSheetError

MAX_BODY = 64 * 1024


def analytics_to_json(an: Analytics) -> dict[str, Any]:
    return {
        "bond_id": an.bond_id,
        "settle": an.settle.isoformat(),
        "ytm": str(q(an.ytm, 12)),
        "clean": str(q(an.clean, 10)),
        "dirty": str(q(an.clean, 10) + q(an.accrued, 10)),  # == clean + accrued as published
        "accrued": str(q(an.accrued, 10)),
        "macaulay_duration": str(q(an.macaulay_duration, 10)),
        "modified_duration": str(q(an.modified_duration, 10)),
        "convexity": str(q(an.convexity, 10)),
        "dv01": str(q(an.dv01, 12)),
        "yield_elasticity": str(q(an.yield_elasticity, 10)),
        "ex_coupon": an.ex_coupon,
        "next_coupon_date": an.next_coupon_date.isoformat(),
        "n_flows": an.n_flows,
    }


def price_request(payload: dict, calendars: CalendarRegistry) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("termsheet"), dict):
        raise ValueError("body must be a JSON object with a 'termsheet' object")
    bond = Bond.from_dict(payload["termsheet"])
    pricer = BondPricer(bond, calendars.get(bond.calendar))
    settle = (
        date.fromisoformat(payload["settle"])
        if payload.get("settle")
        else pricer.settlement_date(date.fromisoformat(payload["trade_date"]))
    )
    given = [k for k in ("clean_price", "dirty_price", "yield") if k in payload]
    if len(given) != 1:
        raise ValueError("provide exactly one of clean_price, dirty_price, yield")
    value = Decimal(str(payload[given[0]]))
    if given[0] == "clean_price":
        an = pricer.from_clean(settle, value)
    elif given[0] == "dirty_price":
        an = pricer.from_dirty(settle, value)
    else:
        an = pricer.from_yield(settle, value)
    return analytics_to_json(an)


def make_handler(calendars: CalendarRegistry):
    class Handler(BaseHTTPRequestHandler):
        server_version = "bondengine/1.0"
        timeout = 10  # seconds per socket read: a stalled client cannot pin a worker thread

        def log_message(self, *args):  # keep stdout clean
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/healthz":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/price":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY:
                self._send(413 if length > MAX_BODY else 400, {"error": "invalid body length"})
                return
            try:
                payload = json.loads(self.rfile.read(length))
                self._send(200, price_request(payload, calendars))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, InvalidOperation,
                    TermSheetError, PricingError) as exc:
                self._send(400, {"error": f"{type(exc).__name__}: {exc}"})
            except Exception:  # never drop a connection without a response
                self._send(500, {"error": "internal error"})

    return Handler


class PricingHTTPServer(ThreadingHTTPServer):
    # The stdlib default backlog is 5: bursts of >5 simultaneous connects get
    # reset by the kernel. A deep backlog absorbs bursts; daemon threads let
    # shutdown proceed without waiting on idle keep-alive clients.
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True


def serve(host: str, port: int, calendars: CalendarRegistry) -> ThreadingHTTPServer:
    return PricingHTTPServer((host, port), make_handler(calendars))
