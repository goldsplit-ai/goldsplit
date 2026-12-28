"""Ready-made answers for the pages everybody opens, rendered in the background.

A distant reader waits half a second for each round trip (2026-12-26), so the page carries the answers behind every
tab and the recent submissions follow in one request. A click then waits for neither the network nor the database.
A request without a ready answer runs the live route, which reports any fault itself.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode

from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response

from dashboard.sources import DashboardJSON, reading, selected

TABS_EVERY_S, DETAILS_EVERY_S = 10, 60
STALE_S = 180  # An answer older than this means the renderer stopped, so the live route answers.
RECENT = 100
STATIC_DIR = Path(__file__).resolve().parent / "static"

# What the page asks for, exactly as it spells the request, and the arguments its route needs.
ARENA_REQUESTS = {
    "/api/overview": {},
    "/api/submissions?limit=200": {"status": None, "hotkey": None, "q": None, "active": None,
                                   "order": "desc", "limit": 200, "offset": 0},
    "/api/queue": {}, "/api/winners": {}, "/api/miners": {}, "/api/health": {},
    "/api/events?limit=200": {"limit": 200},
}
SHARED_REQUESTS = {"/api/arenas": {}, "/api/weights?limit=20": {"limit": 20}}


class Answer(NamedTuple):
    """One rendered response, its compressed form and when it was read."""

    body: bytes
    packed: bytes
    tag: str
    media: str
    at: float


_ready: dict[tuple[str | None, str], Answer] = {}


def render(source, route, **arguments) -> bytes:
    """The bytes the live route would send for ``source``."""
    token = selected.set(source)
    try:
        return DashboardJSON(jsonable_encoder(route(**arguments))).body
    finally:
        selected.reset(token)


def page(source, extra=()) -> str:
    """The page with its code and every ready answer of ``source`` inside, so it draws without another request."""
    ready = {path: _ready.get((source.key, path)) or _ready.get((None, path))
             for path in (*SHARED_REQUESTS, *ARENA_REQUESTS)} if source else {}
    answers = {path: answer.body for path, answer in ready.items() if answer} | dict(extra)
    boot = b'{"arena":%b,"answers":{%b}}' % (json.dumps(source.key if source else "").encode(), b",".join(
        json.dumps(path).encode() + b":" + body for path, body in answers.items()))
    # Answers quote miners' own error text; without "<" none of it can close the script element.
    return (STATIC_DIR / "index.html").read_text().replace(
        '<script src="/static/performance.js"></script>',
        "<script>" + (STATIC_DIR / "performance.js").read_text() + "</script>").replace(
        '<script id="boot" type="application/json">null</script>',
        '<script id="boot" type="application/json">' + boot.decode().replace("<", "\\u003c") + "</script>")


def _publish(key, make, media="application/json"):
    try:
        body = make()
    except Exception:  # noqa: BLE001 - the live route repeats the read and reports the fault to its caller
        _ready.pop(key, None)
        return None
    _ready[key] = Answer(body, gzip.compress(body, 9, mtime=0), 'W/"' + hashlib.sha256(body).hexdigest() + '"',
                         media, time.monotonic())
    return body


def refresh(app, *, details: bool) -> None:
    """Render every tab of every arena, then the page around them, then the recent submissions when asked."""
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    sources = app.state.dashboard_sources
    with reading():
        for path, arguments in SHARED_REQUESTS.items():
            _publish((None, path), lambda: render(None, routes[path.partition("?")[0]], **arguments))
        for source in sources.values():
            read = {path: _publish((source.key, path), lambda: render(source, routes[path.partition("?")[0]], **arguments))
                    for path, arguments in ARENA_REQUESTS.items()}
            slug, listed = source.public()["slug"], read["/api/submissions?limit=200"]
            for path in ("/" + slug, *(["/"] if source.key == app.state.dashboard_default else [])):
                if listed is None:  # An arena without an intake database shows its preview page.
                    _ready.pop((None, path), None)
                else:
                    _publish((None, path), lambda: page(source).encode(), "text/html; charset=utf-8")
            if details and listed is not None:
                recent = [row["reservation_id"] for row in json.loads(listed)["items"][:RECENT]]
                _publish((source.key, "/api/details"), lambda: render(source, lambda: {"items": [
                    routes["/api/submissions/{reservation_id}"](rid, Response()) for rid in recent]}))


def start(app) -> None:
    """Keep the answers fresh for as long as the process runs."""
    def loop():
        detailed = None
        while True:
            due = detailed is None or time.monotonic() - detailed >= DETAILS_EVERY_S
            if detailed is None:
                refresh(app, details=False)  # The tabs are ready before the first read of every old log.
            refresh(app, details=due)
            detailed = time.monotonic() if due else detailed
            time.sleep(TABS_EVERY_S)
    threading.Thread(target=loop, name="snapshot", daemon=True).start()


def install_snapshots(app) -> None:
    """Answer from the rendered bytes when they match the request exactly."""
    @app.middleware("http")
    async def ready_answer(request, call_next):
        query = dict(request.query_params)
        arena = query.pop("arena", app.state.dashboard_default)
        path = request.url.path + ("?" + urlencode(query) if query else "")
        answer = _ready.get((arena, path)) or _ready.get((None, path))
        if (answer is None or request.method != "GET" or time.monotonic() - answer.at > STALE_S
                or "gzip" not in request.headers.get("accept-encoding", "")):
            return await call_next(request)
        headers = {"ETag": answer.tag, "Cache-Control": "private, no-cache", "Vary": "Accept-Encoding"}
        if request.headers.get("if-none-match") == answer.tag:
            return Response(status_code=304, headers=headers)
        return Response(answer.packed, media_type=answer.media, headers=headers | {"Content-Encoding": "gzip"})
