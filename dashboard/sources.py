"""Request-scoped dashboard sources; presentation never changes reward authority."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from urllib.parse import urlencode

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response

from dashboard.enrichment import readers

selected = ContextVar("dashboard_source", default=None)
_process_tables = ContextVar("dashboard_process_tables", default=None)
_PATHS = {"db": "DB_PATH", "mission": "MISSION", "audit": "AUDIT_PATH",
          "spool": "SPOOL", "heartbeat": "HEARTBEAT_PATH", "registration": "REGISTRATION_PATH",
          "logs": "LOG_ROOT", "evidence_state": "QUAL_EVIDENCE_STATE", "stage": "STAGE_ROOT"}


@dataclass
class DashboardSource:
    """One explicit read-only plane and its independent enrichment cache."""

    key: str
    label: str
    model: str
    values: dict
    processes: dict
    weights_included: bool
    checkpoint: dict | None
    slug: str = ""
    submissions_open: bool = True
    scale_estimates: dict | None = None

    def public(self):
        """Expose labels and reward status, never operator filesystem coordinates."""
        return {"key": self.key, "slug": self.slug or self.key,
                "label": self.label, "model": self.model,
                "submissions_open": self.submissions_open,
                "raw_logs_open": self.values["RAW_LOGS_OPEN"],
                "scale_note": (self.scale_estimates or {}).get("note"),
                "weights_status": "included in global offer" if self.weights_included
                else "weights off / not yet in served vector"}


def value(name, fallback):
    """Resolve request-local inputs without mutating shared module globals."""
    source = selected.get()
    return source.values[name] if source is not None and name in source.values else fallback


def worker_spools(root):
    """Use only this plane's registered worker directories, including retained batches."""
    if not value("WORKER_ARENA", ""):
        return (root,)
    return tuple(sorted(path for path in root.glob("*") if not path.is_symlink()
                        and (path / "state/current-registration.json").is_file()))


def current_spools(root):
    """Leave out other arenas' workers, and any silent for an hour: a retired rental's folders stay with its last requests."""
    spools, arena = worker_spools(root), value("WORKER_ARENA", "")
    if not arena:
        return spools
    beats = {path: path / "state/heartbeat.json" for path in spools}
    return tuple(path for path in spools if beats[path].is_file() and time.time() - beats[path].stat().st_mtime < 3600
                 and json.loads((path / "state/current-registration.json").read_text())["worker_readiness"]["arena_id"] == arena)


def worker_heartbeats(heartbeat_path, registration, now):
    """Keep the relay's local pulse separate from the last verified worker observation.

    Only successful SSH polls replace worker-heartbeat.json. Its original worker
    timestamp ages through failed polls and long transfers; relay activity cannot
    make the worker current. Deployments without that observation report unknown.
    """
    result = {}
    for key, path in (("gpu_heartbeat", heartbeat_path.with_name("worker-heartbeat.json")),
                      ("relay_heartbeat", heartbeat_path)):
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            row = {}
        if not isinstance(row, dict):
            row = {}
        stamp = row.get("time_unix")
        age = max(0, now - stamp) if type(stamp) is int and 0 < stamp <= now + 5 else None
        bindings = ("worker_epoch", "ready_receipt_digest", "worker_readiness_digest")
        state = ("unknown" if age is None or not all(registration.get(k) for k in bindings) else
                 "epoch_mismatch" if any(row.get(k) != registration[k] for k in bindings) else
                 "stale" if age > 120 else row.get("state", "unknown"))
        fresh = age is not None and age <= 120 and state not in ("unknown", "epoch_mismatch", "stale")
        result[key] = {
            "state": state, "reported_state": row.get("state"), "age_s": age, "fresh": fresh,
            "adapter_alive": bool(row.get("adapter_alive")) if fresh else False,
            "active_request_id": row.get("active_request_id") if fresh else None,
            "worker_epoch": row.get("worker_epoch"),
        }
    return result


def load_sources(path, network, netuid, enrich):
    """Read explicitly configured planes; no discovery of private roots by model name."""
    from dashboard.enrichment import Enrichment

    raw = json.loads(Path(path).read_text())
    optional = {"weight_producer_config", "weight_producer_pidfile"}
    if (type(raw) is not dict or not {"default", "sources"} <= set(raw)
            or set(raw) - {"default", "sources"} - optional or not raw["sources"]):
        raise ValueError("dashboard sources require default and sources")
    for key in optional & set(raw):
        if not Path(raw[key]).is_absolute():
            raise ValueError("weight producer paths must be absolute")
    intake_paths = {Path(row["paths"]["db"]).resolve() for row in raw["sources"]}
    if any(Path(row["cache"]).resolve() in intake_paths for row in raw["sources"]):
        raise ValueError("enrichment cache cannot be an intake database")
    result, caches, planes = {}, set(), []
    for row in raw["sources"]:
        if set(row) - {"submissions_open", "raw_logs_open", "scale_estimates", "worker_arena"} != {
                "key", "slug", "label", "model", "paths", "cache", "evidence_roots", "cutoff_reservation", "processes",
                "weights_included", "checkpoint"}:
            raise ValueError("dashboard source fields do not match")
        if any(type(row.get(name, True)) is not bool for name in ("submissions_open", "raw_logs_open")):
            raise ValueError("submissions_open and raw_logs_open must be booleans")
        if "worker_arena" in row and (type(row["worker_arena"]) is not str or not row["worker_arena"].strip()):
            raise ValueError("worker_arena must name one competition")
        scale = row.get("scale_estimates")
        if scale is not None and (
                type(scale) is not dict or set(scale) != {"note", "speedups"} or not isinstance(scale["note"], str)
                or not scale["note"] or type(scale["speedups"]) is not dict or not scale["speedups"]
                or any(not re.fullmatch(r"[0-9a-f]{64}", rid) or type(speedup) not in (int, float) or not 0 < speedup < 100
                       for rid, speedup in scale["speedups"].items())):
            raise ValueError("scale_estimates need a note and a positive speedup per reservation id")
        key, slug = row["key"], row["slug"]
        if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", key) or key in result:
            raise ValueError("dashboard source keys must be unique")
        if not isinstance(slug, str) or not re.fullmatch(r"[a-z][a-z0-9._-]{0,63}", slug) or any(
                source.slug == slug for source in result.values()):
            raise ValueError("dashboard source slugs must be unique path names")
        if set(row["paths"]) != set(_PATHS) or type(row["weights_included"]) is not bool:
            raise ValueError("source paths and weight status must be explicit")
        paths = {name: Path(path) for name, path in row["paths"].items()}
        extras, cache = tuple(Path(p) for p in row["evidence_roots"]), Path(row["cache"])
        if any(not p.is_absolute() for p in (*paths.values(), *extras, cache)):
            raise ValueError("dashboard source paths must be absolute")
        db, private, arena = paths["db"].resolve(), (paths["mission"] / "private").resolve(), row.get("worker_arena", "")
        # One intake keeps all its arenas in one database and one private root, where only the name tells them apart.
        if cache.resolve() in caches or any(
                (not arena or not named or arena == named) if db == taken else
                (private == root or private in root.parents or root in private.parents) for taken, root, named in planes):
            raise ValueError("dashboard sources require distinct caches, and distinct databases and private roots "
                             "unless each source of a shared database names its own worker_arena")
        if set(row["processes"]) != {"intake", "supervisor", "relay"} or any(
                not needles or not all(isinstance(n, str) and n for n in needles)
                or not any(n.startswith("/") for n in needles) for needles in row["processes"].values()):
            raise ValueError("process checks require command arguments and an absolute source path")
        values = {_PATHS[name]: p for name, p in paths.items()}
        values.update(WORKER_ARENA=arena, RAW_LOGS_OPEN=row.get("raw_logs_open", True),
                      QUAL_EVIDENCE_EXTRA=extras, CUTOFF_RESERVATION=row["cutoff_reservation"],
                      ENRICHER=Enrichment(cache, network, netuid))
        result[key] = DashboardSource(key, row["label"], row["model"], values,
                                      row["processes"], row["weights_included"], row["checkpoint"], slug,
                                      row.get("submissions_open", True), scale)
        caches.add(cache.resolve())
        planes.append((db, private, arena))
    if raw["default"] not in result:
        raise ValueError("dashboard default source is absent")
    for source in result.values():
        source.values["PEER_DB_PATHS"] = tuple(
            peer.values["DB_PATH"] for peer in result.values() if peer is not source)
    if enrich:
        for source in result.values():
            source.values["ENRICHER"].start()
    return raw["default"], result


def process_matches(role, default=(), *, proc_root=Path("/proc")):
    """Match argv tokens and source paths, never another plane's module substring."""
    source = selected.get()
    needles = source.processes[role] if source else default
    if not needles:
        return False
    tables = _process_tables.get()
    if tables is None:
        tables = {}
    if proc_root not in tables:
        records = []
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                argv = entry.joinpath("cmdline").read_bytes().decode().strip("\0").split("\0")
                tokens = [part for arg in argv for part in (arg.split("=", 1) if arg.startswith("--") else [arg])]
                records.append((entry, tokens))
            except (OSError, UnicodeError):
                continue
        tables[proc_root] = records
    for entry, tokens in tables[proc_root]:
        if not all(needle in tokens for needle in needles if not needle.startswith("/")):
            continue
        try:
            def matches(needle):
                if not needle.startswith("/"):
                    return needle in tokens
                root = Path(needle)
                return any(root == p or root in p.parents for p in (
                    (Path(token) if token.startswith("/") else entry.joinpath("cwd").resolve() / token)
                    for token in tokens if "/" in token))
            if all(matches(needle) for needle in needles):
                return True
        except (OSError, UnicodeError):
            continue
    return False


def scope_reservations(connection):
    """Select one arena without changing the shared chain observations on disk."""
    source = selected.get()
    if source is None:
        return connection
    columns = {row[1] for row in connection.execute("PRAGMA table_info(reservations)")}
    if "competition_arena" not in columns:
        return connection
    try:
        # A manual arena can have queued work before its first GPU is commissioned.
        arena = source.values.get("WORKER_ARENA")
        if not arena:
            arena = json.loads(source.values["REGISTRATION_PATH"].read_text())["worker_readiness"]["arena_id"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        connection.close()
        raise sqlite3.OperationalError("Arena registration unavailable") from exc
    connection.create_function("dashboard_arena", 0, lambda: arena, deterministic=True)
    # One intake keeps every arena's rows. A query reads one of these tables, joins one or follows an id from one.
    for table in ("reservations", "evaluation_leases"):
        connection.execute(f"CREATE TEMP VIEW {table} AS SELECT * FROM main.{table} "
                           "WHERE competition_arena=dashboard_arena()")
    return connection


_SPEEDUPS = ("speedup", "speedup_primary")


def _show_on_current_scale(row, estimates):
    """List a result measured on a retired scale at the operator's estimate for the current one.

    A commission that changes what the speedup measures re-times only the last winner (2026-11-29: Inkling's 2.15x
    winner read 1.4x under policy 24 while earlier rows still listed 1.7x to 2.1x). The measured number stays in
    ``measured_speedup`` and the retained attempt is untouched; settlement and pay never read this.
    """
    own = estimates.get(row.get("reservation_id"))
    if own is not None:
        for part in (row, row.get("result"), row.get("settlement")):
            measured = [part[name] for name in _SPEEDUPS if part.get(name)] if type(part) is dict else []
            if measured:
                part.update({name: own for name in _SPEEDUPS if part.get(name)},
                            measured_speedup=measured[0], scale_estimate=True)
                if part.get("improvement_pct") is not None:
                    part["improvement_pct"] = (own - 1) * 100
    for pay in (row, row.get("reward"), row.get("settlement")):
        if type(pay) is not dict or not pay.get("previous_best_speedup"):
            continue
        previous = estimates.get(pay.get("previous_best_reservation_id"))
        if previous is not None:
            pay["previous_best_speedup"] = previous
        if (own is not None and pay.get("relative_improvement_pct") is not None
                and (previous is not None or pay.get("previous_best_reservation_id") is None)):
            pay["relative_improvement_pct"] = (own / pay["previous_best_speedup"] - 1) * 100


def qualify_response(payload, source):
    """Keep source-qualified links through detail, recovery and delayed downloads."""
    if isinstance(payload, list):
        return [qualify_response(item, source) for item in payload]
    if not isinstance(payload, dict):
        if isinstance(payload, str) and payload.startswith("/api/submissions/"):
            return payload + ("&" if "?" in payload else "?") + urlencode({"arena": source.key})
        return payload
    result = {key: qualify_response(item, source) for key, item in payload.items()}
    if source.scale_estimates:
        _show_on_current_scale(result, source.scale_estimates["speedups"])
    if "reservation_id" in result:
        result["source"] = source.key
    if not source.weights_included:
        if "weight_share" in result:
            result["weight_share"] = None
        if "reward_claim_status" in result:
            result["reward_claim_status"] = "weights_off"
        if "note" in result:
            result["note"] = "Weights off / not yet in served vector."
    return result


def _producer_config(config_path, pidfile, *, proc_root=Path("/proc")):
    """Follow the running producer across restarts instead of retaining an old config."""
    if pidfile is None:
        return config_path
    try:
        pid = Path(pidfile).read_text().strip()
        if not pid.isascii() or not pid.isdigit() or int(pid) <= 0:
            return None
        args = (proc_root / pid / "cmdline").read_bytes().decode().split("\0")
        if args.count("--config") != 1:
            return None
        path = Path(args[args.index("--config") + 1])
        return path if path.is_absolute() else None
    except (OSError, UnicodeError, IndexError):
        return None


def _arena_targets(producer_path, sources, block):
    """Read the current target settings, independent of offers and earned rewards."""
    from goldsplit.economics import _allocate_pool

    if producer_path is None:
        return {}
    try:
        producer = json.loads(Path(producer_path).read_text())
        stage = json.loads(Path(producer["weights_stage_config"]).read_text())
        if "ingot" in stage:
            # A private two-competition plan is not a public target. Only an
            # actual served offer can attribute a submission to this plane.
            return {}
        if "arena_allocation_path" not in stage:
            dispatcher = json.loads(Path(producer["screen_dispatcher_config"]).read_text())
            primary = [key for key, source in sources.items()
                       if source.values["DB_PATH"].resolve() == Path(dispatcher["intake_db"]).resolve()]
            return {key: 1_000_000 if key == primary[0] else 0 for key in sources} if len(primary) == 1 else {}
        allocation = json.loads(Path(stage["arena_allocation_path"]).read_text())
        history = allocation["history"]
        if type(block) is not int or type(history) is not list or not history:
            return {}
        starts = [row["from_block"] for row in history]
        if (any(type(start) is not int or start < 0 for start in starts)
                or starts != sorted(set(starts)) or starts[0] != 0):
            return {}
        weights = next(row["weights_ppm"] for row in reversed(history) if row["from_block"] <= block)
        if (type(weights) is not dict
                or any(type(v) is not int or v < 0 for v in weights.values())):
            return {}
        if set(weights) != set(sources):
            configured = allocation["sources"]
            if set(weights) != set(configured):
                return {}
            mapped = dict.fromkeys(sources, 0)
            for key, path in configured.items():
                database = Path(json.loads(Path(path).read_text())["intake_db"]).resolve()
                matches = [name for name, source in sources.items()
                           if source.values["DB_PATH"].resolve() == database]
                if len(matches) != 1:
                    return {}
                mapped[matches[0]] += weights[key]
            weights = mapped
        normalized = _allocate_pool(weights, 1_000_000) if sum(weights.values()) > 1_000_000 else weights
        return {key: normalized.get(key, 0) for key in sources}
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        return {}


class DashboardJSON(JSONResponse):
    """Qualify a source response before serialization, avoiding a full JSON round-trip."""

    def render(self, content):
        """Attach the plane before encoding the response body."""
        source = selected.get()
        if source and isinstance(content, dict):
            content = {**qualify_response(content, source), "arena": source.public()}
        return super().render(content)


@contextmanager
def reading():
    """Share one process table and one cache connection per source between all reads inside."""
    token, opened = _process_tables.set({}), {}
    current = readers.set(opened)
    try:
        yield
    finally:
        readers.reset(current)
        for connection in opened.values():
            connection.close()
        _process_tables.reset(token)


def install_sources(app, api):
    """Bind existing routes to per-request sources and expose all-plane health."""
    path = os.environ.get("GOLDSPLIT_DASH_SOURCES")
    default, sources = load_sources(path, api["NETWORK"], api["NETUID"], api["ENRICH"]) if path else (None, {})
    app.state.dashboard_sources = sources
    app.state.dashboard_default = default
    settings = json.loads(Path(path).read_text()) if path else {}
    app.state.dashboard_weight_producer_config = settings.get("weight_producer_config")
    app.state.dashboard_weight_producer_pidfile = settings.get("weight_producer_pidfile")

    @app.middleware("http")
    async def request_reads(request, call_next):
        with reading():
            return await call_next(request)

    @app.get("/{arena}", include_in_schema=False)
    def arena_page(arena: str, request: Request):
        """Serve competition links using the slugs advertised by the API."""
        if not any(source.public()["slug"] == arena
                   for source in app.state.dashboard_sources.values()):
            raise HTTPException(404, "Unknown arena")
        return api["index"](request)

    @app.get("/api/arenas")
    def arenas():
        """Every configured arena plane with its health and target weight."""
        items = []
        for source in app.state.dashboard_sources.values():
            token = selected.set(source)
            try:
                items.append({**source.public(), "health": api["health"]()})
            finally:
                selected.reset(token)
        blocks = [row["health"].get("intake_finalized", {}).get("block") for row in items]
        block = max((n for n in blocks if type(n) is int), default=None)
        producer = _producer_config(app.state.dashboard_weight_producer_config, app.state.dashboard_weight_producer_pidfile)
        targets = _arena_targets(producer, app.state.dashboard_sources, block)
        for row in items:
            row["target_weight_ppm"] = targets.get(row["key"])
        return {"default": app.state.dashboard_default, "items": items}

    @app.get("/api/arena-events")
    def arena_events():
        items, unavailable = [], []
        for source in app.state.dashboard_sources.values():
            token = selected.set(source)
            try:
                items.extend({**row, "source": source.key} for row in api["events"](limit=200)["items"])
            except sqlite3.Error:
                unavailable.append(source.key)
            finally:
                selected.reset(token)
        items.sort(key=lambda row: ((row.get("when") or {}).get("block", 0), row["source"], row["sequence"]), reverse=True)
        return {"items": items[:200], "unavailable_sources": unavailable}

    @app.middleware("http")
    async def source_request(request, call_next):
        sources = app.state.dashboard_sources
        global_route = request.url.path in {"/api/weights", "/api/arenas", "/api/arena-events", "/api/bundle-encryption-key"}
        page_source = next((s for s in sources.values() if request.url.path == "/" + s.public()["slug"]), None)
        page = request.url.path == "/" or page_source is not None
        if not (request.url.path.startswith("/api/") or page) or global_route:
            return await call_next(request)
        key = page_source.key if page_source else request.query_params.get("arena", app.state.dashboard_default)
        key = next((source.key for source in sources.values() if source.public()["slug"] == key), key)
        if (sources or key is not None) and key not in sources:
            return JSONResponse({"detail": "Unknown arena"}, status_code=404)
        token = selected.set(sources.get(key))
        try:
            response = await call_next(request)
            if (selected.get() and response.status_code >= 400
                    and response.headers.get("content-type", "").startswith("application/json")):
                headers = {k: v for k, v in response.headers.items() if k.lower() != "content-length"}
                content = json.loads(b"".join([chunk async for chunk in response.body_iterator]))
                return DashboardJSON(content, status_code=response.status_code, headers=headers)
            if response.status_code == 200 and request.url.path in {
                    "/api/overview", "/api/submissions", "/api/winners", "/api/miners", "/api/events"}:
                body = b"".join([chunk async for chunk in response.body_iterator])
                tag = 'W/"' + hashlib.sha256(body).hexdigest() + '"'
                headers = {"ETag": tag, "Cache-Control": "private, no-cache"}
                if request.headers.get("if-none-match") == tag:
                    return Response(status_code=304, headers=headers)
                return Response(body, media_type="application/json", headers=headers)
            return response
        finally:
            selected.reset(token)
