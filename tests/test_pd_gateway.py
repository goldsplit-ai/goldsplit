"""The routing endpoint receives generation work and the validator keeps its token boundaries."""

import json
from pathlib import Path

import pytest

from goldsplit.eval.pd_engine import _GatewayEngine


def test_sealed_route_uses_the_commissioned_image_adapter(tmp_path):
    from goldsplit.engine_tree import MaterializedEngineTree
    from goldsplit.eval.oci_backend import CONTAINER_ENGINE_WORKER_POLICY, OCIBackendError
    from goldsplit.eval.oci_engine_options import ENGINE_KWARG_KINDS, _validate_options
    from goldsplit.eval.oci_worker_policy import worker_policy_files

    role = {"routing_policy": "power_of_two"}
    pair = {"pd_prefill": role, "pd_decode": {"engine_kwargs": {"tp_size": 2}},
            "disaggregation_transfer_backend": "mooncake"}
    config = _validate_options(pair, ENGINE_KWARG_KINDS, label="engine", error=ValueError)
    assert config["pd_prefill"] == role
    with pytest.raises(ValueError, match="prefill routing policy"):
        _validate_options({"pd_decode": role}, ENGINE_KWARG_KINDS, label="engine", error=ValueError)
    tree = MaterializedEngineTree(tmp_path, "", "", (), None)
    args = tree, tmp_path, CONTAINER_ENGINE_WORKER_POLICY, OCIBackendError
    plain, routed = worker_policy_files(*args), worker_policy_files(*args, native_router=True)
    modules = {Path(m.split(",dst=")[1].split(",")[0]).name for m in set(routed[0]) - set(plain[0])}
    assert modules == {"pd_engine.py", "oci_engine_options.py"}


def test_sessions_spread_over_every_dp_rank_in_either_spelling():
    from goldsplit.eval import pd_engine

    # Read under the wrong name, the count is 1 and every session lands on one rank without an error.
    for name in ("dp_size", "attn_dp_size"):
        pair = {name: 4, "pd_prefill": {"servers": 2}, "pd_decode": {}}
        assert pd_engine.routes({name: 4}) == 4 and pd_engine.routes(pair) == 8
        assert pd_engine.routes({**pair, "pd_prefill": {"engine_kwargs": {name: 2}}}) == 2


def test_router_owns_placement_and_every_worker_flushes():
    web = pytest.importorskip("aiohttp.web")
    pytest.importorskip("orjson")
    client = _GatewayEngine("", [])
    received, flushed = [], []

    async def generate(request):
        body = await request.json()
        received.append(body)
        if not body["stream"]:
            return web.json_response({"text": body["text"]})
        response = web.StreamResponse()
        await response.prepare(request)
        for token in body["input_ids"]:
            event = json.dumps({"output_ids": [token]}).encode()
            await response.write(b"data: " + event[:6])
            await response.write(event[6:] + b"\n\n")
        if body["input_ids"] != [0]:
            await response.write(b"data: [DONE]\n\n")
        return response

    async def flush(request):
        flushed.append(request.match_info["worker"])
        return web.Response()

    async def exercise():
        app = web.Application()
        app.router.add_post("/generate", generate)
        app.router.add_post("/{worker}/flush_cache", flush)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            client.url = f"http://127.0.0.1:{runner.addresses[0][1]}"
            client.workers = [client.url + "/" + name for name in ("p0", "p1", "d0")]
            settings = {"sampling_params": {"max_new_tokens": 2}, "routed_dp_rank": 5}
            assert await client.async_generate(prompt=["x", "y"], **settings) == [{"text": "x"}, {"text": "y"}]
            rows = [r async for r in await client.async_generate(input_ids=[[1, 2], [3]],
                                                                  stream=True, **settings)]
            assert sorted((r["index"], r["output_ids"]) for r in rows) == [(0, [1]), (0, [2]), (1, [3])]
            with pytest.raises(RuntimeError, match="before .*DONE"):
                async for _ in await client.async_generate(input_ids=[[0]], stream=True, **settings):
                    pass
            assert (await client.flush_cache()).success and sorted(flushed) == ["d0", "p0", "p1"]
            assert all("routed_dp_rank" not in r and r["sampling_params"] == settings["sampling_params"]
                       for r in received)
        finally:
            await runner.cleanup()

    try:
        client.loop.run_until_complete(exercise())
    finally:
        client.shutdown()


def test_gateway_pins_prefills_with_their_own_attention_ranks(monkeypatch):
    import sys
    from types import SimpleNamespace

    from goldsplit import seam
    from goldsplit.eval import engine_worker as worker, pd_engine

    pair = dict(tp_size=4, attn_dp_size=4, disaggregation_transfer_backend="mooncake", pd_decode={},
                pd_prefill=dict(routing_policy="power_of_two", engine_kwargs=dict(attn_dp_size=2)))
    for key in ("GOLDSPLIT_EXTERNAL_NO_EGRESS", "GOLDSPLIT_ENGINE_WORKER"):
        monkeypatch.setenv(key, "1")
    for check in ("_loopback_is_up", "_network_namespace_is_loopback_only",
                  "_egress_is_blocked", "_process_sandbox_is_hardened"):
        monkeypatch.setattr(worker, check, lambda: True)
    monkeypatch.setattr(seam, "mark_driver", lambda: None)
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", SimpleNamespace(kill_process_tree=lambda *a, **kw: None))
    monkeypatch.setattr(worker, "engine_kwargs", lambda *a, **kw: pair.copy())
    monkeypatch.setattr(worker, "_process_tree", lambda pid: [pid])
    monkeypatch.setattr(worker, "_bind_engine_boot", lambda *a: None)
    monkeypatch.setattr(pd_engine, "_free_port", lambda: 9000)
    monkeypatch.setattr(pd_engine, "start_prefill", lambda *a: SimpleNamespace(pid=7, poll=lambda: 0))
    monkeypatch.setattr(pd_engine, "_gateway", lambda *a: (SimpleNamespace(shutdown=lambda: None), 9))
    roster = []
    monkeypatch.setattr(worker, "_pin_engine_processes", lambda *a, **kw: roster.extend(kw["engines"]))
    with worker.isolated_engine_session(SimpleNamespace(), bundle_path="", active=False):
        assert roster == [(7, 0, 4, 2), (9, 4, 4, 4)]
