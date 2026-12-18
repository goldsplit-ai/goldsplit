"""Exercise miner admission through the scheduler and its actual completion receipts."""

from types import SimpleNamespace

import pytest

from goldsplit import receipts
from goldsplit.integrations import sglang_engine
from goldsplit.integrations.vllm_scheduler import make_goldsplit_scheduler_class
from goldsplit.registry import Eligibility, KernelImpl, KernelRegistry


def _scheduler(monkeypatch, tmp_path, plan):
    class Scheduler:
        def __init__(self):
            self.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
            self.max_num_active_reqs, self.max_num_scheduled_tokens = 160, 4096
            self.running = [SimpleNamespace(num_prompt_tokens=n, num_computed_tokens=80, max_tokens=123)
                            for n in (90, 10)]
            self.waiting = []

        def schedule(self, fail=False):
            if fail:
                raise RuntimeError("stock failed")
            return (self.max_num_active_reqs, self.max_num_scheduled_tokens,
                    self.scheduler_config.long_prefill_token_threshold, self.running[0].num_prompt_tokens)

    reg = KernelRegistry()
    reg.register(KernelImpl("batch_policy", "b", plan, eligibility=Eligibility()))
    reg.enable()
    monkeypatch.setenv("GOLDSPLIT_SEAM_RECEIPT_DIR", str(tmp_path))
    monkeypatch.setenv("GOLDSPLIT_ENGINE_BACKEND", "vllm")
    sglang_engine.install(reg)
    monkeypatch.setattr(receipts, "_CALLS", {})
    monkeypatch.setattr("goldsplit.integrations.vllm_plugin._load_bundle_for_role", lambda role: role == "scheduler")
    monkeypatch.setattr("goldsplit.registry.REGISTRY", reg)
    return make_goldsplit_scheduler_class(Scheduler)()


def test_sglang_refuses_vllm_policy(monkeypatch, tmp_path):
    _scheduler(monkeypatch, tmp_path, lambda view: {})
    monkeypatch.delenv("GOLDSPLIT_ENGINE_BACKEND")
    from goldsplit.registry import REGISTRY
    with pytest.raises(TypeError, match="SGLang engine objects"):
        sglang_engine.install(REGISTRY)


def test_schedule_uses_only_current_work_and_restores_caps(monkeypatch, tmp_path):
    def plan(view):
        assert view == {"running": ((90, 80), (10, 80)), "waiting": (), "max_active": 160, "tokens": 4096, "chunk": 0}
        return {"tokens": 2048, "order": [1, 0], "chunk": 256, "max_active": 96}

    scheduler = _scheduler(monkeypatch, tmp_path, plan)
    config = scheduler.scheduler_config
    assert scheduler.schedule() == (96, 2048, 256, 10)
    assert receipts.collect(tmp_path, "completed")[0]["slot"] == "batch_policy"
    assert (scheduler.max_num_active_reqs, scheduler.max_num_scheduled_tokens) == (160, 4096)
    assert scheduler.scheduler_config is config and config.long_prefill_token_threshold == 0


@pytest.mark.parametrize("plan", [{"tokens": 4097}, {"chunk": 0}, {"max_active": True},
                                  {"order": [0, 0]}, {"order": [0]}, {"temperature": 0}])
def test_invalid_policy_fails_before_scheduling(monkeypatch, tmp_path, plan):
    scheduler = _scheduler(monkeypatch, tmp_path, lambda view: plan)
    with pytest.raises(ValueError):
        scheduler.schedule()
    assert receipts.collect(tmp_path, "failed")[0]["slot"] == "batch_policy"
    assert not receipts.collect(tmp_path, "completed")


def test_exception_restores_caps_without_credit(monkeypatch, tmp_path):
    scheduler = _scheduler(monkeypatch, tmp_path, lambda view: {"chunk": 512, "tokens": 1024})
    with pytest.raises(RuntimeError, match="stock failed"):
        scheduler.schedule(fail=True)
    assert scheduler.max_num_scheduled_tokens == 4096 and scheduler.scheduler_config.long_prefill_token_threshold == 0
    assert not receipts.collect(tmp_path, "completed")
