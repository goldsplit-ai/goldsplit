"""Combine Ingot's paid kings with Goldsplit credits before the one offer is sealed."""

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

SCHEMA = "goldsplit.ingot-allocation.v1"


def _read_kings():
    """Run inside the deployed Ingot virtualenv so its rules and private settings stay there."""
    sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
    from common import db, reign
    from common.config import chain_spec, settings

    request = json.load(sys.stdin)
    spec = chain_spec()
    if settings().netuid != request["netuid"]:
        raise ValueError("Ingot and Goldsplit netuids differ")
    members = dict(request["members"])
    if members.get(reign.BURN_UID) != request["burn_hotkey"]:
        raise ValueError("Ingot burn UID differs from configured recipient")
    with db.connect() as conn:
        conn.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        conn.execute("SET LOCAL statement_timeout='5s'")
        now = conn.execute("SELECT now() AS now").fetchone()["now"]
        rows = db.paid_kings(conn, spec)
        kings = [reign.King(r["uid"], r["hotkey"], r["crowned_at"],
                            spec.paid_share(r["family"], r["quant"])) for r in rows]
        weights = reign.weights(kings, now, members)
        conn.execute("ROLLBACK")
    json.dump({
        "as_of": now.isoformat(),
        "kings": [{"id": r["id"], "family": r["family"], "quant": r["quant"],
                   "uid": k.uid, "hotkey": k.hotkey, "share": str(k.share),
                   "expires": reign.ends_at(k.crowned_at).isoformat()} for r, k in zip(rows, kings)],
        "weights": {members[uid]: str(value) for uid, value in weights.items()},
    }, sys.stdout)


def read_kings(config, context, netuid, burn_hotkey):
    """Give the deployed selector the producer's exact UID map, with no wallet or chain client."""
    root = Path(config["checkout"])
    rules = Path(config["rules"])
    for name in ("chain.toml", "src/common/__init__.py", "src/common/db.py", "src/common/reign.py",
                 "src/common/states.py", "src/common/config.py"):
        if (rules / name).read_bytes() != (root / name).read_bytes():
            raise RuntimeError(f"Ingot deployment changed at {name}. Refresh the read-only selector.")
    request = {"netuid": netuid, "burn_hotkey": burn_hotkey,
               "members": [[m.uid, m.hotkey] for m in context.metagraph_members]}
    process = subprocess.run(
        [root / ".venv/bin/python", "-I", "-B", Path(__file__).resolve(), rules],
        cwd=root, input=json.dumps(request), capture_output=True, text=True, timeout=15,
        env={k: os.environ[k] for k in ("HOME", "PATH", "LANG") if k in os.environ},
    )
    if process.returncode:
        # A settings validation traceback can contain the database URL or other credentials.
        raise RuntimeError(f"Ingot read-only king query failed (exit {process.returncode})")
    return json.loads(process.stdout)


def joint_offer(store, base, context, ingot, *, claims=(), credits=(), reservation_ids=None):
    """Allocate the two shares separately, then add overlapping hotkeys and attribute actual ppm."""
    from goldsplit.chain.intake import IntakeError
    from goldsplit.chain.weights import WEIGHT_PARTS
    from goldsplit.economics import _allocate_pool
    from goldsplit.eval.evidence_store import (
        prepare_evidence_root, publish_canonical_json_evidence, reopen_evidence,
    )
    from goldsplit.stack_identity import canonical_digest

    if (base.netuid != store.scope.netuid or base.chain_scope_digest != store.scope.digest
            or base.metagraph_digest != context.metagraph_digest or base.effective_block != context.current_block):
        raise IntakeError("joint offer sources differ in scope or membership")
    ratios = {key: Decimal(v) for key, v in ingot["weights"].items()}
    if (not ratios.keys() <= context.eligible_hotkeys or any(not v.is_finite() or v < 0 for v in ratios.values())
            or abs(sum(ratios.values()) - 1) > Decimal("1e-9")):
        raise IntakeError("Ingot reward row is not a complete registered distribution")
    by_recipient = defaultdict(dict)
    for row in credits:
        key = (row.hotkey if row.hotkey in context.eligible_hotkeys and row.hotkey != context.validator_hotkey
               else ingot["burn_hotkey"])
        if row.credit:
            by_recipient[key][row.claim_digest] = row.credit
    schedule = {key: ingot[key] for key in ("activation_block", "burn_hotkey", "goldsplit_ppm")}
    policy = canonical_digest("goldsplit.ingot-policy.v1", schedule)
    state = store._db.execute("SELECT value FROM metadata WHERE key='ingot_allocation'").fetchone()
    prior = json.loads(state["value"]) if state else None
    if prior and (prior["policy"] != policy or prior["block"] > context.current_block):
        raise IntakeError("Ingot split changed or block regressed after activation")
    first = prior["block"] if prior else None
    payable = set(by_recipient) - {ingot["burn_hotkey"]}
    if first is None and payable and context.current_block >= schedule["activation_block"]:
        first = context.current_block
        store._db.execute("INSERT INTO metadata(key,value) VALUES('ingot_allocation',?)",
                          (json.dumps({"policy": policy, "block": first}),))
    pool = schedule["goldsplit_ppm"] if first is not None else 0
    quant = _allocate_pool({k: int(v * 10**12) for k, v in ratios.items()}, WEIGHT_PARTS - pool)
    amounts = Counter(quant)
    submission = dict.fromkeys((reservation_ids or {}).values(), 0)
    paid = set()
    if pool and by_recipient:
        shares = _allocate_pool({key: sum(v.values()) for key, v in by_recipient.items()}, pool)
        for key, ppm in shares.items():
            amounts[key] += ppm
            if key == ingot["burn_hotkey"]:
                continue
            for digest, value in _allocate_pool(by_recipient[key], ppm).items():
                submission[reservation_ids[digest]] = value
                if value:
                    paid.add(digest)
    elif pool:
        amounts[ingot["burn_hotkey"]] += pool
    weights = {k: v for k, v in sorted(amounts.items()) if v}
    report = {"schema": SCHEMA, "effective_block": context.current_block,
              "metagraph_digest": context.metagraph_digest, "allocation_digest": policy,
              "sources": {"ingot": ingot, "goldsplit": base.digest}, "first_split_block": first,
              "arena_weights_ppm": {"ingot": WEIGHT_PARTS - pool, "goldsplit": pool},
              "weights_ppm": weights, "ingot_weights_ppm": quant,
              "burned_ppm": quant.get(ingot["burn_hotkey"], 0) + pool - sum(submission.values()),
              "submission_weights_ppm": submission}
    root = prepare_evidence_root(store.path.parent / "weight-allocation-evidence")
    ref = publish_canonical_json_evidence(root, report, domain="weights.arena-allocation", schema=report["schema"])
    reopen_evidence(root, ref)
    return replace(base, weights_ppm=tuple(weights.items()), allocation_evidence=ref,
                   rewarded_evidence_digests=tuple(sorted({c.retained_evidence_digest for c in claims
                                                           if c.digest in paid})),
                   evidence_digests=tuple(sorted({*base.evidence_digests, ref.sha256})),
                   policy_digest=canonical_digest("goldsplit.joint-policy.v1", [base.policy_digest, policy]))


if __name__ == "__main__":
    _read_kings()
