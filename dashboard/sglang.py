"""Read locally retained SGLang build labels for the commissioned image."""

import json
import logging

LOG = logging.getLogger(__name__)


def sglang_build(runtime: str, source) -> dict:
    """Resolve only the submission's runtime, never relabel history after a cutover."""
    if not runtime or source is None:
        return {}
    try:
        registration = json.loads(source.values["REGISTRATION_PATH"].read_text())
        if registration["worker_readiness"]["runtime_digest"] != runtime:
            return {}
        stage = source.values["STAGE_ROOT"]
        for path in (stage / "ready-receipt.json", *stage.glob("*/ready-receipt.json")):
            if not path.is_file():
                continue
            ready = json.loads(path.read_text())
            if ready["receipt_digest"] != registration["ready_receipt_digest"]:
                continue
            overlay_path = path.with_name("sglang-build.json")
            if overlay_path.is_file():
                overlay = json.loads(overlay_path.read_text())
                if overlay["worker_image"] != ready["worker_image"] or overlay["runtime_digest"] != runtime:
                    raise ValueError("SGLang overlay metadata differs from the commissioned runtime")
                return {"commit": overlay["commit"], "version": overlay["version"]}
            return {}
        LOG.warning("No matching READY receipt for SGLang metadata in %s", stage)
    except (OSError, ValueError, KeyError) as exc:
        LOG.warning("Cannot resolve SGLang runtime %s: %s", runtime, exc)
    return {}
