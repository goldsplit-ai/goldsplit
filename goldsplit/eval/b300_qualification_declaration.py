"""Qualification authority declaration for the commissioned B300 service.

The deployment module owns the sealed files and OCI configuration factory.
This module owns only the optional qualification block's validation and the
path-free identities derived from those already-sealed inputs.  It deliberately
does not grant a qualification capability or select a target, model, lane, or
reservation.
"""

from __future__ import annotations

from collections.abc import Callable

from goldsplit._strict import require_digest
from goldsplit.eval.b300_arena_provider import (
    B300DeclaredQualificationAuthorities,
    B300QualificationLanePolicy,
    b300_executor_policy_digest,
)
from goldsplit.eval.b300_registered_qualification_inputs import (
    B300RegisteredQualificationError,
)
from goldsplit.eval.b300_sealed_qualification_commission import (
    declared_qualification_deadline_digest,
    declared_qualification_entropy_digest,
    predicted_qualification_builder_digest,
    predicted_qualification_policy_digest,
    sealed_qualification_commission,
)
from goldsplit.eval.oci_backend import OCIBackendConfig
from goldsplit.target_catalog import TargetCatalog


QUALIFICATION_EXECUTOR_ID = "b300-qualification-lane"


class B300QualificationDeclarationError(RuntimeError):
    """The optional sealed qualification block is invalid or inconsistent."""


def derive_b300_qualification_declaration(
    *,
    authority: dict[str, object],
    prompt_identity: dict[str, str],
    catalog: TargetCatalog,
    registered_target_ids: tuple[str, ...],
    lane: B300QualificationLanePolicy,
    backend_config_factory: Callable[[str], OCIBackendConfig],
) -> tuple[B300DeclaredQualificationAuthorities, dict[str, object]]:
    """Derive the path-free qualification declaration and sealed block.

    The backend factory is invoked only after the optional commission block has
    passed validation and digest prediction.  This preserves the deployment's
    fail-closed ordering while keeping path construction in its owning module.
    """

    qualification_builder_digest = require_digest(
        authority.get("qualification_builder_digest"),
        field="qualification builder digest",
        error=B300QualificationDeclarationError,
    )
    raw_commission = authority.get("qualification")
    if raw_commission is None:
        raise B300QualificationDeclarationError(
            "sealed authority is missing its qualification commission block"
        )
    try:
        qualification_commission = sealed_qualification_commission(
            raw_commission
        )
        predicted_builder = predicted_qualification_builder_digest(
            catalog,
            registered_target_ids=registered_target_ids,
            builder_source_digest=qualification_commission[
                "builder_source_digest"
            ],
            selection_store_digest=qualification_commission[
                "selection_store_digest"
            ],
        )
        qualification_policy_digest = predicted_qualification_policy_digest(
            catalog,
            registered_target_ids=registered_target_ids,
            builder_source_digest=qualification_commission[
                "builder_source_digest"
            ],
            selection_store_digest=qualification_commission[
                "selection_store_digest"
            ],
            selection_policy_digest=prompt_identity["selection_policy_digest"],
        )
    except B300RegisteredQualificationError as exc:
        raise B300QualificationDeclarationError(
            f"sealed qualification commission is invalid: {exc}"
        ) from None
    if qualification_builder_digest != predicted_builder:
        raise B300QualificationDeclarationError(
            "sealed qualification builder digest differs from the tracked"
            " construction identity"
        )

    lane_config = backend_config_factory(QUALIFICATION_EXECUTOR_ID)
    declared = B300DeclaredQualificationAuthorities(
        qualification_policy_digest=qualification_policy_digest,
        qualification_builder_digest=qualification_builder_digest,
        executor_policy_digest=b300_executor_policy_digest(lane_config),
        lane=lane,
        entropy_provider_digest=declared_qualification_entropy_digest(
            prompt_identity["selection_policy_digest"]
        ),
        deadline_policy_digest=declared_qualification_deadline_digest(),
    )
    return declared, qualification_commission


__all__ = [
    "B300QualificationDeclarationError",
    "QUALIFICATION_EXECUTOR_ID",
    "derive_b300_qualification_declaration",
]
