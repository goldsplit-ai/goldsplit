"""Standalone eval-side weight-offer producer.

Offer production runs independently of the evaluation supervisor so an
evaluation pause never stalls re-minting of weight offers. This service never
signs chain extrinsics: it projects from the intake store and HTTP-pushes to
``serve-weights``; ``follow-weights`` owns every chain write.

The intake store is an exclusive single-writer authority. The producer holds it
only to build the projection -- the metagraph read and the HTTP push happen
outside that window -- so it coexists with a live intake controller. A lock
collision uses the last durable reward checkpoint to recompute at the live
head. Before the first checkpoint, it is a skipped pass, not a failure.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

from goldsplit.chain import sealed_config

CONFIG_SCHEMA = "goldsplit-weight-offer-service-config-v1"
CONFIG_DOMAIN = "goldsplit.chain.weight-offer-service-config.v1"
WEIGHTS_CONFIG_SCHEMA = "goldsplit-standing-weights-config-v2"
WEIGHTS_CONFIG_DOMAIN = "goldsplit.chain.standing-weights-config.v1"
_CONFIG_FIELDS = frozenset(
    {
        "max_consecutive_failures",
        "poll_ms",
        "restart_initial_backoff_ms",
        "restart_max_backoff_ms",
        "schema",
        "screen_dispatcher_config",
        "weights_stage_config",
    }
)
_WEIGHTS_CONFIG_FIELDS = frozenset(
    {
        "attribution_hotkey",
        "burn_hotkey",
        "confirmation_journal",
        "fallback_endpoint",
        "half_life_blocks",
        "network",
        "push_credentials",
        "push_url",
        "refresh_blocks",
        "schema",
    }
)


class WeightOfferServiceError(RuntimeError):
    """Offer-service authority or composition failed closed."""


class WeightOfferBusyError(WeightOfferServiceError):
    """The intake controller owns the database for this tick."""


_absolute_path = partial(sealed_config.absolute_path, error=WeightOfferServiceError)
_authority_file = partial(sealed_config.authority_file, error=WeightOfferServiceError)
_positive_int = partial(sealed_config.positive_int, error=WeightOfferServiceError)


def _closed_config(value: object, fields: frozenset[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != fields:
        raise WeightOfferServiceError(f"{label} fields are not closed")
    return value


@dataclass(frozen=True)
class WeightsStageConfig:
    """Sealed eval-side weight-offer push; never a chain signer."""

    network: str
    fallback_endpoint: str
    push_url: str
    push_credentials: Path
    attribution_hotkey: str
    half_life_blocks: int
    refresh_blocks: int
    # All-uncrowned fallback target; empty disables fallback and refuses.
    burn_hotkey: str
    confirmation_journal: Path | None = None
    arena_allocation_path: Path | None = None
    reward_checkpoint_path: Path | None = None
    ingot: dict | None = None


@dataclass(frozen=True)
class WeightPushResult:
    """What one accepted offer push reports back to the offer producer."""

    projection_digest: str
    status: str


@dataclass(frozen=True)
class WeightOfferServiceConfig:
    """Closed weight-offer-producer composition authority."""

    raw: dict[str, Any]
    screen_dispatcher_config: Path
    weights_stage_config: Path
    weights_stage: WeightsStageConfig
    poll_s: float
    restart_initial_backoff_s: float
    restart_max_backoff_s: float
    max_consecutive_failures: int

    @property
    def digest(self) -> str:
        from goldsplit.stack_identity import canonical_digest

        return canonical_digest(CONFIG_DOMAIN, self.raw)


def load_weights_config(path: str | os.PathLike[str]) -> WeightsStageConfig:
    """Strictly reopen the eval-side weight-offer authority file."""

    from goldsplit.chain.remote_worker_spool import load_json

    config_path = _absolute_path(os.fspath(path), "weights_stage_config")
    _authority_file(config_path, "weights stage config")
    try:
        raw = load_json(config_path)
    except Exception as exc:
        raise WeightOfferServiceError(
            f"weights stage config cannot reopen: {exc}"
        ) from None
    fields = _WEIGHTS_CONFIG_FIELDS
    if isinstance(raw, dict):
        fields |= {"arena_allocation_path", "ingot"} & raw.keys()
    row = _closed_config(raw, fields, "weights stage config")
    if row["schema"] != WEIGHTS_CONFIG_SCHEMA:
        raise WeightOfferServiceError("weights stage config schema is unsupported")

    network = row["network"]
    fallback_endpoint = row["fallback_endpoint"]
    push_url = row["push_url"]
    attribution = row["attribution_hotkey"]
    if type(network) is not str or not network.startswith("wss://"):
        raise WeightOfferServiceError("weights network must be an explicit wss:// URL")
    if type(fallback_endpoint) is not str:
        raise WeightOfferServiceError("weights fallback_endpoint is malformed")
    if fallback_endpoint and not fallback_endpoint.startswith("wss://"):
        raise WeightOfferServiceError(
            "weights fallback_endpoint must be empty or an explicit wss:// URL"
        )
    if type(push_url) is not str or not push_url.startswith(("http://", "https://")):
        raise WeightOfferServiceError("weights push_url must be http(s)")
    if (
        type(attribution) is not str
        or not attribution
        or attribution.strip() != attribution
        or len(attribution) > 256
    ):
        raise WeightOfferServiceError("weights attribution_hotkey is malformed")
    burn_hotkey = row["burn_hotkey"]
    if type(burn_hotkey) is not str or burn_hotkey.strip() != burn_hotkey or len(burn_hotkey) > 256:
        raise WeightOfferServiceError("weights burn_hotkey is malformed")
    credentials_path = _absolute_path(row["push_credentials"], "weights push_credentials")
    _authority_file(credentials_path, "weights push credentials", secret=True)
    journal = _absolute_path(row["confirmation_journal"], "confirmation_journal")
    _authority_file(journal, "weight confirmation journal", secret=True)
    allocation_path = None
    ingot = None
    if "ingot" in row:
        from goldsplit.chain.weights import WEIGHT_PARTS

        if not burn_hotkey or "arena_allocation_path" in row:
            raise WeightOfferServiceError("Ingot needs a burn hotkey and a single Goldsplit source")
        ingot = _closed_config(row["ingot"], {"checkout", "rules", "activation_block", "goldsplit_ppm"}, "Ingot")
        _absolute_path(ingot["checkout"], "Ingot checkout")
        rules = _absolute_path(ingot["rules"], "Ingot rules")
        _authority_file(rules / "chain.toml", "Ingot competition file")
        _positive_int(ingot["activation_block"], "Ingot split activation block")
        _positive_int(ingot["goldsplit_ppm"], "Goldsplit share", maximum=WEIGHT_PARTS - 1)
    if "arena_allocation_path" in row:
        from goldsplit.chain.arena_weight_projection import load_allocation

        allocation_path = _absolute_path(row["arena_allocation_path"], "arena_allocation_path")
        load_allocation(allocation_path)
    return WeightsStageConfig(
        network=network,
        fallback_endpoint=fallback_endpoint,
        push_url=push_url,
        push_credentials=credentials_path,
        attribution_hotkey=attribution,
        half_life_blocks=_positive_int(
            row["half_life_blocks"], "weights half_life_blocks", maximum=10_000_000
        ),
        refresh_blocks=_positive_int(
            row["refresh_blocks"], "weights refresh_blocks", maximum=86_400
        ),
        burn_hotkey=burn_hotkey,
        confirmation_journal=journal,
        arena_allocation_path=allocation_path,
        reward_checkpoint_path=config_path.with_suffix(".rewards.json"),
        ingot=ingot,
    )


def compose_weight_offer_push(
    stage: WeightsStageConfig,
    *,
    store_factory: Callable[[], Any],
    scope: Any,
) -> Callable[[], WeightPushResult | None]:
    """HTTP-push the current weight offer to serve-weights; never set_weights."""

    from goldsplit import chain
    from goldsplit.chain.intake import IntakeError, is_lock_collision
    from goldsplit.chain.reward_checkpoint import RewardCheckpoint, RewardSourceUnavailable
    from goldsplit.chain.weight_push_auth import resolve_push_credentials
    from goldsplit.chain.weight_share import (
        CurrentWeightOffer,
        WeightShareError,
        WeightShareRetryableError,
        push_current_weights,
    )
    from goldsplit.economics import (
        EmissionsPolicyManifest,
        GlobalRewardProjectionContext,
        MetagraphMember,
    )

    fallbacks = [stage.fallback_endpoint] if stage.fallback_endpoint else None
    subtensor = chain.connect(
        stage.network,
        fallback_endpoints=fallbacks,
        retry_forever=True,
    )
    credentials = resolve_push_credentials(str(stage.push_credentials), required=True)
    if credentials is None:
        raise WeightOfferServiceError("weights push credentials did not resolve")
    credential = credentials.active()[0]
    policy = EmissionsPolicyManifest(stage.half_life_blocks)
    last_push_block = 0
    # Leave room for polling, intake lock contention and HTTP delivery before
    # followers reach their freshness limit, even when the vector is unchanged.
    offer_refresh_blocks = max(1, stage.refresh_blocks // 2)
    netuid = int(scope.netuid)
    checkpoint = (
        None
        if stage.reward_checkpoint_path is None
        else RewardCheckpoint(
            stage.reward_checkpoint_path, policy=policy, scope=scope, stage=stage
        )
    )

    def project_live(context):
        from goldsplit.chain.arena_weight_projection import (
            build_static_projection,
            load_allocation,
            require_legacy_projection,
        )
        from goldsplit.chain.qualification_settlement import (
            build_weight_projection,
            reconcile_follower_reward_decay,
        )

        capture = None if checkpoint is None else checkpoint.capture
        ingot = None
        if stage.ingot is not None:
            from goldsplit.chain.ingot import read_kings

            ingot = read_kings(stage.ingot, context, netuid, stage.burn_hotkey)
            ingot.update(activation_block=stage.ingot["activation_block"], burn_hotkey=stage.burn_hotkey,
                         goldsplit_ppm=stage.ingot["goldsplit_ppm"])
        with store_factory() as store:
            if stage.arena_allocation_path is not None:
                return build_static_projection(
                    store,
                    allocation=load_allocation(stage.arena_allocation_path),
                    policy=policy,
                    context=context,
                    netuid=netuid,
                    confirmation_journal=stage.confirmation_journal,
                    capture=capture,
                )
            require_legacy_projection(store, context.current_block, joint=ingot is not None)
            if stage.confirmation_journal is not None:
                reconcile_follower_reward_decay(
                    store,
                    stage.confirmation_journal,
                    validator_hotkey=stage.attribution_hotkey,
                )
            standing = store.active_reward_claims()
            crowned = any(state.generation > 0 for state in store.evaluation_stacks())
            if ingot is not None:
                from goldsplit.chain.ingot import joint_offer

                with store._transaction():
                    if standing or crowned:
                        return build_weight_projection(
                            store, policy=policy, context=context, netuid=netuid, capture=capture, ingot=ingot
                        )
                    base = store.build_burn_weight_projection(
                        policy=policy, context=context, netuid=netuid, burn_hotkey=stage.burn_hotkey)
                    result = joint_offer(store, base, context, ingot)
                    if capture is not None:
                        capture(result)
                    return result
            if standing or crowned or not stage.burn_hotkey:
                if capture is None:
                    return store.build_weight_projection(
                        policy=policy, context=context, netuid=netuid
                    )
                return build_weight_projection(
                    store,
                    policy=policy,
                    context=context,
                    netuid=netuid,
                    capture=capture,
                )
            projection = store.build_burn_weight_projection(
                policy=policy,
                context=context,
                netuid=netuid,
                burn_hotkey=stage.burn_hotkey,
            )
            if capture is not None:
                capture(projection)
            return projection

    def publish() -> WeightPushResult | None:
        nonlocal last_push_block
        try:
            current_block, _ = chain.read_finalized_head(subtensor)
            if last_push_block and current_block - last_push_block < offer_refresh_blocks:
                return None
            metagraph = chain.fetch_metagraph(subtensor, netuid)
            context = GlobalRewardProjectionContext(
                scope.digest,
                stage.attribution_hotkey,
                metagraph.block,
                metagraph.block_hash.lower(),
                tuple(
                    MetagraphMember(uid, hotkey)
                    for uid, hotkey in zip(
                        metagraph.uids, metagraph.hotkeys, strict=True
                    )
                ),
            )
            if checkpoint is not None:
                checkpoint.pending = None
            try:
                projection = project_live(context)
            except (WeightOfferBusyError, IntakeError) as exc:
                if stage.ingot is not None:
                    # The Goldsplit checkpoint alone cannot price a new Ingot reign or expiry.
                    raise
                if (
                    not isinstance(exc, (WeightOfferBusyError, RewardSourceUnavailable))
                    and not is_lock_collision(exc)
                ):
                    raise
                if checkpoint is None or not checkpoint.path.is_file():
                    raise
                projection = checkpoint.project(context)
            else:
                if checkpoint is not None:
                    checkpoint.save()
            if checkpoint is not None:
                projection = checkpoint.select_offer(projection)
            offer = CurrentWeightOffer(projection)
            response = push_current_weights(
                stage.push_url,
                offer,
                credential=credential,
            )
        except WeightOfferServiceError:
            raise
        except (WeightShareRetryableError, WeightShareError) as exc:
            raise WeightOfferServiceError(f"weight offer push failed: {exc}") from None
        except Exception as exc:
            raise WeightOfferServiceError(
                f"weight offer push failed: {type(exc).__name__}: {exc}"
            ) from None
        last_push_block = int(current_block)
        status = response.get("status") if isinstance(response, dict) else None
        return WeightPushResult(
            projection_digest=projection.digest,
            status=status if isinstance(status, str) and status else "pushed",
        )

    return publish


def load_offer_service_config(path: str | Path) -> WeightOfferServiceConfig:
    """Strictly reopen one immutable weight-offer-service authority file."""

    from goldsplit.chain.remote_worker_spool import load_json

    config_path = _absolute_path(str(path), "config path")
    _authority_file(config_path, "weight offer service config")
    try:
        raw = load_json(config_path)
    except Exception as exc:
        raise WeightOfferServiceError(
            f"weight offer service config cannot reopen: {exc}"
        ) from None
    row = _closed_config(raw, _CONFIG_FIELDS, "weight offer service config")
    if row["schema"] != CONFIG_SCHEMA:
        raise WeightOfferServiceError(
            "weight offer service config schema is unsupported"
        )

    screen_path = _absolute_path(
        row["screen_dispatcher_config"], "screen_dispatcher_config"
    )
    _authority_file(screen_path, "screen dispatcher config")
    weights_path = _absolute_path(row["weights_stage_config"], "weights_stage_config")
    # load_weights_config re-checks the file shape and validates sealed push credentials.
    weights_stage = load_weights_config(weights_path)

    poll_ms = _positive_int(row["poll_ms"], "poll_ms", maximum=3_600_000)
    initial_ms = _positive_int(
        row["restart_initial_backoff_ms"],
        "restart_initial_backoff_ms",
        maximum=600_000,
    )
    max_ms = _positive_int(
        row["restart_max_backoff_ms"], "restart_max_backoff_ms", maximum=600_000
    )
    if initial_ms > max_ms:
        raise WeightOfferServiceError("restart initial backoff exceeds its maximum")
    failures = _positive_int(
        row["max_consecutive_failures"], "max_consecutive_failures", maximum=1_000
    )

    return WeightOfferServiceConfig(
        raw=dict(row),
        screen_dispatcher_config=screen_path,
        weights_stage_config=weights_path,
        weights_stage=weights_stage,
        poll_s=poll_ms / 1000.0,
        restart_initial_backoff_s=initial_ms / 1000.0,
        restart_max_backoff_s=max_ms / 1000.0,
        max_consecutive_failures=failures,
    )


def build_offer_publisher(
    config: WeightOfferServiceConfig,
    *,
    store_factory: Callable[..., Any] | None = None,
) -> Callable[[], WeightPushResult | None]:
    """Compose the eval-side weight-offer publisher against sealed authorities."""

    from goldsplit.chain.intake import FinalizedIntakeStore, IntakeError, is_lock_collision
    from goldsplit.chain.mainnet_screen_dispatcher import load_config

    if type(config) is not WeightOfferServiceConfig:
        raise WeightOfferServiceError("weight offer service config is not typed")

    screen_config = load_config(config.screen_dispatcher_config)
    resolved: Callable[..., Any] = (
        FinalizedIntakeStore if store_factory is None else store_factory
    )
    if not callable(resolved):
        raise WeightOfferServiceError("store_factory is not callable")

    def open_store() -> Any:
        try:
            if not screen_config.intake_db.is_file():
                from goldsplit.chain.reward_checkpoint import RewardSourceUnavailable

                raise RewardSourceUnavailable("reward intake database is unavailable")
            return resolved(
                screen_config.intake_db,
                screen_config.policy,
                scope=screen_config.scope,
            )
        except IntakeError as exc:
            if is_lock_collision(exc):
                raise WeightOfferBusyError(
                    "intake controller owns the database this tick"
                ) from None
            raise

    return compose_weight_offer_push(
        config.weights_stage,
        store_factory=open_store,
        scope=screen_config.scope,
    )


def run_forever(
    publish: Callable[[], Any],
    stop: threading.Event,
    *,
    poll_s: float,
    restart_initial_backoff_s: float = 1.0,
    restart_max_backoff_s: float = 60.0,
    max_consecutive_failures: int = 10,
    wait: Callable[[float], bool] | None = None,
    on_event: Callable[[str, str], None] | None = None,
) -> None:
    """Publish on a loop until stopped; a busy database is a skipped pass."""

    if not callable(publish) or not isinstance(stop, threading.Event):
        raise WeightOfferServiceError("run_forever authorities are not exactly typed")
    waiter = stop.wait if wait is None else wait
    report = (lambda _kind, _detail: None) if on_event is None else on_event
    failures = 0
    backoff = float(restart_initial_backoff_s)
    while not stop.is_set():
        try:
            result = publish()
        except WeightOfferBusyError as exc:
            # The controller holds the single-writer lock. Retrying on the
            # normal cadence is correct; counting it as a failure would trip
            # the circuit breaker during ordinary intake activity.
            report("busy", str(exc))
            if waiter(poll_s):
                return
            continue
        except Exception as exc:
            failures += 1
            report("failed", f"{type(exc).__name__}: {exc} ({failures} consecutive)")
            if failures >= max_consecutive_failures:
                raise
            if waiter(backoff):
                return
            backoff = min(backoff * 2.0, float(restart_max_backoff_s))
            continue
        failures = 0
        backoff = float(restart_initial_backoff_s)
        if result is None:
            report("idle", "refresh window not reached")
        else:
            digest = getattr(result, "projection_digest", None) or ""
            status = getattr(result, "status", None) or ""
            report("pushed", f"{status} {digest}".strip())
        if waiter(poll_s):
            return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
        help=(
            "absolute path to a closed weight-offer-service config naming the "
            "sealed dispatcher and weights-stage authorities to compose"
        ),
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="run exactly one publish pass and exit (operator verification)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load the sealed offer-service config and run the publish loop."""

    args = build_parser().parse_args(argv)
    try:
        config = load_offer_service_config(args.config)
        publish = build_offer_publisher(config)
    except WeightOfferServiceError as exc:
        print(f"WEIGHT-OFFER-SERVICE-ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(
            "WEIGHT-OFFER-SERVICE-ERROR: sealed composition failed: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    def report(kind: str, detail: str) -> None:
        print(f"weight-offer-service {kind} {detail}".rstrip(), flush=True)

    if args.once:
        try:
            result = publish()
        except WeightOfferBusyError as exc:
            report("busy", str(exc))
            return 3
        except Exception as exc:
            print(
                f"WEIGHT-OFFER-SERVICE-ERROR: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 2
        report(
            "idle" if result is None else "pushed",
            "" if result is None else str(getattr(result, "projection_digest", "")),
        )
        return 0

    stop = threading.Event()

    def _stop(_signum: int, _frame: object | None) -> None:
        stop.set()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        run_forever(
            publish,
            stop,
            poll_s=config.poll_s,
            restart_initial_backoff_s=config.restart_initial_backoff_s,
            restart_max_backoff_s=config.restart_max_backoff_s,
            max_consecutive_failures=config.max_consecutive_failures,
            on_event=report,
        )
    except Exception as exc:
        print(
            f"WEIGHT-OFFER-SERVICE-ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - module entrypoint
    from goldsplit.chain.weight_offer_service import main as _main

    raise SystemExit(_main())


__all__ = [
    "CONFIG_DOMAIN",
    "CONFIG_SCHEMA",
    "WEIGHTS_CONFIG_DOMAIN",
    "WEIGHTS_CONFIG_SCHEMA",
    "WeightOfferBusyError",
    "WeightOfferServiceConfig",
    "WeightOfferServiceError",
    "WeightPushResult",
    "WeightsStageConfig",
    "build_offer_publisher",
    "build_parser",
    "compose_weight_offer_push",
    "load_offer_service_config",
    "load_weights_config",
    "main",
    "run_forever",
]
