"""Validator-owned serving options accepted by the isolated engine protocol.

Commissioned profiles select these options; candidate bundles cannot change
the engine configuration carried by their sealed launch. The value checkers
live here with the kinds table they serve; the session protocol binds them to
its own error type.
"""

import math
import re
from typing import Mapping

from goldsplit.seams import SEEDED_SAMPLING_ENV


ENGINE_KWARG_KINDS: Mapping[str, str] = {
    **dict.fromkeys("""
        chunked_prefill_size context_length dp_size attn_dp_size ep_size max_prefill_tokens page_size
        speculative_num_steps speculative_eagle_topk speculative_num_draft_tokens hicache_size
        speculative_dspark_block_size cuda_graph_max_bs_decode swa_prefix_tails prefill_decode_interval
        cuda_graph_max_bs_prefill random_seed stream_interval
        disaggregation_decode_extra_slots disaggregation_decode_polling_interval
        dcp_size max_mamba_cache_size mamba_max_states_per_path mamba_track_interval
        speculative_dflash_block_size decode_context_parallel_size cp_kv_cache_interleave_size
        max_num_seqs max_num_active_seqs max_num_batched_tokens max_num_scheduled_tokens
        max_model_len block_size prefill_schedule_interval
        ep_num_redundant_experts eplb_rebalance_num_iterations expert_distribution_recorder_buffer_size
    """.split(), "positive_int"),
    **dict.fromkeys("""
        cuda_graph_backend_prefill kv_cache_dtype quantization speculative_algorithm bf16_gemm_backend
        hicache_mem_layout hicache_io_backend hicache_write_policy dsv4_attn_backend speculative_draft_attention_backend
        speculative_draft_model_path moe_a2a_backend disaggregation_transfer_backend
        dsa_prefill_backend dsa_decode_backend dsa_paged_mqa_logits_backend
        dcp_comm_backend mamba_radix_cache_strategy speculative_draft_kv_cache_dtype
        hicache_storage_backend hicache_storage_prefetch_policy
        load_format mamba_ssm_cache_dtype scheduler_cls moe_backend schedule_policy
        tokenizer_backend speculative_dspark_lm_head_dtype
    """.split(), "token"),
    **dict.fromkeys("""
        disable_radix_cache enable_flashinfer_allreduce_fusion
        trust_remote_code enable_hierarchical_cache enable_decoder_swa_bounded_replay
        weight_loader_prefetch_checkpoints speculative_use_block_verification enable_dp_lm_head enable_dp_attention_local_control_broadcast
        disaggregation_decode_enable_radix_cache enable_linear_replayssm_spec
        enable_expert_parallel enable_ep_weight_filter use_replayssm enable_prefix_caching enforce_eager
        language_model_only enable_flashinfer_autotune enable_w4a4_mxfp4_megamoe
        enable_encoder_swa_bounded_replay enable_eplb enable_fp32_lm_head disable_multimodal
    """.split(), "bool"),
    # Inkling 2's sliding-window pool at 5% of the full-attention pool (its default 10%) holds ~20% more full-attention
    # tokens, and an explicit host-tier ratio turns off SGLang's host-memory auto-sizing (H200 lanes, 2026-11-23).
    **dict.fromkeys(("swa_full_tokens_ratio", "hicache_ratio", "mamba_full_memory_ratio", "gpu_memory_utilization"), "decimal"),
    # Structured float-free backend dicts (vLLM compilation/speculative/KV-transfer/additional/attention config
    # and SGLang model_loader_extra_config). override_generation_config holds the served sampling defaults
    # (vLLM's Kimi recipe serves top_p 0.95) as decimal strings. engram_config configures Engram placement and
    # lookup in SGLang 1.0; its automatic lookup reads peer shards, so a TEE-shaped arena names another.
    **dict.fromkeys("""
        model_loader_extra_config engram_config speculative_config kv_transfer_config
        compilation_config additional_config attention_config override_generation_config
    """.split(), "json_dict"),
    # Speed policy 20's prefill/decode pair: each role's kwargs and environment over the shared ones
    # (goldsplit.eval.pd_engine). GPU placement and the bootstrap port are derived, never sealed.
    **dict.fromkeys(("pd_prefill", "pd_decode"), "role"),
    **dict.fromkeys(("cuda_graph_bs", "cuda_graph_bs_decode", "cuda_graph_bs_prefill"), "int_list"),
    # Resident sessions recapture CUDA graphs on a LIVE scheduler loop; the
    # default 300s watchdog kills the rank mid-capture (measured 2026-07-20).
    "watchdog_timeout": "positive_int",
}
# SGLang reads the DFlash2 draft sampler and runtime flags from the environment,
# not ServerArgs.
#
# The prefill/decode arena is TEE-shaped: confidential computing has no multicast, so NVLS and
# symmetric-memory multicast are sealed off. MegaMoE's per-rank token cap differs by role:
# set wrong, it passes startup and asserts at the first long prefill (upstream #46198).
ENGINE_ENV_KINDS: Mapping[str, str] = dict.fromkeys(
    ("SGLANG_OPT_DSV41_MEGA_MHC_PREFILL",
     "SGLANG_DEFAULT_THINKING", "SGLANG_DSV41_REASONING_EFFORT", "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER",
     "NCCL_NVLS_ENABLE", "TORCH_SYMM_MEM_DISABLE_MULTICAST",
     "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK", "SGLANG_OPT_DSV41_BF16_INDEX_LOGITS",
     "SGLANG_ENABLE_PREFILL_WAR_READ_DONE", "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT",
     "SGLANG_DISAGGREGATION_WAITING_TIMEOUT",
     # SGLang's verified B300 recipe for V4.1 sets the first three; the last turns on the runtime optimizations
     # SGLang ships switched off.
     "SGLANG_DSV4_KV_LAYOUT", "SGLANG_OPT_DEEPGEMM_MEGA_GATE", "SGLANG_OPT_ENGRAM_EXTEND_HASH",
     "SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION",
     # Kernels for V4.1 on Blackwell that SGLang ships switched off: the attention output's first projection, and the
     # index lookup over drafts and over long ranges. With FlashMLA's newer attention kernels
     # (SGLANG_DSV4_KV_LAYOUT=v41_new) and an MXFP8 drafter head they cut a DEP8 decode step by 2.5% (8xB300, 2026-12-29).
     "SGLANG_OPT_DSV41_SM103_WO_A_EINSUM", "SGLANG_OPT_FP8_WO_A_FUSED_INVROPE",
     "SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE", "SGLANG_DEEP_SELECT_MULTIWAVE",
     # With moe_a2a_backend=megamoe SGLang writes "0" here unless the arena names a value, so a stock tuned with
     # NCCL's cuMem allocator on has to seal it.
     "NCCL_CUMEM_ENABLE",
     # "2" keeps the same entries among equal index scores on every run. V4.1's bf16 selector promises no such
     # choice, and a stock engine that does not repeat itself cannot be audited (2026-10-15), so an audited arena
     # sets this with SGLANG_OPT_DSV41_BF16_INDEX_LOGITS=0. It selects from at most 2^20 scores a row, and an engine
     # with V4.1's full context stops at boot with it (2026-12-29).
     "SGLANG_TOPK_V2_MODE",
     # The prefill role's eight UCX workers took 41 s alone and missed SGLang's 60 s NIXL deadline beside
     # seven other ranks (8xB300 spot, 2026-10-27).
     "SGLANG_DISAGGREGATION_ENGINE_INIT_TIMEOUT",
     # Mooncake's intra-node NVLink KV transport (legacy CUDA IPC handles, as NIXL's cuda_ipc): the same steady
     # throughput as NIXL, a 165 s faster boot, and no whole-pool descriptor registration the first time a decode
     # rank meets a prefill rank, which cost NIXL ~500 s of every boot's first window (8xB300, 2026-10-27).
     "MC_INTRANODE_NVLINK", "MC_TCP_ENABLE_CONNECTION_POOL", "SGLANG_MOONCAKE_CUSTOM_MEM_POOL",
     # Parallel MADV_HUGEPAGE prefaulting for HiCache host pools: cut 394 GB Inkling H200 boot alloc from
     # 124.9 s to 16.2 s and SIGKILL teardown from 47.3 s to 8.8 s (2026-11-27).
     "SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS",
     # "1" serves every sampled token as its request's seeded pick, under speculation too, and has the teacher
     # report that pick for each scored position (goldsplit.integrations.sglang_seeded).
     SEEDED_SAMPLING_ENV,
     # "1" runs tree_cache GPU KV content hashing only in the untimed audit role (where GOLDSPLIT_SLOT_AUDIT > 0),
     # removing the timed candidate-only hashing tax while preserving structural handoff guards in timed arms.
     "GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY",
     # Engine runtime selector inside the OCI worker fence ("sglang" default, or "vllm").
     "GOLDSPLIT_ENGINE_BACKEND",
     # Kimi K3.1 SGLang DCP / custom allreduce / DFLASH switches and vLLM Kimi K3.1 / MoE / attention switches.
     "SGLANG_DCP_PUSH_COMBINE_MAX_ROWS", "SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB",
     "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING", "SGLANG_DISABLE_TP_MEMORY_INBALANCE_CHECK",
     "SGLANG_FLASHMLA_DISABLE_SPLITKV",
     "VLLM_KIMI_K3_SHARD_SP_SHARED_EXPERT", "VLLM_ATTENTION_BACKEND",
     "VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8", "VLLM_FLASHINFER_MOE_BACKEND",
     "VLLM_ALLOW_LONG_MAX_MODEL_LEN", "VLLM_ENGINE_READY_TIMEOUT_S",
     "VLLM_USE_V2_MODEL_RUNNER", "VLLM_USE_DIRECT_DCP_A2A",
     "VLLM_USE_DIRECT_DCP_Q_GATHER", "VLLM_USE_DIRECT_DCP_KV_GATHER",
     "VLLM_ALLREDUCE_USE_FLASHINFER", "VLLM_USE_NCCL_SYMM_MEM",
     "VLLM_ENABLE_GEMM_RS", "TOKENSPEED_MLA_FP16_PARTIALS",
     # Stock switches the vendor recipe leaves off for a unified TP8+DCP8+EP8 engine; with all of them on, idle
     # greedy outputs matched the recipe boot byte for byte (8xB300, 2026-12-10).
     "VLLM_KIMI_K3_KDA_SPLIT_WS", "VLLM_KIMI_K3_FRONT_SITU_GEMM", "VLLM_MLA_FUSED_OUTPUT_GATE", "K31_DRF_ACT",
     "THP_MEM_ALLOC_ENABLE", "K31_HYB_SIDE_PRIO", "K31_CPU1", "K31_SCO"), "token")
_ROLE_FIELDS = frozenset({"engine_kwargs", "engine_env", "servers", "routing_policy"})

_TOKEN = re.compile(r"[A-Za-z0-9_.:+/@-]{1,256}\Z")
_MODEL_SUBDIR = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}\Z")


def _bool(value: object, *, field_name: str, error: type[Exception]) -> bool:
    if type(value) is not bool:
        raise error(f"{field_name} must be boolean")
    return value


def _bounded_int(value: object, *, field_name: str, minimum: int, maximum: int,
                 error: type[Exception]) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise error(f"{field_name} must be an integer in [{minimum}, {maximum}]")
    return value


def _bounded_float(value: object, *, field_name: str, minimum: float, maximum: float,
                   error: type[Exception]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error(f"{field_name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise error(f"{field_name} must be finite and in [{minimum}, {maximum}]")
    return result


def _optional_token(value: object, *, field_name: str, error: type[Exception]) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or _TOKEN.fullmatch(value) is None:
        raise error(f"{field_name} must be null or a bounded runtime token")
    return value


def _json_value(value: object, *, field_name: str, depth: int, error: type[Exception]) -> object:
    if depth > 3:
        raise error(f"{field_name} exceeds maximum nesting depth")
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        if not -(1 << 53) <= value <= (1 << 53):
            raise error(f"{field_name} integer is outside its bound")
        return value
    if isinstance(value, str):
        if len(value) > 512 or any(ord(ch) < 32 for ch in value):
            raise error(f"{field_name} string is invalid")
        return value
    if isinstance(value, (list, tuple)):
        if len(value) > 256:
            raise error(f"{field_name} list exceeds maximum length")
        return [_json_value(v, field_name=field_name, depth=depth + 1, error=error) for v in value]
    if isinstance(value, Mapping):
        if len(value) > 64:
            raise error(f"{field_name} mapping exceeds maximum length")
        for k in value:
            if not isinstance(k, str) or not k or len(k) > 128 or any(ord(ch) < 32 for ch in k):
                raise error(f"{field_name} mapping key is invalid")
        return {
            k: _json_value(value[k], field_name=f"{field_name}.{k}", depth=depth + 1, error=error)
            for k in sorted(value)
        }
    raise error(f"{field_name} must contain only float-free bounded JSON values")


def _validate_options(value: object, kinds: Mapping[str, str], *, label: str,
                      error: type[Exception]) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise error(f"{label} must be an object")
    unknown = set(value) - set(kinds)
    if unknown:
        raise error(f"{label} contains unsupported keys: {sorted(unknown)!r}")
    result: dict[str, object] = {}
    for key in sorted(value):
        item = value[key]
        kind = kinds[key]
        field_name = f"{label}.{key}"
        if kind == "bool":
            result[key] = _bool(item, field_name=field_name, error=error)
        elif kind == "positive_int":
            result[key] = _bounded_int(
                item, field_name=field_name, minimum=1, maximum=16_777_216, error=error
            )
        elif kind == "token":
            result[key] = _optional_token(item, field_name=field_name, error=error)
            if result[key] is None:
                raise error(f"{field_name} must not be null")
        elif kind == "decimal":
            result[key] = _bounded_float(item, field_name=field_name, minimum=0.000001, maximum=1024.0, error=error)
        elif kind == "int_list":
            if (
                not isinstance(item, (list, tuple))
                or not 1 <= len(item) <= 128
                or any(
                    type(value) is not int or not 1 <= value <= 16_777_216
                    for value in item
                )
                or list(item) != sorted(set(item))
            ):
                raise error(f"{field_name} must be a strictly increasing bounded int array")
            result[key] = list(item)
        elif kind == "json_dict":
            if not isinstance(item, Mapping):
                raise error(f"{field_name} must be a JSON object")
            result[key] = _json_value(item, field_name=field_name, depth=0, error=error)
        elif kind == "role":
            if (not isinstance(item, Mapping) or not item or set(item) - _ROLE_FIELDS
                    or ("servers" in item and (key != "pd_prefill" or type(item["servers"]) is not int
                                               or not 1 <= item["servers"] <= 8))):
                raise error(f"{field_name} must hold engine_kwargs and/or engine_env, and prefill servers")
            if "routing_policy" in item and (key != "pd_prefill" or not isinstance(item["routing_policy"], str)
                                             or not re.fullmatch(r"[a-z][a-z0-9_]*", item["routing_policy"])):
                raise error(f"{field_name}.routing_policy must name a prefill routing policy")
            # A role overrides any option but a float, its own TP degree and running-request cap among them, and
            # never nests another role. Prefill may run several servers (pd_engine.layout).
            own = {**{name: k for name, k in kinds.items() if k not in ("role", "decimal")},
                   "max_running_requests": "positive_int", "tp_size": "positive_int"}
            result[key] = {
                **({"servers": item["servers"]} if "servers" in item else {}),
                **({"routing_policy": item["routing_policy"]} if "routing_policy" in item else {}),
                **({"engine_kwargs": _validate_options(item["engine_kwargs"], own, label=f"{field_name}.engine_kwargs",
                                                       error=error)} if "engine_kwargs" in item else {}),
                **({"engine_env": _validate_options(item["engine_env"], ENGINE_ENV_KINDS, label=f"{field_name}.engine_env",
                                                    error=error)} if "engine_env" in item else {}),
            }
        else:  # pragma: no cover - validator-owned table invariant
            raise AssertionError(f"unknown engine kwarg kind {kind!r}")
    roles = {"pd_prefill", "pd_decode"} & set(result)
    if roles and (len(roles) != 2 or "disaggregation_transfer_backend" not in result):
        raise error(f"{label} seals both prefill/decode roles and their KV transfer backend, or neither")
    spec = result.get("speculative_config")
    if isinstance(spec, Mapping) and "model" in spec and not _sealed_draft_path(
        spec["model"], root="/goldsplit/input/model"
    ):
        raise error(f"{label}.speculative_config.model must be one directory under '/goldsplit/input/model'")
    return result


def _sealed_draft_path(value: object, *, root: str) -> bool:
    """A draft model is one directory under the model root, so the model
    manifest and content digest cover its bytes and no second mount exists."""
    prefix = root + "/"
    return isinstance(value, str) and value.startswith(prefix) and (
        _MODEL_SUBDIR.fullmatch(value[len(prefix):]) is not None
    )


def _digest_identity(identity: dict[str, object]) -> dict[str, object]:
    """Stack identities deliberately reject JSON floats: bind each binary64
    value through its shortest round-trippable decimal spelling."""
    identity["mem_fraction_static"] = format(identity["mem_fraction_static"], ".17g")  # type: ignore[arg-type]
    identity["engine_kwargs"] = {key: format(value, ".17g") if type(value) is float else value
                                 for key, value in identity["engine_kwargs"].items()}  # type: ignore[union-attr]
    return identity
