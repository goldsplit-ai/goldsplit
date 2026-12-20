# Runtime compatibility (SGLang and vLLM)

Goldsplit pins an exact inference runtime per arena as part of evaluation identity so
every validator scores identical kernels, graph paths, and baselines. Run
`goldsplit compat` inside any commissioned SGLang or vLLM V1 image to verify its version
and integration chokepoints without loading a model or GPU.

## Compatibility canary

=== "SGLang"

    ```bash
    python -m goldsplit.cli compat                                # default pin (0.5.20)
    python -m goldsplit.cli compat --sglang-version 0.0.0.dev1+inkling2  # arena nightly
    ```

=== "vLLM V1"

    ```bash
    # Prefix with "vllm:" to invoke goldsplit.compat.run_vllm_checks
    python -m goldsplit.cli compat --sglang-version vllm:0.35.0rc1.dev267+g937ab3837
    ```

=== "Chain SDK"

    ```bash
    python -m goldsplit.cli chain-compat                          # Bittensor SDK canary
    ```

A pin mismatch prints `DIFFERS from pin` and exits status `2` even when every symbol
exists. Capture the full output (including kernel-library versions and image digest).
Because Bittensor Yuma consensus compares validator weight vectors, validators on one
arena must run the exact pinned runtime; miners may develop on another version locally,
then verify with `goldsplit check` in the arena image.

## Checked upstream surfaces

=== "SGLang (7 seam adapters)"

    All seven `SEAM_ADAPTERS` in [`goldsplit/seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py)
    drive `.pth` bootstrap, activation, and `compat` from one table:

    | Adapter / surface | Upstream chokepoint | Role |
    |---|---|---|
    | `scheduler_gate` | `sglang.srt.managers.scheduler:run_scheduler_process` | Loads candidate bundles only in TP scheduler ranks |
    | `nodes` | `sglang.srt.model_executor.model_runner:ModelRunner.load_model` | Binds model and MTP draft node addresses |
    | `cache` | `sglang.srt.mem_cache.registry:create_tree_cache` | Binds `tree_cache` and verifies `checkpoint`/`on_release` handoffs (refuses legacy 0.5.20/0.5.21 cache handoffs) |
    | `order` | `sglang.srt.managers.schedule_policies.planner:SchedulePlanner.calc_priority` | Reorders waiting queue through `queue_order` |
    | `engine` | `sglang.srt.managers.scheduler:attr:Scheduler` | Binds `ENGINE_OBJECTS` scheduler decisions (`compat` checks `Scheduler`; missing listed paths fail at bundle bind) |
    | `weights` | `sglang.srt.model_loader.loader:DefaultModelLoader._get_weights_iterator` | Substitutes bundle `.safetensors` tensors during load |
    | `weights_format` | `sglang.srt.model_loader.loader:_get_quantization_config` | Activates NVFP4 4-bit-input expert format rewrite when scale tensors are supplied |
    | Supporting checks | `BaseFusedOp.forward_native`, `Engine.generate` logprob API, `ServerArgs` fields | Audit honest twin, reference scoring, deterministic launch kwargs |
    | `BLESSED_BASE` (record-only) | `torch`, `triton`, `flashinfer`, `nvidia-cutlass-dsl`, `sgl-kernel`, `deepgemm` | Recorded in canary output; pinned per commissioned image |

=== "vLLM V1 (general plugin)"

    Selected when `engine_env` sets `GOLDSPLIT_ENGINE_BACKEND=vllm`. The OCI worker
    exports `VLLM_PLUGINS=goldsplit` so `vllm.general_plugins` calls
    [`vllm_plugin.py:register`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py)
    and drives `AsyncLLM` via [`vllm_engine.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_engine.py).
    `compat --sglang-version vllm:<ver>` (`run_vllm_checks`) verifies:

    | Upstream surface | Role |
    |---|---|
    | `vllm.plugins.load_general_plugins` | Plugin discovery in driver, `VLLM::EngineCore`, and `VLLM::Worker_TP*` |
    | `BaseModelLoader.load_model` | Binds target and draft node slots in TP workers |
    | `AsyncLLM.generate`, `AsyncLLM.reset_prefix_cache` | Replay execution and cache flush between loads |
    | `Scheduler`, `AsyncScheduler` | Subclassed via `SchedulerConfig.get_scheduler_cls` for `queue_order`, `batch_policy`, and `tree_cache` |
    | `KVCacheManager.get_computed_blocks` | Prefix-cache subclass handoffs and content audit |
    | `ep_weight_filter` | Rank-local expert weight loading |
    | `SamplingParams.prompt_logprob_start`, `prompt_logprob_token_ids` | Pristine T teacher-forced scoring |

## Draft binding, sealed options, and seeded sampling

- **Speculative draft layers bind explicitly:** Target wildcards (`model.layers.*.mlp`)
  bind target layers only, while explicit draft addresses bind on the draft worker.
  [`sglang_nodes.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_nodes.py)
  binds SGLang MTP/DSpark draft slots at `model.layers.<depth>.*` (using
  `target_num_hidden_layers` or `num_hidden_layers`), and
  [`vllm_plugin.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_plugin.py)
  binds vLLM draft layers at `model.layers.<depth+k>.*` (for example Qwen4's
  `model.layers.40.mlp`).
- **Sealed engine options and float digests ([`oci_engine_options.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_engine_options.py)):**
  `EngineSessionConfig.engine_kwargs` (including `speculative_*` and
  `speculative_draft_model_path` under `/goldsplit/input/model/<subdir>`) and reviewed
  `ENGINE_ENV_KINDS` are sealed into the launch digest. Every float/decimal option is
  canonicalized via `.17g`: `mem_fraction_static`, `swa_full_tokens_ratio`,
  `hicache_ratio`, `mamba_full_memory_ratio`, and `gpu_memory_utilization`.
- **Audit state storage:** Forward audits include verification scratch for native
  recurrent MTP, retain expected engine state in separate pinned host pieces, and stream
  GPU comparisons without altering audit thresholds.

??? note "Seeded sampling hooks (`GOLDSPLIT_SEEDED_SAMPLING=1`)"

    When `GOLDSPLIT_SEEDED_SAMPLING=1` is set in `engine_env`, `goldsplit.bootstrap`
    installs [`sglang_seeded.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/sglang_seeded.py)
    or [`vllm_seeded.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/vllm_seeded.py)
    on `SEEDED_MODULES` across stock and candidate engines so speculative drafts draw
    each request's seeded noise, accept drafts matching the target's seeded pick, and
    report that pick during prompt-logprob scoring.

    - **SGLang rebinds:** `sampling_params_pool._seed`, `MarkovSampleStep.execute`,
      `DraftBlockProposer._run_forward`, `TargetVerifyExecutor.accept_and_finalize`,
      `LogitsMetadata.from_forward_batch`, `InputLogprobProcessor.forward`,
      `get_top_logprobs_chunk`.
    - **vLLM rebinds:** `Sampler.add_request`, `RejectionSampler._verify`,
      `dspark.speculator.gumbel_sample`, Kimi Markov `spec_step_seed`/`_DRAFT_NOISE_SALT`,
      `PromptLogprobsWorker.compute_prompt_logprobs`/`remove_request`. Moved hooks fail
      at import.

## Weekly canary and pin-bump runbook

[`scripts/check_sglang.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/check_sglang.py)
runs weekly (`sglang canary`, Python 3.12): a newer PyPI release emits a non-failing
warning, while a pin mismatch or broken seam exits nonzero (seam checks skip if SGLang is
absent). A green canary verifies imports and signatures only—complete all six steps
before granting a new SGLang or vLLM pin evaluation authority:

1. **Freeze build identity:** Record exact runtime version, git commit or image digest,
   Torch/CUDA stack, and `BLESSED_BASE` versions.
2. **Pass canary and contract tests:** Run `compat` and the CPU suite; keep upstream glue
   in adapters without widening the [slot contract](../architecture/slot-contract.md).
3. **Prove positive and negative GPU controls:** Pass `goldsplit check` on faithful
   controls at full TP width; confirm `examples/miner_node_wrong` and a corrupted cache
   fail audit instead of serving stock.
4. **Rebaseline stock stability and pristine T:** Measure fresh stock boots on the
   commissioned lane to confirm replay variance and candidate-free T scoring.
5. **Recalibrate and seal new identities:** Freeze updated timing, noise, quality, and
   resource thresholds into new runtime, arena, stack, and native-build digests.
6. **Migrate evidence cleanly:** Keep historical crowns tagged with their original pin;
   never carry old speedups onto a new pin until remeasured.

Source: [`goldsplit/compat.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/compat.py),
[`goldsplit/seams.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/seams.py), and
[`scripts/check_sglang.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/check_sglang.py).
