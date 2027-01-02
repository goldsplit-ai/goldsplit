# Commissioning a new arena

Commission a new SGLang or vLLM arena from tracked templates under `scripts/arena/` and one untracked `operator.json`. Rendered operators differ only where their `operator.json` parameters differ:

```text
1. Inputs & check -> 2. Build & retain -> 3. Parameters & controls -> 4. Render -> 5. Launch -> 6. Prove & connect
```

## 1. Arena inputs

Place the build inputs and local operator parameters under `examples/arena_inputs/<arena>/`:

| File | Role |
|---|---|
| `Dockerfile` | Digest-pinned base engine image (SGLang or vLLM) with Goldsplit installed |
| `engine-config.json` | Sealed flag set used by the stock arm |
| `development-requests.json` | Public requests for `goldsplit check` |
| `README.md` | Model, draft, mount contract, and measured boot bounds |
| `operator.json` | Local untracked parameters (`goldsplit-arena-operator-v1`); never committed |

Run `goldsplit check` inside the published worker image first — it supports **both SGLang and vLLM** (`VllmEngineAdapter`) and proves the node seal binds under CUDA-graph capture and replay (see [GPU setup](../dev/gpu-setup.md)). Publish the worker image by digest and export controller runtime source with its metadata.

## 2. Build and retain

Four tools produce the sealed inputs bound by commissioning; each writes a receipt and refuses to overwrite existing output.

**Image proof** (on the validator VM):

```bash
python3 scripts/arena/retain_image.py --published docker.io/<org>/<repo>@sha256:<index> \
  --repository <repo> --tag <rev> --registry-root /path/to/registry \
  --engine-image <base>@sha256:<digest> --source-revision <commit> \
  --out durable-images.json --manifest-out manifest.json --log retain.log
```

**Prompt pools and authority** (inside the worker image, model mounted read-only):

```bash
python3 scripts/arena/build_prompt_pools.py --model /goldsplit/input/model \
  --source-jsonl /pools/gsm8k_train.jsonl --input-tokens 8192 --pool-size 2400 --out /pools/pool_8192.json
python3 scripts/arena/build_prompt_pools.py --model /goldsplit/input/model \
  --source-jsonl /pools/gsm8k_train.jsonl --input-tokens 65536 --pool-size 120 --out /pools/pool_65536.json
python3 scripts/arena/build_prompt_authority.py --arena-inputs /arena --pools /pools \
  --reference /packet/prompt-authority.previous.json \
  --model /goldsplit/input/model --model-receipt /receipts/model-provision-sha256-<digest>.json \
  --out /packet/prompt-authority.current.json
```

**Warm runtime seed** (required by every commission via `--runtime-seed`; run on the node with the lane free):

```bash
python3 scripts/arena/harvest_runtime_seed.py --arena-inputs examples/arena_inputs/<arena> \
  --image-proof durable-images.json --model /path/to/model --gpus 0,1,2,3 \
  --memory <LIFETIME_MEM_GIB>g --python <SEALED_PYTHON_EXECUTABLE> \
  --work /path/to/harvest --out /path/to/runtime-seed --verify
```

Size `--memory` >= `node.lifetime_memory_gib` and set `--python` to the exact lease interpreter. For PD pairs, harvest boots each role into one shared seed (`--gpus` names the widest role).

For vLLM, harvest builds the engine in process and warms CuTe DSL kernels via `GOLDSPLIT_CUTE_SEED` (`xdg/goldsplit-cute`, [`cute_seed.py`](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/cute_seed.py)) under the exact sealed engine config.

**Deployment-owned retained packet (`--retained-inputs`, copied by digest, never fabricated):**

- `packet/qualification_capabilities.py` — fixed worker capabilities (load, floors, windows, controls rewritten on render).
- `packet/finalize-authority.py` & `packet/goldsplit_b300_qualification_adapter.py` — authority finalize step and closed pod adapter.
- `packet/prompt-authority.current.json` & `model-receipts/model-provision-sha256-*.json` — prompt authority and checkpoint receipt.
- `pod-remote-worker-service.py` — pod transport bound by registration.

## 3. Operator parameters and quality controls

`operator.json` uses schema `goldsplit-arena-operator-v1`:

| Group | Keys | Purpose |
|---|---|---|
| Identity | `arena_id`, `slug`, `model_profile_key`, `owner`, `tokenizer_asset`, `model_in_ram`, `target` (optional) | Arena/unit/credential naming, RAM vs disk mount, optional `engine_weights` or `engine_files` target ([Target catalog](../reference/target-catalog.md); rebuild prompt authority after changing) |
| Lane & schedule | `tensor_parallel_size`, `replay_load` (int or ascending list), `load_sessions`, `flush_each_load`, `quality_every_load` | Single-engine or PD lane width, multi-load schedule, and flush/quality cadence ([Finite agent replay](qualification.md#finite-agent-replay)) |
| Replay turns & pacing | `tokens_per_prompt`, `replay_windows`, `replay_warm_windows` (`0`–`2`), `replay_max_work_seconds` (`<= 7200`), `pause_order`, `pause_load`, `feedback_turns`, `seed_turns` | Window counts, work budget, trace pacing, and multi-turn feedback ([Finite agent replay](qualification.md#finite-agent-replay)) |
| Speed policy & pricing | `speed_policy_version` (`24` single engine, `25` PD pair), `api_prices`, `load_margin`, `bar_futility`, `temperature` | Lane ownership mode, revenue pricing, margin/futility gates, and sampling temperature ([Scoring](scoring.md)) |
| Revenue at a speed | `speed_bar` (`bar_tps`, `bar_reply_tokens`, `bar_wait_s`, `bar_p10_share`), with `seed_turns` and `steady_span` | Scores the heaviest load at which `bar_tps` and its limits hold, in place of the floors ([Scoring](scoring.md#revenue-at-a-per-user-speed-speed_bar)) |
| Service & span gates | `decode_floors`, `decode_p10_floors`, `itl_bound_s`, `steady_span`, `cold_span`, `drain_ratio`, `service_contract` | Per-load latency/throughput floors, steady-span windowing, and optional cold output-only drain ratio ([Scoring](scoring.md)) |
| Audit & quality | `audit_control_delta_digests`, `audit_row_floor_ppm` (default `20000`, max `400000`), `audit_sample_rate_ppm`, `quality` | Wrong-control digests (`inspect_contribution(...).selected_delta_digest`), audit sampling (size from the least-called slot to stay above `audit_minimum_calls`), and teacher policy (`added_delta` caps cumulative loss on kept weights; see [Quality decisions](fidelity.md#quality-decisions)) |
| Host node | `node.{name, architecture, topology_class, scheduler_starts, helper_starts, client_cpus}` + optional `engine_cpus`, `lifetime_memory_gib` (`1024`), `init_timeout_seconds` (`1800`), `batch_timeout_seconds` (`1800`) | Measured host geometry (`sm103`/`nvlink-sxm6` on B300, `sm90`/`nvlink-sxm5` on H200) and OCI bounds |

`goldsplit.eval.oci_cpuset.verify_cpu_plan` benchmarks every vCPU and pair instead of trusting `lscpu`/sysfs, rejecting any scheduler, engine-role, or client vCPU slower than `0.75x` the fastest, any shared physical core among named vCPUs, and any pool/client core overlap.

When `operator.json` declares `quality`, seal its measured teacher-control receipt over disjoint fit/validation panels drawn from `--manifest`:

```bash
PYTHONPATH=. python scripts/arena/seal_quality_controls.py \
  --operator examples/arena_inputs/<arena>/operator.json --baseline stock.json \
  --stock stock-repeat.json --positive faithful.json --negative damaged.json \
  --manifest /path/to/workload/manifest.json \
  --speed-witness qualification-attempt.json --out quality-controls.json
```

## 4. Render and review

Render the task directory from `operator.json`, the retained packet, and `--slice-manifest` (whose `sha256_of_named_files` replaces `slice_digest` and is rechecked on the pod):

```bash
python scripts/arena/render_operator.py --arena <arena> \
  --retained-inputs /path/to/retained --slice-manifest /path/to/workload/manifest.json \
  --quality-controls quality-controls.json --out /path/to/operator-<slug>
```

Pass `--quality-controls` whenever `operator.json` declares `quality` (its slice digest must match `--slice-manifest`). When chaining onto a crowned contribution, also pass `--crown-db /path/to/intake.sqlite3` (requires `--quality-controls`): the renderer stages the settled parent publication, verifies its `added_delta` metrics, binds its measured quality loss into the packet while keeping the reference stock, and writes `parent_artifact_digest` into `render-receipt.json`.

| Rendered output | Contents |
|---|---|
| `operator/` & `cpu-operator-<slug>.tar` | Pod and VM scripts, `twin_<slug>.sh`, `bootstrap_worker.py` |
| `inputs/` & `retained-bootstrap-inputs-<slug>.tar` | Commission scripts, `deployment.json`, rewritten packet, model receipt, pod transport |
| `launch_stage.py`, `launch_node.py`, `render-receipt.json` | Rendered stage launcher, validator VM launcher, and full template/input/output digest receipt |

Every rendered file is syntax-checked before write; review against the prior arena with `diff -r` to confirm only parameters changed.

## 5. Launch

Prepare a single-line ed25519 `--known-hosts` file (`ssh-keyscan -p <port> -t ed25519 <pod> > known_hosts`) and place `replay-inputs-<slug>.tar` (`workload/manifest.json`, its slice directory, and `tokenizer-<asset>/`) beside `launch_stage.py` in `--task-dir`:

```bash
python3 -B scripts/arena/launch_node.py --operator /path/to/operator-<slug> \
  --task-dir /path/to/task --base /path/to/base --image-proof durable-images.json \
  --source runtime-source.tar --source-metadata runtime-source.json \
  --source-revision <commit> --image-digest <sha256_hex> -- \
  --host <pod> --user root --known-hosts known_hosts --shared /data/<arena> \
  --tag <node_tag> --lane 0,1,2,3 \
  --model-input model-input.json --model-token /path/to/token \
  --runtime-seed /path/to/runtime-seed
```

The launcher checks the image proof, controller source, and render receipt, then runs the detached commissioning stage and stops at `COMMISSIONING_ONLY`:

- **Bootstrap & media:** Worker bootstrap, model receipt re-hash, image pull, and READY receipt (no engine boot).
- **Seal & materialize:** Deployment profile, declaration, materialization, calibration seal, and authority finalize.
- **Install & handoff:** Pod install, CPU handoff archive, and runtime-UID preflight.

## 6. Prove, then connect

Run the rendered off-chain twin (`twin_<slug>.sh`) on the pod before connecting to live intake; it drives the production pod service on the lane's client cores against a scratch intake:

```bash
sh /path/to/workers/<tag>/recovery-operator/twin_<slug>.sh /data/<arena> <tag> serve
sh /path/to/workers/<tag>/recovery-operator/twin_<slug>.sh /data/<arena> <tag> submit /path/to/control identity-aa-1
sh /path/to/workers/<tag>/recovery-operator/twin_<slug>.sh /data/<arena> <tag> status
```

Set `ROOT=<root_tag>` when commissioning inside another pair's root. A lane measures its 2-boot stock reference on the first twin request (`NO_DECISION`); prime every lane this way so the first live claim is not parked. Confirm the identity bundle reads ~1.00 and fails speed, and verify broken/faithful controls per [Deployment composition](arena-service.md#deployment-composition).

Connecting is a separate explicit step: run `connect_worker.py` without `--start` to fetch the handoff and stage the pair plus the arena's intake unit/database on the validator VM. Pass `--start` only after commissioning passes: it starts the intake unit first, waits up to 120 seconds for its first finalized cursor, verifies queued identities, and starts the worker (stopping with the intake log if no cursor arrives).

## Source anchors

- [Operator renderer](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/arena/render_operator.py)
- [Node launcher](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/arena/launch_node.py)
- [Quality control sealer](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/arena/seal_quality_controls.py)
- [Runtime seed harvester](https://github.com/goldsplit-ai/goldsplit/blob/main/scripts/arena/harvest_runtime_seed.py)
- [CuTe DSL seed cache](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/integrations/cute_seed.py)
- [CPU plan verifier](https://github.com/goldsplit-ai/goldsplit/blob/main/goldsplit/eval/oci_cpuset.py)
