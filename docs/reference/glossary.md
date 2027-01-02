# Glossary

**Arena**
: Validator-owned hardware, runtime image, model, workload, and policy boundary for one qualification domain.

**Audit Role A**
: Fresh eager, untimed candidate execution (`disable_cuda_graph=True`) that compares sampled node outputs against stock and verifies prefix-cache KV page bytes. Zero-tolerance on violations; under-coverage returns `NO_DECISION`.

**B**
: Retained stock reference on the commissioned lane (2 fresh boots), reused across candidates sharing that lane, launch, runtime, and workload identity. Its stored rollouts supply the quality gate's controls.

**Batch policy**
: vLLM scheduler slot (`batch_policy`) called in `EngineCore.schedule` after `queue_order`. Returns per-step overrides (`order`, `max_active`, `tokens`, `chunk`, `reserve_blocks`, `retract`) bounded by profiled ceilings.

**C**
: Isolated candidate engine equal to the incumbent (or `parent`) stack except for one registered target delta. Timed for up to 2 fresh boots under speed policy 24 or 25.

**Content hash**
: Deterministic SHA-256 over a bundle's sorted regular files (length-prefixed relative paths and bytes, excluding `.git`, `__pycache__`, `.pyc`, `.pyo`, and `._*`). Proposal identity on-chain and in intake; independent of directory name or ciphertext bytes.

**Contribution**
: A bounded optimization targeting one registered target, submitted as a content-addressed source bundle.

**Crown**
: A transactional settlement result backed by one complete audited PASS qualification. Advances the evaluation stack; does not ship code, and reward credit does not require it.

**Evaluation stack**
: Content-addressed `EvaluationStackManifest` binding the arena's runtime, base engine, catalog snapshot, and active `ProposalContributionRef` entries inside the validator.

**Futility margin**
: Optional sealed threshold allowing a first candidate boot that trails stock by more than the margin to stop early as `FAIL` without running the second boot. Never passes a candidate early.

**Joint offer (Ingot)**
: A `goldsplit.ingot-allocation.v1` weight offer combining Ingot's paid kings and Goldsplit credits into one 1,000,000-ppm vector under a latched `goldsplit_ppm` split; mutually exclusive with static multi-arena allocation.

**NO_DECISION**
: Outcome indicating qualification authority could not be established (for example infrastructure fault, insufficient audit coverage, or stock drift). Never spends a miner's hotkey or counts as candidate `FAIL`.

**Node address**
: Dotted module path under `model` or `logits_processor` (such as `model.layers.*.mlp`, where `*` matches one segment) identifying a served PyTorch module a bundle replaces.

**Pristine T**
: Candidate-free, untimed reference engine (`ReferenceManifest`) that grades sealed candidate rollouts using per-token teacher NLL and entropy after timed candidate engines are torn down.

**Proposal**
: Untrusted, content-addressed submission admitted for one registered target.

**Qualification**
: Complete registered evidence run on one physical lane: speed policy 24 (single engine) or 25 (PD pair) against retained stock reference B, eager Audit Role A, and Pristine T quality grading.

**Reward group**
: One `arena_digest:incumbent_stack_digest` pair (or continuation chain). A PASS earns `goldsplit.emissions.v1.7` credit only when its slower-boot speedup beats the best earlier rewarded PASS in the group by at least 1.5%.

**Sealed archive**
: NaCl `SealedBox` recipient-encrypted bundle archive prefixed with `goldsplit-sealed-v1\0` produced by `chain-package` / `chain-publish`. Keeps source private on public hosting while preserving the plaintext tree's `content_hash` as proposal identity.

**Slot**
: Validator-owned execution ABI inside SGLang or vLLM (`model.*`, `logits_processor`, `tree_cache`, `queue_order`, `batch_policy`, `sglang.*`, `weights`). Slots define how code is called; targets define reward identity.

**Standing supervisor**
: Long-running CPU daemon (`python -m goldsplit.chain.standing_cpu_supervisor`) that drives wallet-free settlement (`enable_settlement`) and remote GPU qualification dispatch (`enable_qualification`) against the intake DB.

**Static allocation**
: Operator-configured multi-arena ppm schedule freezing each arena's percentage share and `stall_bonus_ppm` at finalized submission block `b`. Mutually exclusive with Joint Ingot offers.

**Stock reference**
: One fresh stock pair (2 boots) measured on the commissioned lane and retained in the evidence store for reuse across candidates sharing that exact launch identity.

**Target**
: Registered semantic reward identity in `target_catalog.py`. Proposals resolve to one of five targets: `forward_pass`, `prefix_cache`, `engine`, `engine_weights`, or `engine_files`.

**Weight intent**
: Durable journal entry derived from a pure emissions projection before on-chain submission; transitions to `confirmed` only on finalized chain observation.
