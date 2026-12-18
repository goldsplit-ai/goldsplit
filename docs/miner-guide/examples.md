# Example bundles

Examples are development controls, not crowns or performance claims.

## Node controls

| Example | Expected behavior |
|---|---|
| [miner_node_identity](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_identity) | Returns the original MLP result; import smoke passes and engine audit should match stock. |
| [miner_node_wrong](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/miner_node_wrong) | Scales the MLP result by 1.5 (a tensor, or the routed rows Inkling 2's MoE returns on small verify calls); import smoke passes and engine audit should fail. |

Both name `model.layers.*.mlp`. Use them only where that node exists and is
supported. Set the actual `competition.arena` before submitting; the examples
omit it so local checks do not invent an arena identity.

Follow [Your first bundle](your-first-kernel.md) to copy, scan, smoke-test and
run the real engine check. Keep results and compiler caches outside the bundle.

## Arena development inputs

The tracked arena input kits —
[Inkling 2 Mini](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/inkling2mini)
and
[Kimi K3.1 Pro](https://github.com/goldsplit-ai/goldsplit/tree/main/examples/arena_inputs/kimik31pro)
— provide image recipes, engine settings, development requests, and the node
addresses that execute on each model. They do not change the qualification
workload.

No registered target permits an engine-wide setup hook. A candidate optimizes only
its declared node, not unrelated model-serving policy.
