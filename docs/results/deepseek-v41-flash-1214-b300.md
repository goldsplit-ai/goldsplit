# DeepSeek V4.1 Flash 1214 on eight B300s

These are measurements from 2026-12-29 UTC on one node with eight B300s (driver 580.178,
GPU clocks locked at 1,905 MHz) serving `deepseek-ai/DeepSeek-V4.1-Flash-1214` in SGLang's
nightly of that day (`7d214fd5`) and in vLLM 0.36.0. They chose the stock engine of the
[1214 arena](https://github.com/goldsplit-ai/goldsplit/blob/main/examples/arena_inputs/dsv41flash/README.md).
They are not a crown or a serving claim.

## Layouts

The lab replayed coding-agent conversations without pauses, 77,000 cached, 3,900 new and 900
written tokens a turn. Each figure is what the node takes in per hour at OpenRouter's list price
($0.15 new, $0.003 cached, $0.60 written per million) at the load where a 450-token reply runs at
235 tok/s. Tokens were sampled without seeds and one load ran for 28 seconds, good to about $5.

| Engine | An hour |
|---|---:|
| SGLang, one engine on eight GPUs, a data-parallel rank on each, experts spread | $126 |
| SGLang, two engines of four GPUs | $64 |
| SGLang, two prefill engines of two GPUs and a decode engine of four | $96 |
| vLLM 0.36, one engine on eight GPUs, prefill hold at weight 0.5, 8,190 tokens a pass | $104 |

SGLang can't run two GPUs reading and six writing, because the drafter's 128 experts don't divide
by six.

## Switches

The kernel switches in the arena's `engine_env` raised the $126 to $137. Most switches are too
small to read off a revenue figure, so they were judged by the decode step at equal batch, which
repeats within 0.05 ms of 11.5.

| Switch | Effect |
|---|---|
| The six public kernel switches for this model and GPU together | 2.5% off the step |
| Split output layer, NVIDIA's runtime switch, pinned processor threads, `SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET` | none |
| `enable_waterfill` | doesn't start, because it gives a token seven experts and the dispatch kernel takes six |
| Draft length 4 for 5 | $93 for $126 |
| Prompts under CUDA graphs | 6% faster replies, and 25% more revenue in the arena |

SGLang turns prompt graphs off for this model unless asked. Without them, launching a pass costs
about 75 ms whatever its size.

## Reading prompts

One number decides how prompts and replies share the GPUs, the tokens a rank reads for every step
it writes. The table is a model and was not run. It replays the arena's own conversations under its
own limits, on the measured length of a pass (16.6 ms plus 6.4 for every 1,000 tokens on the fullest
rank and 0.5 for every 1,000 on all eight) and of a step (8.7 ms plus 0.22 for each request on the
fullest rank). Its row for stock's 16 and 4,096 came out 2% under what stock earned in the arena.

| Steps between passes | Tokens a rank reads in one | Tokens per step | An hour |
|---:|---:|---:|---:|
| 12 | 4,096 | 341 | $95 |
| 14 | 4,096 | 293 | $107 |
| 16 | 4,096 | 256 | $115 |
| 18 | 4,096 | 228 | $110 |
| 20 | 4,096 | 205 | $103 |
| 8 | 2,048 | 256 | $94 |
| 20 | 5,120 | 256 | $116 |
| 24 | 6,144 | 256 | $116 |
| 32 | 8,192 | 256 | $110 |

With fewer tokens per step long prompts wait too long, and with more the replies slow down. Of 25
pairs none came out more than 1.3% ahead of stock's.

## Stock in the arena

The arena's sampling with seeds costs about a quarter of the lab's figures, and its limits cost
another tenth. On its sealed conversations the engine that opens the arena held 114 and 112 open
requests at 235 tok/s and earned $117.5 and $116.0 an hour in its two boots, the second on
2026-12-30. Without prompt graphs and with 8,192 tokens a rank every 32 steps it had earned $92.6
and $91.2. The arena's page has [stock at every load](https://github.com/goldsplit-ai/goldsplit/blob/main/examples/arena_inputs/dsv41flash/README.md#what-is-scored).

The same two boots, with every time in their recordings shortened, give what a faster engine would
earn at 235 tok/s and at two higher speeds. Stock misses both of those even at 54 open requests.

| Everything this much faster | At 235 tok/s | At 281 tok/s | At 300 tok/s |
|---|---:|---:|---:|
| 1.13 times | $140 | $107 | $80 |
| 1.25 times | $158 | $158 | $135 |
| 1.5 times | $199 | $199 | $199 |
| 2 times | $274 | $274 | $274 |
| 2.5 times | $345 | $345 | $345 |
| 3 times | $417 | $417 | $417 |

## A processor with slow cores

The boots above had Xeon Platinum 8559C processors, whose cores all run at one speed. On 2027-01-02
the same engine ran on a node with Xeon 6776P, where 16 cores reach 4.6 GHz and the others 2.3. All
eight schedulers had landed on slow ones. It held 94 open requests at 235 tok/s and earned $103.0
an hour, 12% less.

| Open requests | Middle reply | Slowest tenth | An hour |
|---:|---:|---:|---:|
| 90 | 236 tok/s | 165 tok/s | $100 |
| 150 | 217 tok/s | 141 tok/s | $133 |
| 255 | 196 tok/s | 102 tok/s | $149 |

Since then the arena's image puts the schedulers on the cores that the validator names
(`arena-cpus.patch`). That hasn't been timed on such a machine yet.
