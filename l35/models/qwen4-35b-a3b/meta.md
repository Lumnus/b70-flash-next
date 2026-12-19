# Qwen4-35B-A3B on the l35 engine

Qwen4-35B-A3B is a hybrid GDN/attention MoE with a QSA indexer, a PLE n-gram table and hyper-connections (the same `Qwen4Exp` family as Qwen3.8-Flash-Next, at 35B total and about 3B active parameters), Apache-2.0. Served from our W4A8 AutoRound checkpoint: INT4 experts (group 128, symmetric), INT8 weights with INT8 per-token activations on attention, linear attention, shared expert, hyper-connections, mixer, head and the PLE projections, all tuned with 200 AutoRound iterations; the MTP head, norms, routers, embeddings, vision tower, QSA indexer and the GDN `in_proj_a/b` stay BF16. The PLE table is served as an INT8 table that is a file on disk (21,120,477,464 B). Dense FlashAttention or sparse QSA, INT8 per-token-head KV cache, 262,144-token context, 4 slots.

## Presets

Aggregate output tok/s. Single is one stream; max is the highest aggregate measured on the preset. Prose is sampled at temperature 0.7 and code at temperature 0: speculative decoding accepts far more draft tokens on code, so the two differ a lot. KV size is the GPU KV cache in tokens, prefill max the highest prompt tok/s on a 32K prompt. "-" means no measurement. The context is 262,144 tokens.

| preset | cards | mode | KV size | single prose | single code | max prose | max code | prefill max | files |
|---|---|---|---|---|---|---|---|---|---|
| `q4m2-l35d8d-8` | 2 | dense | 2,531,480 | 133 | 374 | 133 | 374 | 9,477 | [`.args`](q4m2-l35d8d-8.args) · [`.env`](q4m2-l35d8d-8.env) |
| `q4m1-l35d8d-8` | 1 | dense | 416,168 | 111 | 285 | 111 | 285 | 7,765 | [`.args`](q4m1-l35d8d-8.args) · [`.env`](q4m1-l35d8d-8.env) |
| `q4m2-l35s8d-8` | 2 | sparse | 2,058,142 | 133 | 336 | 136 | 336 | 8,956 | [`.args`](q4m2-l35s8d-8.args) · [`.env`](q4m2-l35s8d-8.env) |
| `q4m1-l35s8d-8` | 1 | sparse, fallback | 358,887 | 103 | 277 | 104 | 277 | 6,741 | [`.args`](q4m1-l35s8d-8.args) · [`.env`](q4m1-l35s8d-8.env) |

All four use the DFlash2 drafter (RadixArk, 7 draft tokens) quantised to W8A8, and the PLE table in host RAM. Dense is the faster form on both card counts and holds more KV; the sparse presets are for long prompts.

| | |
|---|---|
| weights | our W4A8 AutoRound-200 checkpoint, [`Lumnus/Qwen4-35B-A3B-W4A8-AutoRound`](https://huggingface.co/Lumnus/Qwen4-35B-A3B-W4A8-AutoRound) (`W4A8-AutoRound-200` in the presets), 42.9 GB, of which 21.1 GB is the INT8 PLE table |
| drafter | [`Lumnus/Qwen4-35B-A3B-Dflash2-INT8`](https://huggingface.co/Lumnus/Qwen4-35B-A3B-Dflash2-INT8): `dflash2-radixark-cb9d9b2`, W8A8 by round-to-nearest (790,326,352 B to 523,148,344 B) |
| engine | the l35 line; `--reasoning-parser qwen4 --tool-call-parser qwen4` |
| chat template | the checkpoint's own, with an effort-map tokenizer directory: `none` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max` each answer HTTP 200 |
| sampling defaults | the checkpoint's own generation config; the presets set no override |
| run | `l35/engine/serve.sh qwen4-35b-a3b q4m2-l35d8d-8` (port 8001; cards 1 and 2 on 2 cards, card 1 on one card, 0.93 device-memory utilisation on one card). The chat template and the tokenizer sit in one directory (`/models/qwen4-35b-a3b/tokenizer-effortmap`) |

## Numbers

Decode on the dense presets: code at temperature 0 and prose at 0.7, single stream, 4,096 tokens each. 2 cards: code 373.7, prose 133.4 tok/s. 1 card: code 285.2, prose 111.2 tok/s. Accepted tokens per draft step: code 5.58 and prose 2.05 on 2 cards; code 5.43 and prose 2.15 on 1 card. Prefill, 16 streams of 2K prompts, aggregate: 4,560.2 tok/s on 2 cards, 3,488.3 on 1 card.

| | MMLU | TruthfulQA-MC1 |
|---|---|---|
| dense, thinking off | 0.789 | 0.799 |
| dense, thinking on (effort high) | 0.877 | 0.880 |

Tool calling: 10 of 10 tasks completed on the dense 2-card preset at effort medium, tool-call JSON and schema valid in every call. About 89 % of tool turns carry no visible text, so a client that shows only visible text shows silence between tool calls.

Every dense preset passes the gate suite: burst and burst with prefix hits (0 bad), structured output, and the cold-against-warm prefix restore. The sparse presets pass burst, burst with prefix hits and structured output.
