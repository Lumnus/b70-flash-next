# Qwen4-35B-A3B on the l35 engine

Qwen4-35B-A3B is a hybrid GDN/attention MoE with a QSA indexer, a PLE n-gram table and hyper-connections (the same `Qwen4Exp` family as Qwen3.8-Flash-Next, at 35B total and about 3B active parameters), Apache-2.0. Served from our W4A8 AutoRound checkpoint: INT4 experts (group 128, symmetric), INT8 weights with INT8 per-token activations on attention, linear attention, shared expert, hyper-connections, mixer, head and the PLE projections, all tuned with 200 AutoRound iterations; the MTP head, norms, routers, embeddings, vision tower, QSA indexer and the GDN `in_proj_a/b` stay BF16. The PLE table is served as an INT8 table that is a file on disk (21,120,477,464 B, `ple-int8-c6393039`), not built at load. Dense FlashAttention or sparse QSA, INT8 per-token-head KV cache, 262,144-token context, 4 slots.

| | |
|---|---|
| weights | our W4A8 AutoRound-200 checkpoint (`W4A8-AutoRound-200` in the presets), 24 GB own files and 60 GB with the PLE table. Download: PENDING (Hugging Face upload and repository name; `MANIFEST.sha256` sha256 PENDING). Base model: PENDING (repository and revision) |
| drafters | built-in MTP head (3 draft tokens), BF16 or INT8 on the MoE path; or the DFlash2 drafter (RadixArk, 7 draft tokens), BF16 or W8A8 (INT8); the four release presets use the RadixArk DFlash2 drafter (`dflash2-radixark-cb9d9b2`), 7 draft tokens, quantised to W8A8 by round-to-nearest (790,326,352 B to 523,148,344 B; rows in note 5). MTP and the BF16 drafter are measured below and are not presets. PENDING (drafter repository, revision, object ids) |
| presets | four, all with the W8A8 DFlash2 drafter: [`q4m2-l35d8d-8`](q4m2-l35d8d-8.args) (dense, 2 cards), [`q4m1-l35d8d-8`](q4m1-l35d8d-8.args) (dense, 1 card), [`q4m2-l35s8d-8`](q4m2-l35s8d-8.args) (sparse, 2 cards), [`q4m1-l35s8d-8`](q4m1-l35s8d-8.args) (sparse, 1 card, a fallback preset); each with its `.env`; see Presets below |
| engine | the l35 line; `--reasoning-parser qwen4 --tool-call-parser qwen4` |
| chat template | the checkpoint's own, with an effort-map tokenizer directory: `none` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max` each answer HTTP 200; `ultra` is refused with HTTP 400 on this model's current engine tree (`8b5c7c4e0f`: the request Literal does not list it); once the Literal fix is in its tree, the Qwen4 encoder patch maps `ultra` to `xhigh`. PENDING (the template and tokenizer files in this directory) |
| sampling defaults | the checkpoint's own generation config; the presets set no override |
| run | `l35/engine/serve.sh qwen4-35b-a3b q4m2-l35d8d-8` (port 8001; cards 1 and 2 on 2 cards, card 1 on one card, 0.93 device-memory utilisation on one card). The chat template and the tokenizer sit in one directory (`/models/qwen4-35b-a3b/tokenizer-effortmap`); PENDING (publishing that directory) |

## Presets

| preset | package | cards · slots · context | attention | execution | drafter | PLE table | evidence |
|---|---|---|---|---|---|---|---|
| D8-8 | `q4m2-l35d8d-8` | 2 · 4 · 262,144 | dense FlashAttention | INT8 | DFlash2 W8A8, 7 tokens | host RAM | booted as `-8a48dr`, the same body (READY 240.6 s, KV 2,531,480, generation, tool call, `reasoning_effort` none and high); its parts gated: dense gates and the drafter's gates in the same day's windows; plain name is a field copy, not re-booted |
| D8-8 | `q4m1-l35d8d-8` | 1 · 4 · 262,144 | dense FlashAttention | INT8 | DFlash2 W8A8, 7 tokens | host RAM | booted as `-8a48s1d8` (gates passed, rows in note 5), PLE in host RAM by a one-field edit; plain name is a field copy, not re-booted |
| S8-8 | `q4m2-l35s8d-8` | 2 · 4 · 262,144 | sparse QSA | INT8 | DFlash2 W8A8, 7 tokens | host RAM | booted under this name, 2026-12-07: boot 210 s, KV 2,058,142, burst, burst with prefix hits and structured output pass, cold-against-warm prefix check fails (sparse is not deterministic), 2.14 accepted tokens per draft on prose |
| S8-8, fallback | `q4m1-l35s8d-8` | 1 · 4 · 262,144 | sparse QSA | INT8 | DFlash2 W8A8, 7 tokens | host RAM | booted under this name, 2026-12-07: boot 245 s, KV 358,887, smoke test ok, cold-against-warm prefix check fails; "boots, it responds" |

Dense is the faster form on both card counts and holds more KV; the sparse presets are for long prompts. The sparse form without a drafter was also booted and read on the long-context rows (letters `-8a48q`, 2 cards, and `-8a48s1q`, 1 card): on 2 cards needles at 16K, 64K and 128K all hit and a 64K document read 8 of 10 (one question missed in both repetitions), KV 2,826,355 against 3,299,398 dense (-14.3 %), 32K time to first token 3.56 s against 3.02 s dense, decode at one stream 104.4 against 103.8; on 1 card burst, burst with prefix hits and structured output pass, cold-against-warm fails, KV 564,901, 32K time to first token 4.74 s, and its long-context run hit an HTTP 503 part-way, which was not chased. One card is a fallback: the sparse and dense 1-card presets were not measured further than boot, gates and the rows below.

## Numbers

Measured on our host (4× B70; 2-card rows on cards 1 and 2 with expert parallel, 1-card rows on card 1 at 0.93 device-memory utilisation), no other client on the engine in any row, PLE served from disk through a 4 GiB row cache (the default is 8; the 8 row cache is untried here). Speed rows: decode at 1 and 4 streams (512 tokens, about 450-token prompts); 16 streams × about 1,900-token prompts, 256 out (the engine runs 4 slots, 12 queue); one 32K-token prompt uncached; and prose (temperature 0.7) and code (temperature 0) sets of 4 prompts × 2 reps × 512 tokens. Single runs unless two are shown.

### 2 cards

| | dense | MTP, 3 draft tokens (BF16 / INT8 MoE path) | DFlash2, 7 draft tokens |
|---|---|---|---|
| decode, 1 stream (two runs) | 105.8 / 104.7 | 131.9 / 138.6; 197.6 / 196.1 | 176.6 / 149.0 |
| decode, 4 streams, aggregate (two runs) | 317.6 / 331.7 | 344.8 / 390.2; 427.6 / 381.8 | 391.0 / 667.0 |
| prose set, tok/s | PENDING | 129.0; 131.4 | 135.1 |
| code set, tok/s | PENDING | 198.2; 201.8 | 360.1 |
| mean tokens per draft step, code / prose | — | 2.964 / 2.027; 2.941 / 2.009 | 5.550 / 2.140 |
| prefill 32K, uncached (tok/s; time to first token) | 10,510.5 (3.02 s) | PENDING | PENDING |
| 16 × 2K, aggregate prefill (tok/s, queue included) | 2,362.9 | PENDING | PENDING |
| GPU KV tokens (× 262,144) | 3,299,398 (12.59) | 2,663,201 (10.16); 2,713,349 (10.35) | 2,508,107 (9.57) |

### 1 card

| | dense | MTP, INT8 MoE path | DFlash2 (drafter on the same card) |
|---|---|---|---|
| decode, 1 stream (two runs) | 93.5 / 92.4 | 153.9 / 149.6 | 307.5 / 257.6 |
| decode, 4 streams, aggregate (two runs) | 267.1 / 265.5 | 334.1 / 331.3 | 378.0 / 286.5 |
| prose set, tok/s | PENDING | 107.0 | 110.2 |
| code set, tok/s | PENDING | 157.1 | 279.4 |
| mean tokens per draft step, code / prose | — | 2.894 / 2.034 | 5.418 / 2.142 |
| prefill 32K, uncached (tok/s; time to first token) | 8,767.6 (3.64 s) | 8,084.4 (3.94 s) | 7,749.4 (4.12 s) |
| 16 × 2K, aggregate prefill (tok/s, queue included) | 2,176.2 | 2,852.5 | 3,298.9 |
| GPU KV tokens (× 262,144) | 669,860 (2.56) | 412,922 (1.58) | 395,486 (1.51) |

Per-position draft acceptance, the first positions: DFlash2 on 2 cards, code 0.911 0.810 0.732 0.642 0.561 0.482 0.412, prose 0.580 0.293 0.143 0.069 0.034 0.015 0.007; MTP (INT8 path), code 0.964 0.701 0.276, prose 0.657 0.282 0.071.

1. The speed of a drafter moves with the prompt: DFlash2's 4-stream aggregate read 391.0 and 667.0 on two consecutive runs. The two sets are the steadier comparison: DFlash2 reads 360.1 against 201.8 tok/s for MTP on code on 2 cards (+78 %), and about level on prose (135.1 against 131.4).
2. Two cards against one, dense: decode at 1 stream 104.7 against 92.4, at 4 streams 317.6 against 267.1, 32K prefill 10,510 against 8,768; the KV pool is 4.9 times larger, with the second card's memory.
3. The INT8 MoE path for MTP reads 41 % faster at one stream on 2 cards than the BF16 path in the second run (196.1 against 138.6) at an acceptance length within 1 %.
4. PLE on disk costs speed. The same dense body with the PLE table in host RAM reads 112.5 / 113.5 at one stream (+8 %), 32K prefill 11,079.5 tok/s (+5 %) and 2K × 16 prefill 2,765.8 (+17 %), and the same KV. The warm-cache row equals the cold row, so this is the steady-state cost of disk mode, read from the disk side: against RAM, disk reads c1 -8.4 %, 32K prefill -5.4 %, 2K × 16 prefill -13.6 %. The 4 GiB row cache (default 8) is untried.
5. The INT8 (W8A8) DFlash2 drafter against the BF16 drafter, boot check on cards. 2 cards: code 5.58 against 5.55 accepted per draft and 373.7 against 360.1 tok/s; prose 2.05 against 2.14. 1 card: level or better. KV +1 % on 2 cards and +5 % on 1 card. The release preset uses the W8A8 drafter.

### Gates and quality

Every row above except the PLE-in-RAM bisect passed every gate on its signed-off body: burst 0/90 and burst with prefix hits 0/267 bad, structured output 36 + 18, the cold-against-warm prefix restore (41.5K prompt, 1,600 tokens out) with no divergence on the dense and the two drafter presets on 2 and 1 cards. No needle row exists for the AR200 defs on this tree; the only Qwen4 needle result is 9/9 from 2026-12-06 on the old tree, AR25, QSA against dense. Boot scans: no traceback, error, device loss or out-of-memory. Sparse (QSA) form: booted on the release tree on 2026-12-07 and shipped as the S8-8 presets on 2 and 1 cards (see Presets); its cold-against-warm prefix check fails, as sparse selection is not deterministic.

| | MMLU | TruthfulQA-MC1 | unparsed |
|---|---|---|---|
| dense, thinking off, 1,024 answer tokens (800 / 790 items) | 0.789 | 0.799 | 3 |
| dense, thinking on (effort high, 4,448-token budget; 300 / 200 items) | 0.877 | 0.880 | 3 |

Logit fidelity against the BF16 model (whole-model logits on held-out text, KL in nats, top-1 agreement): plain rounding 0.2036 / 0.856 in sample, AutoRound-25 0.1390 / 0.885, AutoRound-200 0.1154 / 0.898. An AutoRound-25 edition reads MMLU 0.816 and TruthfulQA 0.785 on the same harness; the difference to the 200-iteration edition is not significant and runs in opposite directions on the two sets. PENDING (which edition the release ships).

Tool calling: 10 of 10 tasks completed on the DFlash2 preset at effort medium, tool-call JSON and schema valid in every call, median 5 turns, no stalls. 89 % of tool turns carry no visible text.

## Known limits

1. **PLE on disk costs speed** (note 4 above): c1 -8.4 %, 32K prefill -5.4 %, 2K × 16 -13.6 % against RAM, measured warm and equal to the cold row. The 4 GiB row cache (default 8) is untried.
2. **DFlash2 drafter rows:** the INT8 (W8A8) drafter has card rows (note 5); the DFlash2 columns in the tables above are the BF16 drafter.
3. **`ultra` effort** on Qwen4-35B-A3B: refused with 400 on the engine tree `8b5c7c4e0f`; maps to `xhigh` through the Qwen4 encoder patch once the Literal fix is in its tree. PENDING (a re-test on the release tree). Qwen3.8-Flash-Next is different (see the release notes).
4. **Dark tool turns:** a client that shows only visible text shows silence between tool calls.
5. **Quality between the two AutoRound editions is not settled** (above); no thinking-on pair.
6. **Not measured:** 32K and 2K × 16 prefill on the three 2-card drafter presets; tool calling on the other presets; speed rows of the sparse and 1-card plain presets beyond boot, KV and gates; needles on the AR200 defs; quality on 1 card (the quality rows are the 2-card dense preset).
7. **Single runs.** Differences under about 10 % on one run are not findings.
8. **The checkpoint directory** indexes the BF16 PLE shards by reference; a release directory carries the INT8 table instead. PENDING.
