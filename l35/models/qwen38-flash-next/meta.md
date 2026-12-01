# Qwen3.8-Flash-Next

`Qwen4Exp`: a hybrid GDN/attention MoE with a QSA indexer, a PLE n-gram table and hyper-connections. Served here with DFlash2 speculative decoding (7 draft tokens) and an INT8 per-token, per-head KV cache on every preset.

## Presets

| preset | package | cards · slots | weights | attention | execution | drafter | PLE table | KV tier | files |
|---|---|---|---|---|---|---|---|---|---|
| D8-8 | `qfn4-l35d8d-8` | 4 · 16 | W4A8 (int4 experts, int8 activations; W8A8 elsewhere; INT8 head) | dense FlashAttention | INT8 | W8A8 | host RAM | 128 GiB | [`.args`](qfn4-l35d8d-8.args) · [`.env`](qfn4-l35d8d-8.env) |
| S8-8 | `qfn4-l35s8d-8` | 4 · 16 | W4A8, the QSA indexer projection to INT8 at load | sparse QSA | INT8 | W8A8 | host RAM | 128 GiB | [`.args`](qfn4-l35s8d-8.args) · [`.env`](qfn4-l35s8d-8.env) |
| D16-8 | `qfn4-l35d16d-8` | 4 · 16 | Intel W4A16 AutoRound, FP8 head | dense FlashAttention | BF16 | BF16 | host RAM | 128 GiB | [`.args`](qfn4-l35d16d-8.args) · [`.env`](qfn4-l35d16d-8.env) |
| S16-8 | `qfn4-l35s16d-8` | 4 · 16 | Intel W4A16 AutoRound, FP8 head | sparse QSA | BF16 | BF16 | host RAM | 128 GiB | [`.args`](qfn4-l35s16d-8.args) · [`.env`](qfn4-l35s16d-8.env) |
| D8-8 | `qfn2-l35d8d-8` | 2 · 4 | W4A8 | dense FlashAttention | INT8 | W8A8 | NVMe | 8 GiB | [`.args`](qfn2-l35d8d-8.args) · [`.env`](qfn2-l35d8d-8.env) |
| S8-8 | `qfn2-l35s8d-8` | 2 · 4 | W4A8, the QSA indexer projection to INT8 at load | sparse QSA | INT8 | W8A8 | NVMe | 8 GiB | [`.args`](qfn2-l35s8d-8.args) · [`.env`](qfn2-l35s8d-8.env) |

Every preset runs the INT8 KV cache. The 2-card presets hold 18 GiB of routed experts per card in host RAM (`--cpu-offload-gb 18 --cpu-offload-per-expert`), staged to the cards for prefill, with an expert store on local NVMe that is built at the first start. They run on cards 0 and 3.

## Composing other modes

Each preset is a list of switches on one tree. Dense or sparse, 8 or 16 and the card count are independent; the deltas between the shipped presets are:

1. **Dense to sparse:** drop `--attention-backend FLASH_ATTN` and the `--hf-overrides` that removes the indexer; `--attention-config` gains `"qsa_int8_dot":"qk_pv"`; add `--packed-kv-repeats-per-group 1`; on the INT8 presets the quantisation targets gain the indexer projection (`re:.*model\.layers\.\d+\.self_attn\.indexer\.index_qk_proj$` → `int8_per_channel`); 4 cards take a 4,800-token prefill chunk in place of 6,144.
2. **INT8 on W4A8 to BF16 on W4A16:** serve the Intel checkpoint; the quantisation targets become the head alone as FP8 (`{"weight":"fp8_per_channel_static","activation":null}`); the BF16 drafter; drop `VLLM_XPU_MOE_ENTRY_QUANT`, `VLLM_XPU_MOE_SHARED_IN_GATHER`, `VLLM_XPU_HC_UP_FUSED`, `VLLM_XPU_HC_DOWN_FOLD`, `VLLM_XPU_W4A8_FUSED_MOE` and `CCL_SYCL_ALLREDUCE_ARC`.
3. **4 cards to 2:** TP 2 and draft TP 2, `ZE_AFFINITY_MASK=0,3`, 4 slots, a 4,096-token prefill chunk, the 8 GiB KV tier, the PLE table from NVMe (`--engram-config` with `disk_offload`, a 4 GiB row cache and a row-state file), the expert host tier and expert store, an EPLB window of 300 with no redundant experts; drop `VLLM_XPU_MOE_ENTRY_QUANT` and `VLLM_XPU_MOE_SHARED_IN_GATHER`. Dense on 2 cards keeps prefix-cache states every 2,944 tokens (its full-attention block is 2,944 there).
4. **Slots:** `--max-num-seqs N`, capture sizes every multiple of 8 through N × 8, then 256 / 512 / 1024.

## Numbers

Measured on our host (AMD EPYC 7402, 256 GB, 4× B70; Linux 6.18.63 `xe`, GuC 70.72.1, compute-runtime 26.40.40196.8 + IGC 2.42.6), each preset as shipped with the Han mask on. No other client on the engine in any row. Total tok/s, thinking off, `ignore_eos`, 512 tokens out, all streams started together. 4 cards at 16 slots, 2 cards at 4 slots on cards 0+3. Where each row was taken: [provenance](../../PROVENANCE.md).

### Peak throughput and where it degrades

**Peak** is the highest total decode over the concurrency ladder; **saturation** is the last rung after which one more adds under 10 %; the **knee** is the first concurrency where per-stream decode falls below half its 1-stream value, or where time-to-first-token p95 more than doubles in one rung.

| preset | prompt | peak total decode (streams) | saturation | knee | prefill at peak |
|---|---|---|---|---|---|
| D8-8, 4 cards | short / 2K / 16K | 1,756 (12) / 913 (16) / 543 (9) | 16 / 16 / 9 | 12 / 16 / 9 | 7,755 / 7,634 / 39,290 |
| S8-8, 4 cards | short / 2K / 16K | 1,757 (16) / 845 (16) / 543 (9) | 16 / 16 / 9 | 16 / above 16 / 9 | 5,818 / 6,501 / 39,290 |
| D16-8, 4 cards | short / 2K / 16K | 1,746 (16) / 859 (16) / 543 (9) | 16 / 16 / 9 | 16 / 16 / 9 | 6,900 / 7,091 / 39,290 |
| S16-8, 4 cards | short / 2K / 16K | 1,757 (16) / 802 (16) / 543 (9) | 16 / 16 / 9 | 16 / 16 / 9 | 6,338 / 6,324 / 39,290 |
| D8-8, 2 cards | short / 2K | 99 (4) / 136 (4) | 4 / 4 | 4 / above 4 | 2,901 / 2,707 |
| S8-8, 2 cards | short / 2K | 99 (4) / 136 (4) | 4 / 4 | 4 / above 4 | 2,901 / 2,707 |

### Temperature 0.7

| | D8-8, 4 cards | S8-8, 4 cards | D16-8, 4 cards | S16-8, 4 cards | D8-8, 2 cards | S8-8, 2 cards |
|---|---|---|---|---|---|---|
| short prompt, 1 / 4 / 8 / 12 / 16 streams | 123 / 333 / 522 / 671 / 913 | 99 / 275 / 455 / 596 / 845 | 110 / 304 / 474 / 629 / 725 | 107 / 256 / 430 / 562 / 727 | 24 / 43 / — / — / — | 24 / 43 / — / — / — |
| 2K prompt, 8 / 12 / 16 streams | 542 / 826 / **895** | 591 / 596 / 843–845 | 622 / 629 / 859 | 543 / 562 / 802 | — | — |
| prefill while 16 streams load (2K prompt) | 7,634 | 6,501 | 7,091 | 6,324 | — | — |
| 16K prompt, 4 / 8 / 16 streams | 418 / 458 / 543 | 418 / 458 / 543 | 418 / 458 / 543 | 418 / 458 / 543 | — | — |

### Temperature 0

| | D8-8, 4 cards | S8-8, 4 cards | D16-8, 4 cards | S16-8, 4 cards | D8-8, 2 cards | S8-8, 2 cards |
|---|---|---|---|---|---|---|
| code, 1 stream, after a 21K-token context | 233–240 | 253–255 | 212 | 253–255 | 53 | 53 |
| code, 1 / 4 / 8 / 12 / 16 streams | 303 / 805 / 1,311 / 1,756 / 1,746 | 245 / 712 / 1,169 / 1,552 / 1,757 | 256 / 721 / 1,140 / 1,570 / 1,746 | 216 / 646 / 1,042 / 1,342 / 1,757 | 53 / 99 / — / — / — | 53 / 99 / — / — / — |

### Independent of temperature

| | D8-8, 4 cards | S8-8, 4 cards | D16-8, 4 cards | S16-8, 4 cards | D8-8, 2 cards | S8-8, 2 cards |
|---|---|---|---|---|---|---|
| prefill 32K / 128K, uncached | 7,755 / 5,925 | 5,818 / 5,420 | 6,900 / 5,415 | 6,338 / 5,971 | 2,901 / 2,450 | 2,901 / 2,450 |
| GPU KV tokens | 1,009,555 | 931,145 | 777,714 | 710,185 | 1,124,891 | 621,994 |
| burst · burst with prefix hits | 0/186 · 0/267 | 0/186 · 0/267 | 0/186 · 0/267 | 0/186 · 0/267 | 0/186 · 0/267 | 0/186 · 0/267 |
| structured output · vision | pass · pass | pass · pass | pass · pass | pass · pass | pass · pass | pass · pass |
| cold against warm prefix restore (41.5K prompt, 1,600 tokens out) | identical | identical | within the cold-against-cold spread | within the cold-against-cold spread | identical | identical |

1. **Quality,** thinking on (medium), temperature 0, MMLU-300 / TruthfulQA-MC1-200: D8-8 0.927 / 0.895; S8-8 0.920 / 0.885 (McNemar p 0.625 on both against D8-8). W4A8 against Intel's W4A16 AutoRound on the same engine: no paired difference (0.923 / 0.885 against 0.920 / 0.880). This covers knowledge, truthfulness and looping; agentic and long-context ability are separate questions.
2. **One-stream output is unchanged across the l35 bodies.** D8-8's token compare is 8/8 identical at one stream from the quality-run body to the shipped one, so its quality row carries over.
3. **BF16 execution is not run-to-run deterministic.** On D16-8 and S16-8, two cold runs of the same prompt diverge within the first tokens, so their prefix-restore row is read against the spread of two cold runs. D8-8 repeats exactly at one stream.
4. **Drafter acceptance follows the text:** 4.1–4.2 tokens accepted per step on the code row above (21.7–21.8 ms per step).

### Where each number was taken

Each row is the latest measurement on the preset's own body, or on the nearest body of its class, named here. Totals are client-side aggregates unless marked engine-side.

1. **D8-8, 4 cards** (`qfn4-l35d8d-8`): 1 stream 123 prose and 233–240 code after 21K, 32K prefill 7,755 (`-8w`); 131K prefill 5,925, 2K×16 decode 913 and prefill 7,634–7,715 (`-8t`, `-8` at `6a4a1f7`: 895, 7,634); 8 × 2K decode 542 (`-8w`). Streams 4 / 8 / 12 prose 333 / 522 / 671 and code 303 / 805 / 1,311 / 1,756 at 12: `qfn4-d8-6`, same weights, attention and execution class. 2K at 12 streams 826: `qfn4-d8-6s16`. Code at 16 streams 1,746: `qfn4-l34d16di-8dk3`.
2. **S8-8, 4 cards** (`qfn4-l35s8d-8`): 2K×16 decode 843–845 and prefill 6,501 on its own body. 1 / 4 / 8 / 12 streams and the prefill rows: `qfn4-s8-6` (INT8 sparse, same class). Code at 16 streams 1,757: `qfn4-l34s16di-8se`.
3. **D16-8, 4 cards** (`qfn4-l35d16d-8`): 1 stream 110 prose, 256 code, 212 after 21K; 2K×16 decode 859, prefill 7,091; 32K 6,900, 131K 5,415 (`qfn4-l35d16di-8` at `fdd255b`). 4 / 8 / 16 streams: `qfn4-l34d16di-8dk3` (prose 304 / 474 / 725, code 721 / 1,140 / 1,746); 12 streams: `qfn4-d16e-6` (629 / 1,570).
4. **S16-8, 4 cards** (`qfn4-l35s16d-8`): `qfn4-l34s16di-8se`, the sparse W4A16 body with the same 4,800-token prefill chunk: 1 stream 107 prose and 253–255 code, 16 streams 727 and 1,757, 2K×16 decode 802 and prefill 6,324, 32K 6,338, 128K 5,971. 4 / 8 / 12 streams: `qfn4-s16e-6`.
5. **D8-8 and S8-8, 2 cards:** `qfn2-l34d8di8-8dk3spt`, the 2-card W4A8 body with the same 18 GiB expert host tier: 1 stream 24 prose and 53 code, 4 streams 43 and 99, 32K 2,901, 125K 2,450. 2K×4 decode 136: `qfn2-d8-7`; 2K×4 prefill 2,707: `qfn2-l34d16di-8dk2u`.
6. **16K prompt and the 16K cells:** the engine-side aggregate on `qfn4-l35d8d-8` under live Hermes and Loom load, per minute: 418 at 4 running, 458 at 8, 543 at 9 (the highest minute); prefill up to 39,290 at 8 running. The same figures stand for the other 4-card presets.
7. **Peak:** the highest total decode of any shape on the preset's row set, reached at the stated streams. **Saturation:** the 16-slot cap, or 9 running on the 16K row. **Knee:** the first stream count where per-stream decode is below half of 1 stream, from the rows above.

## Chinese characters

Qwen3.8-Flash-Next can emit Han characters into answers to non-English prompts, on every precision we run, and more on long agentic contexts than on short prompts. `B70_CJK_MASK=1`, set in every preset, removes them where the target logits are computed, so speculative verification reads the masked logits too.

1. **When it applies:** `B70_CJK_MASK_DEFAULT=auto`. The mask turns off for a request when the user's own latest message (after agent-injected blocks are cut) carries Han or asks for Chinese; earlier turns and system turns do not count. `cjk_mask` in the request (top level or `vllm_xargs`) wins either way.
2. **What it masks:** 55,659 of 248,320 token ids on this tokenizer (55,328 Han, 331 partial sequences). Kana stays. About 3,100 rare code points (Ext-A and compatibility ideographs) remain reachable through byte tokens.
3. **What it does not do:** it cures Han only. Latin words inside non-English answers come from the model. With the mask on, a legitimate Chinese gloss in a non-Chinese conversation is masked too; send `cjk_mask: false` when you want those.

## Weights

1. **W4A8** (D8-8 and S8-8, 4 and 2 cards): Qwen3.8-Flash-Next (`Qwen/Qwen3.8-Flash-Next` revision `de4b8e4`) with calibrated W4A8 experts, W8A8 dense layers and an INT8 head, into `/models/qwen3.8-flash-next/W4A8`. Download: [W4A8-LINK]. Its `MANIFEST.sha256` (29 own files, 31 unchanged shards from the base) has sha256 `0f62a5a8699dde502f7973d2263a1db5be8b711614b6f1e4cf1030e28a3f7ab8`.
2. **Intel AutoRound** (D16-8 and S16-8): `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` @ `4c67bf68`, into `/models/qwen3.8-flash-next/W4A16-AutoRound`.
3. **The INT8 PLE table** (every preset): built from devan-carlin's `ple_table_qwen4exp.pt` (`devan-carlin/Qwen3.8-Flash-Next-W4A16` @ `40b8f18d`) with `tools/build_int8_ple.py build` ([docs/ple-int8.md](../../../docs/ple-int8.md)), into `/models/qwen3.8-flash-next/int8-ple/`. Ours: `ple_ngram_int8_rowscale.safetensors`, 52,480,256,280 bytes, sha256 `76427c71e45bfd4cf0815b2c6d63bf00a280515b561faac74ebf29e7e9db384c`.
4. **The drafter:** `incoai/Qwen3.8-Flash-Next-DFlash2` @ `a22a1744`, into `/models/qwen3.8-flash-next/DFlash2` (BF16 presets).
5. **The W8A8 drafter** (INT8 presets): `python3 v0.32/models/qwen38-27b/quantize_dflash2_w8a8.py /models/qwen3.8-flash-next/DFlash2 /models/qwen3.8-flash-next/DFlash2-w8a8`. Ours has `model.safetensors` sha256 `6c3a1c2356bb350e6abbb402d0aaa9bf0e59ac4e7d858384acde74fb6a1df5df`.

Chat template: [`chat_template.jinja`](chat_template.jinja), the checkpoint's own plus the thinking switch (the same file as b70.7's).
