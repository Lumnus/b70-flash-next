# Qwen3.8-Flash-Next

`Qwen4Exp`: a hybrid GDN/attention MoE with a QSA indexer, a PLE n-gram table and hyper-connections. Served here with DFlash2 speculative decoding (7 draft tokens) and an INT8 per-token, per-head KV cache on every preset.

## Presets

| preset | package | cards · slots · context | weights | attention | execution | drafter | PLE table | KV tier | files |
|---|---|---|---|---|---|---|---|---|---|
| D8-8 | `qfn4-l35d8d-8` | 4 · 16 · 262,144 | W4A8 (int4 experts, int8 activations; W8A8 elsewhere; INT8 head) | dense FlashAttention | INT8 | W8A8 | host RAM | 128 GiB | [`.args`](qfn4-l35d8d-8.args) · [`.env`](qfn4-l35d8d-8.env) |
| S8-8 | `qfn4-l35s8d-8` | 4 · 16 · 262,144 | W4A8, the QSA indexer projection to INT8 at load | sparse QSA | INT8 | W8A8 | host RAM | 128 GiB | [`.args`](qfn4-l35s8d-8.args) · [`.env`](qfn4-l35s8d-8.env) |
| D16-8 | `qfn4-l35d16d-8` | 4 · 16 · 262,144 | Intel W4A16 AutoRound, FP8 head | dense FlashAttention | BF16 | BF16 | host RAM | 128 GiB | [`.args`](qfn4-l35d16d-8.args) · [`.env`](qfn4-l35d16d-8.env) |
| S16-8 | `qfn4-l35s16d-8` | 4 · 16 · 262,144 | Intel W4A16 AutoRound, FP8 head | sparse QSA | BF16 | BF16 | host RAM | 128 GiB | [`.args`](qfn4-l35s16d-8.args) · [`.env`](qfn4-l35s16d-8.env) |
| S16-8, host tower | `qfn4-l35s16d-8cz2` | 4 · 16 · 262,144 | Intel W4A16 AutoRound, FP8 head | sparse QSA, vision tower on the host for the engine's lifetime | BF16 | BF16 | host RAM | 128 GiB | [`.args`](qfn4-l35s16d-8cz2.args) · [`.env`](qfn4-l35s16d-8cz2.env) |
| D8-8 | `qfn2-l35d8d-8` | 2 · 4 · 262,144 | W4A8 | dense FlashAttention | INT8 | W8A8 | NVMe | 8 GiB | [`.args`](qfn2-l35d8d-8.args) · [`.env`](qfn2-l35d8d-8.env) |
| S8-8 | `qfn2-l35s8d-8` | 2 · 4 · 262,144 | W4A8, the QSA indexer projection to INT8 at load | sparse QSA | INT8 | W8A8 | NVMe | 8 GiB | [`.args`](qfn2-l35s8d-8.args) · [`.env`](qfn2-l35s8d-8.env) |
| D8-8, one card (demo) | `qfn1-l35d8d-8cz0` | 1 · 2 · 65,536 | W4A8 | dense FlashAttention | INT8 | W8A8 | NVMe | none | [`.args`](qfn1-l35d8d-8cz0.args) · [`.env`](qfn1-l35d8d-8cz0.env) |

Every preset runs the INT8 KV cache. The 2-card presets hold 18 GiB of routed experts per card in host RAM (`--cpu-offload-gb 18 --cpu-offload-per-expert`), staged to the cards for prefill, with an expert store on local NVMe that is built at the first start. They run on cards 0 and 3. The one-card demo is the 2-card D8-8 on a single B70: the hot experts (about 128 of 512 rows per layer) stay on the card, 44 GiB of cold experts sit in pinned host RAM and are read over PCIe, the PLE table is read from NVMe through a 4 GiB row cache, the vision tower stays on the host and is never promoted, the context is 65,536 tokens at 2 slots, and `--gpu-memory-utilization 0.97` leaves about 0.9 GiB free. It reads the expert store a 2-card preset has built (`"build":"never"`) and listens on port 8003.

Where each preset was booted (each plain name is a field copy of the letter named here and is not re-booted: the paths, per-definition directories and ids changed, no flag did):

| preset | evidence |
|---|---|
| `qfn4-l35d8d-8` | booted as `-8cz1` in the second 4-card sign-off window, 2026-12-07: determinism check against the reference capture PASS, gates, speed rows (D8-8, HC down projection unfolded) |
| `qfn4-l35s8d-8` | booted as `-8cz0` in the first 4-card sign-off window, 2026-12-07: gates, speed rows |
| `qfn4-l35d16d-8` | booted as `-8cz0` in the first 4-card sign-off window, 2026-12-07: gates, speed rows |
| `qfn4-l35s16d-8` | booted as `-8cz0` in the first 4-card sign-off window, 2026-12-07: gates, speed rows (vision tower promoted by the gates' image requests) |
| `qfn4-l35s16d-8cz2` | booted under this name in the second 4-card sign-off window, 2026-12-07: the same body as S16-8 with the vision tower on the host; gates (vision rows), 2K × 16 decode 786.8 |
| `qfn2-l35d8d-8` | booted under this name on cards 0 and 3, 2026-12-07, after its letter `-8cz0`: READY 281 s, KV 1,134,273, gates 9/9, determinism check against the letter's capture PASS (8/8 token-for-token identical), 2K × 16 decode 69.2 (16 streams on 4 slots) |
| `qfn2-l35s8d-8` | booted under this name on cards 0 and 3, 2026-12-07: READY 311 s, KV 593,721, gates 9/9, 2K × 16 decode 64.1 (16 streams on 4 slots); no 2-card sparse determinism capture exists |
| `qfn1-l35d8d-8cz0` | PENDING (single-card demo boot): the 2-card body `-8cz0` edited to one card; numbers PENDING (single-card demo boot) |

## Composing other modes

Each preset is a list of switches on one tree. Dense or sparse, 8 or 16 and the card count are independent; the deltas between the shipped presets are:

1. **Dense to sparse:** drop `--attention-backend FLASH_ATTN` and the `--hf-overrides` that removes the indexer; `--attention-config` gains `"qsa_int8_dot":"qk_pv"`; add `--packed-kv-repeats-per-group 1`; on the INT8 presets the quantisation targets gain the indexer projection (`re:.*model\.layers\.\d+\.self_attn\.indexer\.index_qk_proj$` → `int8_per_channel`); 4 cards take a 4,800-token prefill chunk in place of 6,144.
2. **INT8 on W4A8 to BF16 on W4A16:** serve the Intel checkpoint; the quantisation targets become the head alone as FP8 (`{"weight":"fp8_per_channel_static","activation":null}`); the BF16 drafter; drop `VLLM_XPU_MOE_ENTRY_QUANT`, `VLLM_XPU_MOE_SHARED_IN_GATHER`, `VLLM_XPU_HC_UP_FUSED`, `VLLM_XPU_W4A8_FUSED_MOE` and `CCL_SYCL_ALLREDUCE_ARC`.
3. **4 cards to 2:** TP 2 and draft TP 2, `ZE_AFFINITY_MASK=0,3`, 4 slots, a 4,096-token prefill chunk, the 8 GiB KV tier, the PLE table from NVMe (`--engram-config` with `disk_offload`, a 4 GiB row cache and a row-state file), the expert host tier and expert store, an EPLB window of 300 with no redundant experts. The 2-card D8-8 and S8-8 carry `VLLM_XPU_MOE_ENTRY_QUANT` and `VLLM_XPU_MOE_SHARED_IN_GATHER`, which the l35 pack's 2-card preset dropped. For one card: TP 1 and draft TP 1, `ZE_AFFINITY_MASK=3`, 2 slots, a 65,536-token context, `--gpu-memory-utilization 0.97`, no host KV tier, 44 GiB of cold experts in host RAM, the vision tower on the host.
4. **Slots:** `--max-num-seqs N`, capture sizes every multiple of 8 through N × 8, then 256 / 512 / 1024.
5. **Sparse presets and the vision tower:** `--mm-encoder-host-towers dynamic` (the default) moves the vision tower onto the cards after two image requests and takes about 120,000 KV tokens with it on S16-8; `host` keeps it on the host for the engine's lifetime. S16-8 ships both ways: `qfn4-l35s16d-8` keeps `dynamic`, `qfn4-l35s16d-8cz2` sets `host`; the one-card demo also sets `host`.
6. **The HC down projection:** `VLLM_XPU_HC_DOWN_FOLD=1` folds it into the preceding step. D8-8 on 4 and on 2 cards, S8-8 on 2 cards, the 16 presets and the one-card demo leave it unset; S8-8 on 4 cards sets it, as its final definition does.
7. **Sparse top-k:** every sparse preset except the Qwen4 ones sets `VLLM_XPU_TOPK_DETERMINISTIC=0` explicitly; `1` gives repeatable sparse answers at the cost of the top-k step.

## Numbers

Measured on our host (AMD EPYC 7402, 256 GB, 4× B70; Linux 6.18.63 `xe`, GuC 70.72.1, compute-runtime 26.40.40196.8 + IGC 2.42.6), each preset as shipped with the Han mask on. No other client on the engine in any speed row. Total tok/s, thinking off, `ignore_eos`, 512 tokens out, all streams started together. 4 cards at 16 slots, 2 cards at 4 slots on cards 0+3. Where each row was taken: [provenance](../../PROVENANCE.md).

### Peak throughput and where it degrades

**Peak** is the highest total decode over the concurrency ladder; **saturation** is the last rung after which one more adds under 10 %; the **knee** is the first concurrency where per-stream decode falls below half its 1-stream value, or where time-to-first-token p95 more than doubles in one rung.

| preset | prompt | peak total decode (streams) | saturation | knee | prefill at peak |
|---|---|---|---|---|---|
| D8-8, 4 cards | short / 2K / 16K | 1,616 (12), code ladder to 12 streams; PENDING (16 streams) / PENDING / PENDING | PENDING | PENDING | PENDING |
| S8-8, 4 cards | short / 2K / 16K | PENDING / PENDING / PENDING | PENDING | PENDING | PENDING |
| D16-8, 4 cards | short / 2K / 16K | PENDING / PENDING / PENDING | PENDING | PENDING | PENDING |
| S16-8, 4 cards | short / 2K / 16K | PENDING / PENDING / PENDING | PENDING | PENDING | PENDING |
| D8-8, 2 cards | short / 2K | PENDING / PENDING | PENDING | PENDING | PENDING |
| S8-8, 2 cards | short / 2K | PENDING / PENDING | PENDING | PENDING | PENDING |

### Temperature 0.7

| | D8-8, 4 cards | S8-8, 4 cards | D16-8, 4 cards | S16-8, 4 cards | D8-8, 2 cards | S8-8, 2 cards |
|---|---|---|---|---|---|---|
| short prompt, 1 / 4 / 8 / 12 / 16 streams | 126.6 / 361 / 563 / 685 / PENDING | 115.7 / PENDING | 110.8 / PENDING | 113.1 / PENDING | PENDING | PENDING |
| 2K prompt, 8 / 12 / 16 streams | PENDING / PENDING / **898.4** | PENDING / PENDING / 841.1 | PENDING / PENDING / 844.6 | PENDING / PENDING / PENDING (S16-8 vision-tower setting: 677.5 or 786.8) | 16 streams on 4 slots: 69.2 (68.2 / 69.1 / 70.2) | 16 streams on 4 slots: 64.1 (69.7 / 64.8 / 57.9) |
| prefill while 16 streams load (2K prompt) | PENDING | PENDING | PENDING | PENDING | — | — |
| 16K prompt, 4 / 8 / 16 streams | PENDING | PENDING | PENDING | PENDING | — | — |

D8-8's 1-stream cell is the single-stream client; its 4, 8 and 12 stream cells are the concurrency ladder.

### Temperature 0

| | D8-8, 4 cards | S8-8, 4 cards | D16-8, 4 cards | S16-8, 4 cards | D8-8, 2 cards | S8-8, 2 cards |
|---|---|---|---|---|---|---|
| code, 1 stream, after a 21K-token context | 231.6 | 255.0 | 213.5 | 224.9 | PENDING | PENDING |
| code, 1 stream | 294.1 | 273.1 | 252.2 | 250.9 | PENDING | PENDING |
| code, 1 / 4 / 8 / 12 / 16 streams | 291 / 862 / 1,345 / 1,616 / PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

### Independent of temperature

| | D8-8, 4 cards | S8-8, 4 cards | D16-8, 4 cards | S16-8, 4 cards | D8-8, 2 cards | S8-8, 2 cards |
|---|---|---|---|---|---|---|
| prefill 32K / 128K, uncached | 7,529 / 5,952 | 6,780 / 6,382 | 7,030 / 5,620 | 6,298 / 5,952 | PENDING | PENDING |
| GPU KV tokens | 1,003,328 | 901,061 | 749,694 | PENDING (S16-8 vision-tower setting: 659,872 at boot, 540,056 once the tower has moved; 660,391 tower on host) | 1,134,273 | 593,721 |
| burst · burst with prefix hits | 0/186 · 0/267 | 0/186 · 0/267 | 0/186 · 0/267 | 0/186 · 0/267 | 0/186 · 0/267 | 0/186 · 0/267 |
| structured output · vision | pass · pass | pass · pass | pass · pass | pass · pass | pass · pass | pass · pass |
| needles | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 |
| cold against warm prefix restore (41.5K prompt, 1,600 tokens out) | identical | two cold runs differ from each other | two cold runs differ from each other | two cold runs differ from each other | PENDING | PENDING |

1. **Quality,** thinking on (medium), temperature 0, MMLU-300 / TruthfulQA-MC1-200: PENDING (the release body). The l35 pack's D8-8 body read 0.927 / 0.895 and S8-8 0.920 / 0.885; W4A8 against Intel's W4A16 AutoRound on the same engine read level (0.923 / 0.885 against 0.920 / 0.880). This covers knowledge, truthfulness and looping; agentic and long-context ability are separate questions.
2. **One-stream output across bodies.** D8-8's token compare is 8/8 identical at one stream against the preceding body's capture, D16-8's 8/8; S8-8 7 of 8 identical, the eighth a near-tie; S16-8 0 of 8 identical, 7 of them near-ties.
3. **Execution that is not run-to-run deterministic.** On D16-8, S16-8 and S8-8, two cold runs of the same prompt diverge within the first tokens, so their prefix-restore row is read against the spread of two cold runs; D8-8 repeats exactly at one stream.
4. **Drafter acceptance follows the text:** about 1.3 accepted tokens per draft on prose and 4.5 on code on D8-8 (7 draft tokens).

### Where each number was taken

Each row is the latest measurement on the preset's own body. Totals are client-side aggregates.

1. **D8-8, 4 cards** (`qfn4-l35d8d-8`, HC down projection unfolded): every row on one body (vLLM `8b5c7c4e0f`, kernels `611481e14f`), 2026-12-07: 2K × 16 decode 898.4 (three runs: 897.2 / 910.2 / 887.8), 32K 7,529, 131K 5,952, 1 stream 126.6 prose and 294.1 code, code after 21K 231.6, the concurrency ladder (best of two reps), KV 1,003,328 from the boot line. Speed rows carried no foreign requests; the det capture and the gates each carried a few, and are read as gates, not as speeds.
2. **S8-8, 4 cards:** one body (as above), 2026-12-07, one run each; 2K × 16 decode 841.1 (851 / 825 / 848).
3. **D16-8, 4 cards:** same; 2K × 16 decode 844.6 (855 / 828 / 850).
4. **S16-8, 4 cards:** same; 2K × 16 decode 677.5 (667 / 689 / 677) with the vision tower moved onto the cards by the gates' image requests, 786.8 (767 / 799 / 795) with the tower on the host.
5. **D8-8 and S8-8, 2 cards:** each booted under its own name on cards 0 and 3, 2026-12-07, on the same tree and kernels: boot-line KV (1,134,273 and 593,721), the gate suite (burst 0/186, burst with prefix hits 0/267, structured output 36 + 18, vision, needles 9/9 on both) and 2K × 16 decode over three runs (D8-8 69.2: 68.2 / 69.1 / 70.2; S8-8 64.1: 69.7 / 64.8 / 57.9), 16 streams started together on 4 slots, 12 of them queued; the sparse preset is within the 10 % noise of the dense one at this shape and pays at long context, which this row does not measure. Free memory per card after the gates and speed rows: 1.58 / 1.71 GiB (S8-8), 1.65 / 1.80 GiB (D8-8). PENDING (decode ladder and prefill rows on 2 cards).
   PENDING (single-card demo boot): every number of `qfn1-l35d8d-8cz0`.
6. **16K prompt and the 16K cells:** PENDING (the l35 pack's cells were taken engine-side under live agent load, and are not carried to this release).
7. **Peak:** the highest total decode of any shape on the preset's row set, reached at the stated streams. **Saturation:** the 16-slot cap, or the stated running count on the 16K row. **Knee:** the first stream count where per-stream decode is below half of 1 stream, from the rows above.

## Chinese characters

Qwen3.8-Flash-Next can emit Han characters into answers to non-English prompts, on every precision we run, and more on long agentic contexts than on short prompts. `B70_CJK_MASK=1`, set in every preset, removes them where the target logits are computed, so speculative verification reads the masked logits too.

1. **When it applies:** `B70_CJK_MASK_DEFAULT=auto`. The mask turns off for a request when the user's own latest message (after agent-injected blocks are cut) carries Han or asks for Chinese; earlier turns and system turns do not count. `cjk_mask` in the request (top level or `vllm_xargs`) wins either way.
2. **What it masks:** 55,659 of 248,320 token ids on this tokenizer (55,328 Han, 331 partial sequences). Kana stays. About 3,100 rare code points (Ext-A and compatibility ideographs) remain reachable through byte tokens.
3. **What it does not do:** it cures Han only. Latin words inside non-English answers come from the model. With the mask on, a legitimate Chinese gloss in a non-Chinese conversation is masked too; send `cjk_mask: false` when you want those.

## Weights

1. **W4A8** (D8-8 and S8-8, 4 and 2 cards): `Qwen3.8-Flash-Next-W4A8-AutoRound`: Qwen3.8-Flash-Next (`Qwen/Qwen3.8-Flash-Next` revision `de4b8e4`) with AutoRound-calibrated W4A8 experts, W8A8 dense layers and an INT8 head, into `/models/qwen3.8-flash-next/Qwen3.8-Flash-Next-W4A8-AutoRound`. Download: PENDING (Hugging Face upload, `Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound`). Its `MANIFEST.sha256` (29 own files, 31 unchanged shards from the base) has sha256 `0f62a5a8699dde502f7973d2263a1db5be8b711614b6f1e4cf1030e28a3f7ab8`.
2. **Intel AutoRound** (D16-8 and S16-8): `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` @ `4c67bf68`, into `/models/qwen3.8-flash-next/W4A16-AutoRound`.
3. **The INT8 PLE table** (every preset): built from devan-carlin's `ple_table_qwen4exp.pt` (`devan-carlin/Qwen3.8-Flash-Next-W4A16` @ `40b8f18d`) with `tools/build_int8_ple.py build` ([docs/ple-int8.md](../../../docs/ple-int8.md)), into `/models/qwen3.8-flash-next/int8-ple/`. Ours: `ple_ngram_int8_rowscale.safetensors`, 52,480,256,280 bytes, sha256 `76427c71e45bfd4cf0815b2c6d63bf00a280515b561faac74ebf29e7e9db384c`.
4. **The drafter:** `incoai/Qwen3.8-Flash-Next-DFlash2` @ `a22a1744`, into `/models/qwen3.8-flash-next/DFlash2` (BF16 presets).
5. **The W8A8 drafter** (INT8 presets): `python3 v0.32/models/qwen38-27b/quantize_dflash2_w8a8.py /models/qwen3.8-flash-next/DFlash2 /models/qwen3.8-flash-next/DFlash2-w8a8`. Ours has `model.safetensors` sha256 `6c3a1c2356bb350e6abbb402d0aaa9bf0e59ac4e7d858384acde74fb6a1df5df`. (The drafter used for the b70.8 rows is `qfn-dflash2-incoai-a22a174-w8a8`, the same recipe; PENDING: its sha256 against this line.)

Chat template: [`chat_template.jinja`](chat_template.jinja), the checkpoint's own plus the thinking switch (the same file as b70.7's).

