# Qwen3.8-Flash-Next

`Qwen4Exp`: a hybrid GDN/attention MoE with a QSA indexer, a PLE n-gram table and hyper-connections. Served here with DFlash2 speculative decoding (7 draft tokens) and an INT8 per-token, per-head KV cache on every preset.

## Presets

Aggregate output tok/s. Single is one stream; max is the highest aggregate measured on the preset at any number of streams. Prose is an essay prompt and code a Python-module prompt: speculative decoding accepts far more draft tokens on code, so the two differ a lot. KV size is the GPU KV cache in tokens, prefill max the highest prompt tok/s on a 32K or 131K prompt. "-" means no measurement. The context is 262,144 tokens, and 65,536 on the one-card demo.

| preset | cards | mode | KV size | single prose | single code | max prose | max code | prefill max | files |
|---|---|---|---|---|---|---|---|---|---|
| `qfn4-l35d8d-8` | 4 | dense, INT8 | 1,003,328 | 130 | 276 | 685 | 1,870 | 7,529 | [`.args`](qfn4-l35d8d-8.args) · [`.env`](qfn4-l35d8d-8.env) |
| `qfn4-l35s8d-8` | 4 | sparse, INT8 | 901,061 | 116 | 273 | 659 | 1,555 | 6,780 | [`.args`](qfn4-l35s8d-8.args) · [`.env`](qfn4-l35s8d-8.env) |
| `qfn4-l35d16d-8` | 4 | dense, BF16 | 749,694 | 111 | 251 | - | 1,735 | 7,030 | [`.args`](qfn4-l35d16d-8.args) · [`.env`](qfn4-l35d16d-8.env) |
| `qfn4-l35s16d-8` | 4 | sparse, BF16 | 659,872 | 113 | 251 | 640 | 1,507 | 6,298 | [`.args`](qfn4-l35s16d-8.args) · [`.env`](qfn4-l35s16d-8.env) |
| `qfn4-l35s16d-8h` | 4 | sparse, BF16, vision on CPU | 660,391 | - | - | - | - | 6,269 | [`.args`](qfn4-l35s16d-8h.args) · [`.env`](qfn4-l35s16d-8h.env) |
| `qfn2-l35d8d-8` | 2 | dense, INT8 | 1,104,144 | 25.6 | 56.3 | 42.6 | 100.9 | 2,752 | [`.args`](qfn2-l35d8d-8.args) · [`.env`](qfn2-l35d8d-8.env) |
| `qfn2-l35s8d-8` | 2 | sparse, INT8 | 593,721 | - | - | - | - | - | [`.args`](qfn2-l35s8d-8.args) · [`.env`](qfn2-l35s8d-8.env) |
| `qfn1-l35d8d-8` | 1 | dense, INT8, demo | 101,888 | 12.6 | 24.2 | 12.6 | 32.5 | 1,465 | [`.args`](qfn1-l35d8d-8.args) · [`.env`](qfn1-l35d8d-8.env) |

| preset | weights | drafter | PLE table | KV tier | GPU KV (tokens) |
|---|---|---|---|---|---|
| `qfn4-l35d8d-8` | W4A8 (int4 experts, int8 activations; W8A8 elsewhere; INT8 head) | W8A8 | host RAM | 128 GiB | 1,003,328 |
| `qfn4-l35s8d-8` | W4A8, the QSA indexer projection to INT8 at load | W8A8 | host RAM | 128 GiB | 901,061 |
| `qfn4-l35d16d-8` | Intel W4A16 AutoRound, FP8 head | BF16 | host RAM | 128 GiB | 749,694 |
| `qfn4-l35s16d-8` | Intel W4A16 AutoRound, FP8 head | BF16 | host RAM | 128 GiB | 659,872 |
| `qfn4-l35s16d-8h` | Intel W4A16 AutoRound, FP8 head | BF16 | host RAM | 128 GiB | 660,391 |
| `qfn2-l35d8d-8` | W4A8 | W8A8 | NVMe | 8 GiB | 1,104,144 |
| `qfn2-l35s8d-8` | W4A8, the QSA indexer projection to INT8 at load | W8A8 | NVMe | 8 GiB | 593,721 |
| `qfn1-l35d8d-8` | W4A8 | W8A8 | NVMe | none | 101,888 |

Every preset runs the INT8 KV cache. The 2-card presets hold 18 GiB of routed experts per card in host RAM (`--cpu-offload-gb 18 --cpu-offload-per-expert`), staged to the cards for prefill, with an expert store on local NVMe that is built at the first start. They run on cards 0 and 3. The one-card demo is the 2-card D8-8 on a single B70: the hot experts (about 128 of 512 rows per layer) stay on the card, 44 GiB of cold experts sit in pinned host RAM and are read over PCIe, the PLE table is read from NVMe through a 4 GiB row cache, the vision tower stays on the host, the context is 65,536 tokens at 2 slots, and `--gpu-memory-utilization 0.97`. It reads the expert store a 2-card preset has built and listens on port 8003.

## Composing other modes

Each preset is a list of switches on one tree. Dense or sparse, 8 or 16 and the card count are independent; the deltas between the shipped presets are:

1. **Dense to sparse:** drop `--attention-backend FLASH_ATTN` and the `--hf-overrides` that removes the indexer; `--attention-config` gains `"qsa_int8_dot":"qk_pv"`; add `--packed-kv-repeats-per-group 1`; on the INT8 presets the quantisation targets gain the indexer projection (`re:.*model\.layers\.\d+\.self_attn\.indexer\.index_qk_proj$` → `int8_per_channel`); 4 cards take a 4,800-token prefill chunk in place of 6,144.
2. **INT8 on W4A8 to BF16 on W4A16:** serve the Intel checkpoint; the quantisation targets become the head alone as FP8 (`{"weight":"fp8_per_channel_static","activation":null}`); the BF16 drafter; drop `VLLM_XPU_MOE_ENTRY_QUANT`, `VLLM_XPU_MOE_SHARED_IN_GATHER`, `VLLM_XPU_HC_UP_FUSED`, `VLLM_XPU_W4A8_FUSED_MOE` and `CCL_SYCL_ALLREDUCE_ARC`.
3. **4 cards to 2:** TP 2 and draft TP 2, `ZE_AFFINITY_MASK=0,3`, 4 slots, a 4,096-token prefill chunk, the 8 GiB KV tier, the PLE table from NVMe (`--engram-config` with `disk_offload`, a 4 GiB row cache and a row-state file), the expert host tier and expert store, an EPLB window of 300 with no redundant experts. For one card: TP 1 and draft TP 1, `ZE_AFFINITY_MASK=3`, 2 slots, a 65,536-token context, `--gpu-memory-utilization 0.97`, no host KV tier, 44 GiB of cold experts in host RAM, the vision tower on the host.
4. **Slots:** `--max-num-seqs N`, capture sizes every multiple of 8 through N × 8, then 256 / 512 / 1024.
5. **Sparse presets and the vision tower:** `--mm-encoder-host-towers dynamic` (the default) moves the vision tower onto the cards after two image requests and takes about 120,000 KV tokens with it on S16-8; `host` keeps it on the CPU for the engine's lifetime. S16-8 ships both ways: `qfn4-l35s16d-8` keeps `dynamic`, `qfn4-l35s16d-8h` sets `host`; the one-card demo also sets `host`.
6. **The HC down projection:** `VLLM_XPU_HC_DOWN_FOLD=1` folds it into the preceding step. D8-8 on 4 and on 2 cards, S8-8 on 2 cards, the 16 presets and the one-card demo leave it unset; S8-8 on 4 cards sets it.
7. **Sparse top-k:** every sparse preset except the Qwen4 ones sets `VLLM_XPU_TOPK_DETERMINISTIC=0` explicitly; `1` gives repeatable sparse answers at the cost of the top-k step.

## Checks

Every 4-card and 2-card preset passes the gate suite: burst and burst with prefix hits (0 bad of 186 and 267), structured output, vision and needles 9/9.

## Chinese characters

Qwen3.8-Flash-Next can emit Han characters into answers to non-English prompts, on every precision we run, and more on long agentic contexts than on short prompts. `B70_CJK_MASK=1`, set in every preset, removes them where the target logits are computed, so speculative verification reads the masked logits too.

1. **When it applies:** `B70_CJK_MASK_DEFAULT=auto`. The mask turns off for a request when the user's own latest message (after agent-injected blocks are cut) carries Han or asks for Chinese; earlier turns and system turns do not count. `cjk_mask` in the request (top level or `vllm_xargs`) wins either way.
2. **What it masks:** 55,659 of 248,320 token ids on this tokenizer (55,328 Han, 331 partial sequences). Kana stays. About 3,100 rare code points (Ext-A and compatibility ideographs) remain reachable through byte tokens.
3. **What it does not do:** it cures Han only. Latin words inside non-English answers come from the model. With the mask on, a legitimate Chinese gloss in a non-Chinese conversation is masked too; send `cjk_mask: false` when you want those.

## Weights

1. **W4A8** (D8-8 and S8-8, 4 and 2 cards): `Qwen3.8-Flash-Next-W4A8-AutoRound`: Qwen3.8-Flash-Next (`Qwen/Qwen3.8-Flash-Next` revision `de4b8e4`) with AutoRound-calibrated W4A8 experts, W8A8 dense layers and an INT8 head, into `/models/qwen3.8-flash-next/Qwen3.8-Flash-Next-W4A8-AutoRound`. Hugging Face: `Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound`. Tag `v2` (`main`) carries the INT8 PLE table only, about 127 GB; `v1` is the same weights with the standard BF16 table. Its `MANIFEST.sha256` lists every file.
2. **Intel AutoRound** (D16-8 and S16-8): `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` @ `4c67bf68`, into `/models/qwen3.8-flash-next/W4A16-AutoRound`.
3. **The INT8 PLE table** (every preset): `ple_ngram_int8_rowscale.safetensors` in [`Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound`](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound), linked into `/models/qwen3.8-flash-next/int8-ple/` ([INSTALL](../../../INSTALL.md#6-weights)); 52,480,256,280 bytes, sha256 `76427c71e45bfd4cf0815b2c6d63bf00a280515b561faac74ebf29e7e9db384c`. It is built from the model's standard BF16 table, and you can build it yourself ([docs/ple-int8.md](../../../docs/ple-int8.md)).
4. **The drafter:** `incoai/Qwen3.8-Flash-Next-DFlash2` @ `a22a1744`, into `/models/qwen3.8-flash-next/DFlash2` (BF16 presets).
5. **The W8A8 drafter** (INT8 presets): download [`Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8`](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8) into `/models/qwen3.8-flash-next/DFlash2-w8a8`, or build it: `python3 v0.32/models/qwen38-27b/quantize_dflash2_w8a8.py /models/qwen3.8-flash-next/DFlash2 /models/qwen3.8-flash-next/DFlash2-w8a8`. Ours has `model.safetensors` sha256 `6c3a1c2356bb350e6abbb402d0aaa9bf0e59ac4e7d858384acde74fb6a1df5df`.

Chat template: [`chat_template.jinja`](chat_template.jinja), the checkpoint's own plus the thinking switch (the same file as b70.7's).
