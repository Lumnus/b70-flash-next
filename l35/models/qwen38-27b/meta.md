# Qwen3.8-27B on the l35 engine

Qwen3.8-27B is a dense hybrid model (GDN linear attention plus 16 full-attention layers), served from an INT4 AutoRound checkpoint run as W4A8 (oneDNN int4 × int8 on XMX for GEMMs of 512 rows and more), with DFlash2 speculative decoding (7 draft tokens). One preset: two cards, the full 262,144-token context, 8 slots.

On this engine every Qwen3.5/3.6 class on XPU loads upstream's eager model with breakable graphs (vllm #64687), and the 27B is one of them.

| | |
|---|---|
| weights | `devan-carlin/Qwen3.8-27B-int4-AutoRound` @ `5efb20f2396e8223c2832183c29db23998d7a147` (Apache-2.0; auto-round → INC, int4, group 128, symmetric), into `/models/qwen3.8-27b/int4-autoround`; file list with object ids: [`weights.oid`](weights.oid) |
| drafter | `incoai/Qwen3.8-27B-DFlash2` @ `015e795645c74b1a0eeef3b570031fb62e769bc5` (Apache-2.0; [`drafter.oid`](drafter.oid)), as published (bf16), into `/models/qwen3.8-27b/DFlash2`; drafter attention on `TRITON_ATTN` |
| preset | [`q38-27b-l35-8.args`](q38-27b-l35-8.args) · [`.env`](q38-27b-l35-8.env): TP 2, draft TP 2, 8 slots, 262,144, bf16 KV, 64 GiB host-RAM KV tier, cards 1 and 2, port 8001; vision on (the preset does not set `--language-model-only`). The 35B preset uses the same cards and port: run one at a time. Booted as `-8cz0` on the release tree in the old-model check of 2026-12-07 (READY 125 s, KV 368,319, generation, tool call and vision pass); the plain name is a field copy, not re-booted |
| chat template | [`chat_template.jinja`](chat_template.jinja): the checkpoint's own template plus the thinking switch (off wins); no system text is added |
| sampling defaults | temperature 0.7 (top_p / top_k from the checkpoint's generation config); a request's own values win |
| engine switch | `VLLM_XPU_INC_WNA16_BACKEND=w4a8` |
| run | `l35/engine/serve.sh qwen38-27b q38-27b-l35-8` |

## Numbers

Measured on our host (4× B70, the preset on cards 1 and 2), no other client on the engine in any row. Decode: 512 tokens, `ignore_eos`, thinking off, prose at temperature 0.7 and code at 0.

| | |
|---|---|
| decode, 1 stream, prose / code (tok/s) | PENDING (boot check) |
| 4 streams × 2K prompt, aggregate decode / prefill (tok/s) | PENDING (boot check) |
| prefill 32K, uncached (tok/s) | PENDING (boot check) |
| GPU KV tokens | PENDING (boot check) |
| weights per card | PENDING (boot check) |
| boot to ready | PENDING (boot check) |
| gates | PENDING (boot check: burst, burst with prefix-cache hits, structured output) |

Boot check on the release tree, not the full gate set (vLLM `34534f032e`, kernels k35h, 2 cards):

| | |
|---|---|
| boot to ready | 125 s |
| GPU KV tokens | 368,319 |
| generation, tool call, vision | pass, pass, pass |
| not run | burst, burst with prefix-cache hits, structured output, speed rows |

Against b70.7's 2-card preset on the 0.32 engine (one-stream prose about 94, prefill 32K 3,504): PENDING (the b70.8 comparison line). Two cold runs of one long prompt diverge at token 31 on this model, so a warm-against-cold prefix check has no exact floor to read against (PENDING: re-read on the release body).

