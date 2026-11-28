# Qwen3.8-27B on the l35 engine

Qwen3.8-27B is a dense hybrid model (GDN linear attention plus 16 full-attention layers), served from an INT4 AutoRound checkpoint run as W4A8 (oneDNN int4 × int8 on XMX for GEMMs of 512 rows and more), with DFlash2 speculative decoding (7 draft tokens). One preset: two cards, the full 262,144-token context, 8 slots.

On this engine every Qwen3.5/3.6 class on XPU loads upstream's eager model with breakable graphs (vllm #64687), and the 27B is one of them.

| | |
|---|---|
| weights | `devan-carlin/Qwen3.8-27B-int4-AutoRound` @ `5efb20f2396e8223c2832183c29db23998d7a147` (Apache-2.0; auto-round → INC, int4, group 128, symmetric), into `/models/qwen3.8-27b/int4-autoround`; file list with object ids: [`weights.oid`](weights.oid) |
| drafter | `incoai/Qwen3.8-27B-DFlash2` @ `015e795645c74b1a0eeef3b570031fb62e769bc5` (Apache-2.0; [`drafter.oid`](drafter.oid)), as published (bf16), into `/models/qwen3.8-27b/DFlash2`; drafter attention on `TRITON_ATTN` |
| preset | [`preset-2card.args`](preset-2card.args) · [`.env`](preset-2card.env): TP 2, draft TP 2, 8 slots, 262,144, bf16 KV, 64 GiB host-RAM KV tier, cards 1 and 2, port 8001 (beside the 35B on cards 0 and 3) |
| chat template | [`chat_template.jinja`](chat_template.jinja): the checkpoint's own template plus the thinking switch (off wins); no system text is added |
| sampling defaults | temperature 0.7 (top_p / top_k from the checkpoint's generation config); a request's own values win |
| engine switch | `VLLM_XPU_INC_WNA16_BACKEND=w4a8` |
| run | `l35/engine/serve.sh qwen38-27b preset-2card` |

## Numbers

Measured on our host (4× B70, the preset on cards 1 and 2), no other client on the engine in any row. Decode: 512 tokens, `ignore_eos`, thinking off, prose at temperature 0.7, code at 0.

| | |
|---|---|
| decode, 1 stream, prose / code (tok/s) | 92 / 186 (drafter accepted for 1.5 of 7 tokens on prose, 4.0 on code) |
| 4 streams × 2K prompt, aggregate decode / prefill (tok/s) | 394 / 3,532 |
| prefill 32K, uncached (tok/s) | 3,433 (time to first token 9.5 s) |
| GPU KV tokens | 406,138 (1.55 full 262K requests) |
| weights per card | 10.82 GiB |
| boot to ready | 141 s |
| gates | burst 0/186; burst with prefix-cache hits 0/267; structured output 36 + 18 plain |

Against b70.7's 2-card preset on the 0.32 engine: one-stream prose 92 against ~94, prefill 32K 3,433 against 3,504. Two cold runs of one long prompt diverge at token 31 on this model, so a warm-against-cold prefix check has no exact floor to read against.
