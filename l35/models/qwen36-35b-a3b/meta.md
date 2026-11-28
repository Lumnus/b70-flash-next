# Qwen3.6-35B-A3B on the l35 engine

Qwen3.6-35B-A3B is a hybrid MoE (30 GDN and 10 full-attention layers, 256 experts, top-8, about 3B active), served from Intel's mixed INT4 AutoRound checkpoint: the linears of attention, GDN and the shared expert run as W4A8 through oneDNN, the routed experts as int4 W4A16 through the XPU grouped GEMM. DFlash speculative decoding with 7 draft tokens. One preset: two cards, the full 262,144-token context, 16 slots.

On this engine every Qwen3.5/3.6 class on XPU loads upstream's eager model with breakable graphs (vllm #64687); model-level `torch.compile` is off for this family.

| | |
|---|---|
| weights | `Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound` @ `65f69c73f17488236c85c85211f6ba28d7106157`, into `/models/qwen3.6-35b-a3b/int4-mixed-autoround`; file list with object ids: [`weights.oid`](weights.oid) |
| drafter | `z-lab/Qwen3.6-35B-A3B-DFlash` @ `f181eece646affea2c38b2765f1aaa01a9734ccd` (Apache-2.0; [`drafter.oid`](drafter.oid)), into `/models/qwen3.6-35b-a3b/DFlash`; drafter attention on the XPU FlashAttention backend |
| preset | [`preset-2card.args`](preset-2card.args) · [`.env`](preset-2card.env): TP 2, draft TP 2, 16 slots, 262,144, bf16 KV, 64 GiB host-RAM KV tier, cards 0 and 3, port 8000 |
| chat template | [`chat_template.jinja`](chat_template.jinja): the checkpoint's own template plus the thinking switch (off wins); no system text is added |
| sampling defaults | the model card's thinking-mode preset for precise coding: temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence 0; a request's own values win |
| engine switch | `VLLM_XPU_INC_WNA16_BACKEND=w4a8` |
| run | `l35/engine/serve.sh qwen36-35b-a3b preset-2card` |

## Numbers

Measured on our host (4× B70, the preset on cards 0 and 3), no other client on the engine in any row. Decode: 512 tokens, `ignore_eos`, thinking off, prose at temperature 0.7, code at 0.

| | |
|---|---|
| decode, 1 stream, prose / code (tok/s) | 148 / 419 (drafter accepted for 1.0–1.1 of 7 tokens on prose, 4.8 on code) |
| 4 streams × 2K prompt, aggregate decode / prefill (tok/s) | 675 / 7,409 |
| prefill 32K, uncached (tok/s) | 10,921 (time to first token 3.0 s) |
| GPU KV tokens | 1,136,433 (4.3 full 262K requests) |
| weights per card | 9.97 GiB |
| boot to ready | 160 s with a fresh Triton cache |
| gates | burst 0/186; burst with prefix-cache hits 0/267; structured output 36 + 18 plain; warm against cold prefix cache (41.5K prompt, 1,600 tokens out): identical over 160/160 |

Against b70.7's 2-card preset on the 0.32 engine: code at one stream 419 against 376, prefill 32K 10,921 against 9,997, KV 1,136,433 against 1,060,309; one-stream prose 148 against 152–168.
