# Qwen3.6-35B-A3B on the l35 engine

Qwen3.6-35B-A3B is a hybrid MoE (30 GDN and 10 full-attention layers, 256 experts, top-8, about 3B active), served from Intel's mixed INT4 AutoRound checkpoint: the linears of attention, GDN and the shared expert run as W4A8 through oneDNN, the routed experts as int4 W4A16 through the XPU grouped GEMM. DFlash speculative decoding with 7 draft tokens. One preset: two cards, the full 262,144-token context, 16 slots.

On this engine every Qwen3.5/3.6 class on XPU loads upstream's eager model with breakable graphs (vllm #64687); model-level `torch.compile` is off for this family.

| | |
|---|---|
| weights | `Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound` @ `65f69c73f17488236c85c85211f6ba28d7106157`, into `/models/qwen3.6-35b-a3b/int4-mixed-autoround`; file list with object ids: [`weights.oid`](weights.oid) |
| drafter | `z-lab/Qwen3.6-35B-A3B-DFlash` @ `f181eece646affea2c38b2765f1aaa01a9734ccd` (Apache-2.0; [`drafter.oid`](drafter.oid)), into `/models/qwen3.6-35b-a3b/DFlash`; drafter attention on the XPU FlashAttention backend |
| preset | [`q36-35b-l35-8.args`](q36-35b-l35-8.args) · [`.env`](q36-35b-l35-8.env): TP 2, draft TP 2, 16 slots, 262,144, bf16 KV, 64 GiB host-RAM KV tier, cards 1 and 2, port 8001; vision on (the preset does not set `--language-model-only`). The 27B preset uses the same cards and port: run one at a time. Booted as `-8cz0` on the release tree in the old-model check of 2026-12-07 (READY 216 s, KV 1,028,942, generation, tool call and vision pass); the plain name is a field copy, not re-booted |
| chat template | [`chat_template.jinja`](chat_template.jinja): the checkpoint's own template plus the thinking switch (off wins); no system text is added |
| sampling defaults | the model card's thinking-mode preset for precise coding: temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence 0; a request's own values win |
| engine switch | `VLLM_XPU_INC_WNA16_BACKEND=w4a8` |
| run | `l35/engine/serve.sh qwen36-35b-a3b q36-35b-l35-8` |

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
| gates | PENDING (boot check: burst, burst with prefix-cache hits, structured output, warm against cold prefix cache) |

Boot check on the release tree, not the full gate set (vLLM `34534f032e`, kernels k35h, 2 cards):

| | |
|---|---|
| boot to ready | 216 s |
| GPU KV tokens | 1,028,942 |
| generation, tool call, vision | pass, pass, pass |
| not run | burst, burst with prefix-cache hits, structured output, speed rows |

Against b70.7's 2-card preset on the 0.32 engine (code at one stream 376, prefill 32K 9,997, KV 1,060,309, one-stream prose 152–168): PENDING (the b70.8 comparison line).

