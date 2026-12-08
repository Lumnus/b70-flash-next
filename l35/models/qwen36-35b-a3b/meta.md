# Qwen3.6-35B-A3B on the l35 engine

Qwen3.6-35B-A3B is a hybrid MoE (30 GDN and 10 full-attention layers, 256 experts, top-8, about 3B active), served from Intel's mixed INT4 AutoRound checkpoint: the linears of attention, GDN and the shared expert run as W4A8 through oneDNN, the routed experts as int4 W4A16 through the XPU grouped GEMM. DFlash speculative decoding with 7 draft tokens. One preset: two cards, the full 262,144-token context, 16 slots.

On this engine every Qwen3.5/3.6 class on XPU loads upstream's eager model with breakable graphs (vllm #64687); model-level `torch.compile` is off for this family.

Aggregate output tok/s; single is one stream, max the highest aggregate measured, prose and code apart; prefill max is the highest prompt tok/s. "-" means no measurement. The context is 262,144 tokens.

| preset | cards | mode | KV size | single prose | single code | max prose | max code | prefill max |
|---|---|---|---|---|---|---|---|---|
| `q36-35b-l35-8` | 2 | dense | 1,028,942 | - | - | - | - | - |

Boot to ready: 216 s. Generation, tool calls and vision pass.

| | |
|---|---|
| weights | `Intel/Qwen3.6-35B-A3B-int4-mixed-AutoRound` @ `65f69c73f17488236c85c85211f6ba28d7106157`, into `/models/qwen3.6-35b-a3b/int4-mixed-autoround`; file list with object ids: [`weights.oid`](weights.oid) |
| drafter | `z-lab/Qwen3.6-35B-A3B-DFlash` @ `f181eece646affea2c38b2765f1aaa01a9734ccd` (Apache-2.0; [`drafter.oid`](drafter.oid)), into `/models/qwen3.6-35b-a3b/DFlash`; drafter attention on the XPU FlashAttention backend |
| preset | [`q36-35b-l35-8.args`](q36-35b-l35-8.args) · [`.env`](q36-35b-l35-8.env): TP 2, draft TP 2, 16 slots, 262,144, bf16 KV, 64 GiB host-RAM KV tier, cards 1 and 2, port 8001; vision on. The 27B preset uses the same cards and port: run one at a time |
| chat template | [`chat_template.jinja`](chat_template.jinja): the checkpoint's own template plus the thinking switch (off wins); no system text is added |
| sampling defaults | the model card's thinking-mode preset for precise coding: temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence 0; a request's own values win |
| engine switch | `VLLM_XPU_INC_WNA16_BACKEND=w4a8` |
| run | `l35/engine/serve.sh qwen36-35b-a3b q36-35b-l35-8` |
