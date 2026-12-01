# b70-flash-next

vLLM serving for **Intel Arc Pro B70** cards (Xe2, 32 GB each): Qwen3.8-Flash-Next on 4 and 2 cards, with dense or sparse attention and an INT8 KV cache on every preset, and Qwen3.6-35B-A3B and Qwen3.8-27B on 2 cards. Everything runs from one engine tree, the `l35` line on vLLM's `v0.34.1rc0` release cut. Each preset is a set of switches on that tree: take the presets as they are, or compose your own from the same switches.

## Highlights

1. **W4A8 on the cards.** The Flash-Next INT8 presets run the experts as int4 weights with int8 activations on an Xe2 W4A8 grouped GEMM. Attention, linear attention, the shared expert and the head run W8A8.
2. **INT8 KV cache, per token and per head, on all six Flash-Next presets,** read natively by the decode and prefill kernels (no dequantised copy): 1,009,555 KV tokens on 4 cards at a 262,144-token context.
3. **Sparse attention (QSA)** over the same INT8 KV, for long prompts.
4. **DFlash2 speculative decoding**, 7 draft tokens, with an 8-bit drafter on the INT8 presets.
5. **Runtime control:** KV size, expert tiers, EPLB, drafter tokens and scheduler change while the engine serves, one step at a time; the engine never retunes itself.
6. **Repeatable sparse answers on request:** `VLLM_XPU_TOPK_DETERMINISTIC=1`, off by default.

## Presets

Flash-Next, DFlash2, 262,144-token context, INT8 KV on every preset. Thinking off, temperature 0.7, total tok/s, 512 tokens out. 4 cards at 16 slots, 2 cards at 4. The peak is the highest total decode on the preset over all shapes, code at temperature 0 included; the 16-stream and 16K cells read the highest aggregate on record at that shape. The rows and the engine body each was taken on are listed on the [model page](l35/models/qwen38-flash-next/meta.md#where-each-number-was-taken).

| preset | package | cards · slots | weights · attention · execution | decode, 1 / 4 / 8 / 16 streams | decode, 2K prompt, 16 streams | decode, 16K prompt, 16 streams | **peak decode** (streams) | prefill 32K / 128K | GPU KV (tokens) |
|---|---|---|---|---|---|---|---|---|---|
| **D8-8** | `qfn4-l35d8d-8` | 4 · 16 | W4A8 · dense · INT8 | 123 / 333 / 522 / 913 | 895 | 543 | **1,756** (12) | 7,755 / 5,925 | 1,009,555 |
| **S8-8** | `qfn4-l35s8d-8` | 4 · 16 | W4A8 · sparse · INT8 | 99 / 275 / 455 / 845 | 843–845 | 543 | **1,757** (16) | 5,818 / 5,420 | 931,145 |
| **D16-8** | `qfn4-l35d16d-8` | 4 · 16 | W4A16 · dense · BF16 | 110 / 304 / 474 / 725 | 859 | 543 | **1,746** (16) | 6,900 / 5,415 | 777,714 |
| **S16-8** | `qfn4-l35s16d-8` | 4 · 16 | W4A16 · sparse · BF16 | 107 / 256 / 430 / 727 | 802 | 543 | **1,757** (16) | 6,338 / 5,971 | 710,185 |
| **D8-8** | `qfn2-l35d8d-8` | 2 · 4 | W4A8 · dense · INT8 | 24 / 43 / — / — | — (4 slots) | — | **99** (4) | 2,901 / 2,450 | 1,124,891 |
| **S8-8** | `qfn2-l35s8d-8` | 2 · 4 | W4A8 · sparse · INT8 | 24 / 43 / — / — | — (4 slots) | — | **99** (4) | 2,901 / 2,450 | 621,994 |

**Where it starts degrading** (D8-8, 4 cards; same harness, all streams started together):

| prompt | peak total decode | reached at | per-stream decode falls below half of 1 stream at | queueing starts (TTFT p95 doubles) at |
|---|---|---|---|---|
| short | 1,756 | 12 streams | 12 streams | 17 streams (past the 16 slots) |
| 2K | 913 | 16 | 16 | 17 |
| 16K | 543 | 9 | 9 | 17 |

The names: D is dense and S sparse attention. 8 is INT8 execution on the W4A8 checkpoint; 16 is BF16 execution on Intel's W4A16 AutoRound weights. Every preset runs the INT8 KV cache. The INT8 presets need the W4A8 checkpoint ([model page](l35/models/qwen38-flash-next/meta.md#weights)); INT8 execution over the stock W4A16 weights is not part of this release. On 2 cards the release ships the W4A8 presets only: there the extra KV and the smaller weights decide.

Non-English prompts can draw stray Chinese characters from this model. Every preset masks them at sampling time; the mask turns off when the user's own latest message is in Chinese or asks for it ([details](l35/models/qwen38-flash-next/meta.md#chinese-characters)).

**Other models, 2 cards:**

| model | cards · slots | decode, 1 stream, prose / code | 4 streams × 2K: decode / prefill | prefill 32K | GPU KV (tokens) |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (Intel INT4 AutoRound, DFlash) | 2 · 16 | 148 / 419 | 675 / 7,409 | 10,921 | 1,136,433 |
| Qwen3.8-27B (AutoRound INT4 run as W4A8, DFlash2) | 2 · 8 | 92 / 186 | 394 / 3,532 | 3,433 | 406,138 |

## Run

Build the stack ([engine page](l35/README.md#build-and-run)), fetch the weights ([model page](l35/models/qwen38-flash-next/meta.md#weights)), then:

```bash
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn2-l35s8d-8
```

## More

1. [Engine page](l35/README.md): the engine, its stack, build and run.
2. [Model page](l35/models/qwen38-flash-next/meta.md): presets, every number and how it was measured, how to compose other modes. [Qwen3.6-35B-A3B](l35/models/qwen36-35b-a3b/meta.md) · [Qwen3.8-27B](l35/models/qwen38-27b/meta.md).
3. [Release notes](RELEASE-NOTES-l35.md) · [known limits](l35/docs/known-limits.md) · [stack](l35/docs/stack.md) · [provenance](l35/PROVENANCE.md) · [changelog](CHANGELOG.md) · [credits](docs/credits.md).
4. The engine code: [github.com/Lumnus/vllm](https://github.com/Lumnus/vllm/tree/l35), kernels: [github.com/Lumnus/vllm-xpu-kernels](https://github.com/Lumnus/vllm-xpu-kernels/tree/l35).
5. The b70.7 kit (vLLM 0.32, [`v0.32/`](v0.32/README.md)) and the l34 reference branch stay where they are.

Built on [vLLM](https://github.com/vllm-project/vllm) and [vllm-xpu-kernels](https://github.com/vllm-project/vllm-xpu-kernels), on zhaohb's Qwen4Exp XPU branch and on [wu1ff's B70 chain](https://github.com/wu1ff/B70-LLM-Controller), with work from the people named in [credits](docs/credits.md).

## License

Apache-2.0 (LICENSE). The vLLM and vllm-xpu-kernels changes modify Apache-2.0 code; third-party PRs keep their authorship. Model weights are not included and keep their own licenses. See NOTICE.
