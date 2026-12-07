# b70-flash-next

vLLM serving for **Intel Arc Pro B70** cards (Xe2, 32 GB each): Qwen3.8-Flash-Next on 4 and 2 cards (and a one-card demo), with dense or sparse attention and an INT8 KV cache on every preset, and Qwen3.6-35B-A3B and Qwen3.8-27B on 2 cards and Qwen4-35B-A3B on 2 cards and on one. Everything runs from one engine tree, the `l35` line on vLLM's `v0.35.0rc2`. This is release **0.35.0rc2-b70.8**. Each preset is a set of switches on that tree: take the presets as they are, or compose your own from the same switches.

## Highlights

1. **W4A8 on the cards.** The Flash-Next INT8 presets run the experts as int4 weights with int8 activations on an Xe2 W4A8 grouped GEMM. Attention, linear attention, the shared expert and the head run W8A8.
2. **INT8 KV cache, per token and per head, on every Flash-Next preset,** read natively by the decode and prefill kernels (no dequantised copy): 1,003,328 KV tokens on 4 cards at a 262,144-token context (b70.7: 678,259).
3. **Sparse attention (QSA)** over the same INT8 KV, for long prompts.
4. **DFlash2 speculative decoding**, 7 draft tokens, with an 8-bit drafter on the INT8 presets.
5. **Qwen4-35B-A3B** on 2 cards and on one card, dense and sparse: a W4A8 AutoRound-200 checkpoint with a W8A8 DFlash2 drafter, four presets ([model page](l35/models/qwen4-35b-a3b/meta.md)); the 1-card sparse preset is a fallback.
6. **Runtime control:** KV size, expert tiers, EPLB, drafter tokens and scheduler change while the engine serves, one step at a time; the engine never retunes itself.
7. **Repeatable sparse answers on request:** `VLLM_XPU_TOPK_DETERMINISTIC=1`, off by default.

## Presets

Flash-Next, DFlash2, 262,144-token context, INT8 KV on every preset. Thinking off, temperature 0.7, total tok/s, 512 tokens out. 4 cards at 16 slots, 2 cards at 4. The peak is the highest total decode on the preset over all shapes, code at temperature 0 included. The rows and the engine body each was taken on are listed on the [model page](l35/models/qwen38-flash-next/meta.md#where-each-number-was-taken).

| preset | package | cards · slots | weights · attention · execution | decode, 1 / 4 / 8 / 16 streams | decode, 2K prompt, 16 streams | decode, 16K prompt, 16 streams | **peak decode** (streams) | prefill 32K / 128K | GPU KV (tokens) |
|---|---|---|---|---|---|---|---|---|---|
| **D8-8** | `qfn4-l35d8d-8` | 4 · 16 | W4A8 · dense · INT8 | 126.6 / 361 / 563 / PENDING (16 streams, short prompt) | 898.4 | PENDING (clean-traffic 16K row) | **1,616** (12); PENDING (16-stream code row) | 7,529 / 5,952 | 1,003,328 |
| **S8-8** | `qfn4-l35s8d-8` | 4 · 16 | W4A8 · sparse · INT8 | 115.7 / PENDING (4, 8, 16 streams, ladder) | 841.1 | PENDING (clean-traffic 16K row) | PENDING (ladder on the composed body) | 6,780 / 6,382 | 901,061 |
| **D16-8** | `qfn4-l35d16d-8` | 4 · 16 | W4A16 · dense · BF16 | 110.8 / PENDING (4, 8, 16 streams, ladder) | 844.6 | PENDING (clean-traffic 16K row) | PENDING (ladder on the composed body) | 7,030 / 5,620 | 749,694 |
| **S16-8** | `qfn4-l35s16d-8` | 4 · 16 | W4A16 · sparse · BF16 | 113.1 / PENDING (4, 8, 16 streams, ladder) | PENDING (S16 vision-tower setting: 677.5 tower promoted, 786.8 tower on host) | PENDING (clean-traffic 16K row) | PENDING (ladder on the composed body) | 6,298 / 5,952 | PENDING (S16 vision-tower setting: 659,872 at boot, 540,056 once the tower has moved; 660,391 tower on host) |
| **S16-8, host tower** | `qfn4-l35s16d-8cz2` | 4 · 16 | W4A16 · sparse · BF16 | PENDING | 786.8 | PENDING | PENDING | PENDING | 660,391 |
| **D8-8** | `qfn2-l35d8d-8` | 2 · 4 | W4A8 · dense · INT8 | PENDING (decode rows on this body, 2 cards) | 69.2 (16 streams on 4 slots) | — | PENDING | PENDING | 1,134,273 |
| **S8-8** | `qfn2-l35s8d-8` | 2 · 4 | W4A8 · sparse · INT8 | PENDING (decode rows on this body, 2 cards) | 64.1 (16 streams on 4 slots) | — | PENDING | PENDING | 593,721 |
| **D8-8, one card (demo)** | `qfn1-l35d8d-8cz0` | 1 · 2 (65,536 context) | W4A8 · dense · INT8 | PENDING (single-card demo boot) | — | — | PENDING (single-card demo boot) | PENDING (single-card demo boot) | PENDING (single-card demo boot) |

The 8-stream and 4-stream cells of D8-8 come from the concurrency ladder (prose, temperature 0.7); the 1-stream cell is the single-stream client. Prefill 128K is a 131,072-token prompt. S16-8 has a second preset with the vision tower kept on the host (`qfn4-l35s16d-8cz2`): on the default one the tower moves onto the cards at the second image request and takes about 120,000 KV tokens with it. The one-card demo runs the 2-card D8-8 on a single B70 with the cold experts in host RAM.

**Where it starts degrading** (D8-8, 4 cards; same harness, all streams started together):

| prompt | peak total decode | reached at | per-stream decode falls below half of 1 stream at | queueing starts (TTFT p95 doubles) at |
|---|---|---|---|---|
| short | 1,616 (code ladder, tops out at 12) | PENDING (ladder past 12 streams) | PENDING | PENDING |
| 2K | PENDING | PENDING | PENDING | PENDING |
| 16K | PENDING | PENDING | PENDING | PENDING |

The names: D is dense and S sparse attention. 8 is INT8 execution on the W4A8 checkpoint; 16 is BF16 execution on Intel's W4A16 AutoRound weights. Every preset runs the INT8 KV cache. The INT8 presets need the W4A8 checkpoint, `Qwen3.8-Flash-Next-W4A8-AutoRound` ([model page](l35/models/qwen38-flash-next/meta.md#weights)); INT8 execution over the stock W4A16 weights is not part of this release. On 2 cards the release ships the W4A8 presets only: there the extra KV and the smaller weights decide.

Non-English prompts can draw stray Chinese characters from this model. Every preset masks them at sampling time; the mask turns off when the user's own latest message is in Chinese or asks for it ([details](l35/models/qwen38-flash-next/meta.md#chinese-characters)).

**Other models, 2 cards:**

| model | cards · slots | decode, 1 stream, prose / code | 4 streams × 2K: decode / prefill | prefill 32K | GPU KV (tokens) |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B (Intel INT4 AutoRound, DFlash) | 2 · 16 | PENDING (boot check on the release body) | PENDING | PENDING | PENDING |
| Qwen3.8-27B (AutoRound INT4 run as W4A8, DFlash2) | 2 · 8 | PENDING (boot check on the release body) | PENDING | PENDING | PENDING |
| Qwen4-35B-A3B D8-8 (W4A8 AutoRound-200, dense, DFlash2 W8A8) | 2 · 4 | 133.4 / 373.7 (4,096-token prose and code sets) | PENDING / 4,560.2 (16 × 2K aggregate prefill) | 9,476.6 | 2,533,834 |
| Qwen4-35B-A3B D8-8, one card | 1 · 4 | 111.2 / 285.2 (same sets) | PENDING / 3,488.3 (16 × 2K aggregate prefill) | 7,765.3 | 416,168 |
| Qwen4-35B-A3B S8-8 (sparse, DFlash2 W8A8) | 2 · 4 | PENDING (boot and gates only; 2.14 accepted tokens per draft on prose) | PENDING | PENDING | 2,058,142 |
| Qwen4-35B-A3B S8-8, one card (fallback) | 1 · 4 | PENDING (boot and smoke test only) | PENDING | PENDING | 358,887 |

The Qwen4-35B-A3B rows are the 2-card cells of its [model page](l35/models/qwen4-35b-a3b/meta.md); the 1-card rows are there too. Qwen3.6-35B-A3B and Qwen3.8-27B (cards 1 and 2, port 8001, vision on) carried 2-card rows on the previous l35 body (35B: 148 / 419 decode, 10,921 prefill; 27B: 92 / 186, 3,433); both are re-measured on this body before the release.

## Run

Install the stack and fetch the weights ([INSTALL.md](INSTALL.md)), then:

```bash
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn2-l35s8d-8
```

Two ways to get the engine, both in [INSTALL.md](INSTALL.md): the fork branch, or stock vLLM `v0.35.0` plus our patch set (PENDING: waits for vLLM `v0.35.0`). The compiled wheels (kernels, Triton): PENDING (wheel hosting).

## More

1. [Engine page](l35/README.md): the engine, its stack, build and run.
2. [Model page](l35/models/qwen38-flash-next/meta.md): presets, every number and how it was measured, how to compose other modes. [Qwen3.6-35B-A3B](l35/models/qwen36-35b-a3b/meta.md) · [Qwen3.8-27B](l35/models/qwen38-27b/meta.md) · [Qwen4-35B-A3B](l35/models/qwen4-35b-a3b/meta.md).
3. [Release notes](RELEASE-NOTES-b70.8.md) · [known limits](l35/docs/known-limits.md) · [stack](l35/docs/stack.md) · [provenance](l35/PROVENANCE.md) · [changelog](CHANGELOG.md) · [credits](docs/credits.md).
4. The engine code: [github.com/Lumnus/vllm](https://github.com/Lumnus/vllm/tree/l35), kernels: [github.com/Lumnus/vllm-xpu-kernels](https://github.com/Lumnus/vllm-xpu-kernels/tree/l35).
5. The b70.7 kit (vLLM 0.32, [`v0.32/`](v0.32/README.md)) and the l34 reference branch stay where they are.

Built on [vLLM](https://github.com/vllm-project/vllm) and [vllm-xpu-kernels](https://github.com/vllm-project/vllm-xpu-kernels), on zhaohb's Qwen4Exp XPU branch and on [wu1ff's B70 chain](https://github.com/wu1ff/B70-LLM-Controller), with work from the people named in [credits](docs/credits.md).

## License

Apache-2.0 (LICENSE). The vLLM and vllm-xpu-kernels changes modify Apache-2.0 code; third-party PRs keep their authorship. Model weights are not included and keep their own licenses. See NOTICE.
