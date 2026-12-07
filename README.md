# b70-flash-next

vLLM serving for **Intel Arc Pro B70** cards (Xe2, 32 GB each): Qwen3.8-Flash-Next on 4 and 2 cards (and a one-card demo), with dense or sparse attention and an INT8 KV cache on every preset, Qwen3.6-35B-A3B and Qwen3.8-27B on 2 cards, and Qwen4-35B-A3B on 2 cards and on one. Everything runs from one engine tree, the `l35` line on vLLM's `v0.35.0rc2`. This is release **0.35.0rc2-b70.8**. Each preset is a set of switches on that tree: take the presets as they are, or compose your own from the same switches.

## Highlights

1. **W4A8 on the cards.** The Flash-Next INT8 presets run the experts as int4 weights with int8 activations on an Xe2 W4A8 grouped GEMM. Attention, linear attention, the shared expert and the head run W8A8.
2. **INT8 KV cache, per token and per head, on every Flash-Next preset,** read natively by the decode and prefill kernels (no dequantised copy): 1,003,328 KV tokens on 4 cards at a 262,144-token context (b70.7: 678,259).
3. **Sparse attention (QSA)** over the same INT8 KV, for long prompts.
4. **DFlash2 speculative decoding**, 7 draft tokens, with an 8-bit drafter on the INT8 presets.
5. **Qwen4-35B-A3B** on 2 cards and on one card, dense and sparse: a W4A8 AutoRound-200 checkpoint with a W8A8 DFlash2 drafter, four presets ([model page](l35/models/qwen4-35b-a3b/meta.md)).
6. **Runtime control:** KV size, expert tiers, EPLB, drafter tokens and scheduler change while the engine serves, one step at a time; the engine never retunes itself.
7. **Repeatable sparse answers on request:** `VLLM_XPU_TOPK_DETERMINISTIC=1`, off by default.

## Presets

Output tokens per second, aggregate, at 1, 4 and 8 concurrent streams; max is the highest aggregate measured on the preset. 32K is prefill tok/s on a 32K-token prompt. "-" means no measurement.

| preset | cards | mode | context | c1 | c4 | c8 | max | 32K |
|---|---|---|---|---|---|---|---|---|
| `qfn4-l35d8d-8` | 4 | dense, INT8 | 262,144 | 276.4 | 836.3 | 1,296.8 | 1,869.9 | 7,496 |
| `qfn4-l35s8d-8` | 4 | sparse, INT8 | 262,144 | 278 | 805 | 1,262 | 1,555 | 6,780 |
| `qfn4-l35d16d-8` | 4 | dense, BF16 | 262,144 | 251.3 | 732.4 | 1,151.1 | 1,735.3 | 6,916 |
| `qfn4-l35s16d-8` | 4 | sparse, BF16 | 262,144 | 252 | 753 | 1,176 | 1,507 | 6,298 |
| `qfn4-l35s16d-8h` | 4 | sparse, BF16, vision on CPU | 262,144 | - | - | - | 786.8 | 6,269 |
| `qfn2-l35d8d-8` | 2 | dense, INT8 | 262,144 | - | - | - | 69.2 | - |
| `qfn2-l35s8d-8` | 2 | sparse, INT8 | 262,144 | - | - | - | 64.1 | - |
| `qfn1-l35d8d-8` | 1 | dense, INT8, demo | 65,536 | 24.2 | - | - | 32.5 | 1,465 |
| `q36-35b-l35-8` | 2 | Qwen3.6-35B-A3B | 262,144 | - | - | - | - | - |
| `q38-27b-l35-8` | 2 | Qwen3.8-27B | 262,144 | - | - | - | - | - |
| `q4m2-l35d8d-8` | 2 | Qwen4 dense | 262,144 | 389.8 | 449.1 | - | 449.1 | 9,477 |
| `q4m1-l35d8d-8` | 1 | Qwen4 dense | 262,144 | 280.0 | 351.2 | - | 351.2 | 7,765 |
| `q4m2-l35s8d-8` | 2 | Qwen4 sparse | 262,144 | - | - | - | - | - |
| `q4m1-l35s8d-8` | 1 | Qwen4 sparse, fallback | 262,144 | - | - | - | - | - |

The names: D is dense and S sparse attention. 8 is INT8 execution on the W4A8 checkpoint; 16 is BF16 execution on Intel's W4A16 AutoRound weights. Every Flash-Next preset runs the INT8 KV cache. The INT8 presets need the W4A8 checkpoint, `Qwen3.8-Flash-Next-W4A8-AutoRound` ([model page](l35/models/qwen38-flash-next/meta.md#weights)). On 2 cards the release ships the W4A8 presets.

Non-English prompts can draw stray Chinese characters from Qwen3.8-Flash-Next. Every preset masks them at sampling time; the mask turns off when the user's own latest message is in Chinese or asks for it ([details](l35/models/qwen38-flash-next/meta.md#chinese-characters)).

## Run

Install the stack and fetch the weights ([INSTALL.md](INSTALL.md)), then:

```bash
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn2-l35s8d-8
```

Two ways to get the engine, both in [INSTALL.md](INSTALL.md): the fork branch, or stock vLLM `v0.35.0` plus our patch set.

## More

1. [Engine page](l35/README.md): the engine, its stack, build and run.
2. [Model page](l35/models/qwen38-flash-next/meta.md): presets and how to compose other modes. [Qwen3.6-35B-A3B](l35/models/qwen36-35b-a3b/meta.md) · [Qwen3.8-27B](l35/models/qwen38-27b/meta.md) · [Qwen4-35B-A3B](l35/models/qwen4-35b-a3b/meta.md).
3. [Release notes](RELEASE-NOTES-b70.8.md) · [known limits](l35/docs/known-limits.md) · [stack](l35/docs/stack.md) · [provenance](l35/PROVENANCE.md) · [changelog](CHANGELOG.md) · [credits](docs/credits.md).
4. The engine code: [github.com/Lumnus/vllm](https://github.com/Lumnus/vllm/tree/l35), kernels: [github.com/Lumnus/vllm-xpu-kernels](https://github.com/Lumnus/vllm-xpu-kernels/tree/l35).
5. The b70.7 kit (vLLM 0.32, [`v0.32/`](v0.32/README.md)) and the l34 reference branch stay where they are.

Built on [vLLM](https://github.com/vllm-project/vllm) and [vllm-xpu-kernels](https://github.com/vllm-project/vllm-xpu-kernels), on zhaohb's Qwen4Exp XPU branch and on [wu1ff's B70 chain](https://github.com/wu1ff/B70-LLM-Controller), with work from the people named in [credits](docs/credits.md).

## License

Apache-2.0 (LICENSE). The vLLM and vllm-xpu-kernels changes modify Apache-2.0 code; third-party PRs keep their authorship. Model weights are not included and keep their own licenses. See NOTICE.
