# b70-flash-next

vLLM serving for **Intel Arc Pro B70** cards (Xe2, 32 GB each): 

**Qwen3.8-Flash-Next** on 4 and 2 cards (and a one-card demo), with dense or sparse attention; 
Prefill at ~7500 t/s; decode ~800+ t/s; KV ~1M at 4 cards.

**Qwen4-35B-A3B** on dual and single card setups with Dense and Sparse attention in INT8/W4A8 AutoRound.

**Qwen3.6-35B-A3B** and **Qwen3.8-27B** on single and dual card setups.

## Highlights

1. **W4A8 on the cards.** The Flash-Next INT8 presets run the experts as int4 weights with int8 activations on an Xe2 W4A8 grouped GEMM. Attention, linear attention, the shared expert and the head run W8A8.
2. **INT8 KV cache, per token and per head.** read natively by the decode and prefill kernels (no dequantised copy): 1,003,328 KV tokens on 4 cards QFN at a 262,144-token context.
3. **Sparse attention (QSA)** over the same INT8 KV. Sparse mode wins on prefill for very long prompts (128K+). Danse is overally faster.
4. **DFlash2 speculative decoding**, 7 draft tokens, with an 8-bit drafter on the INT8 presets.
5. **Qwen4-35B-A3B** on 2 cards and on 1 card, dense and sparse: a W4A8 AutoRound checkpoint with a W8A8 DFlash2 drafter, four presets ([model page](l35/models/qwen4-35b-a3b/meta.md)).
6. **Extra Features:** extensible & dynamic KV size, PLE on Disk or RAM, Experts on disk/RAM/VRAM with EPLB, Vision Tower on RAM/CPU or VRAM/GPU.
7. **Runtime control:** KV size, expert tiers, EPLB, Vision Tower, drafter tokens and scheduler change while the engine serves without restart needed.
8. **Repeatable sparse answers on request:** `VLLM_XPU_TOPK_DETERMINISTIC=1`, off by default. Costs about 20-25% decode speed on Sparse

## Presets

Output tokens per second, aggregate. Single is one stream; max is the highest aggregate measured on the preset at any number of streams. Prose is an essay prompt and code a Python-module prompt: speculative decoding accepts far more draft tokens on code, so the two differ a lot. KV size is the GPU KV cache in tokens, prefill max the highest prompt tok/s on a 32K or 131K prompt. "-" means no measurement.

| preset | cards | mode | KV size | single prose | single code | max prose | max code | prefill max |
|---|---|---|---|---|---|---|---|---|
| `qfn4-l35d8d-8` | 4 | dense, INT8 | 1,003,328 | 130 | 276 | 685 | 1,870 | 7,529 |
| `qfn4-l35s8d-8` | 4 | sparse, INT8 | 901,061 | 116 | 273 | 659 | 1,555 | 6,780 |
| `qfn4-l35d16d-8` | 4 | dense, BF16 | 749,694 | 111 | 251 | - | 1,735 | 7,030 |
| `qfn4-l35s16d-8` | 4 | sparse, BF16 | 659,872 | 113 | 251 | 640 | 1,507 | 6,298 |
| `qfn4-l35s16d-8h` | 4 | sparse, BF16, vision on CPU | 660,391 | - | - | - | - | 6,269 |
| `qfn2-l35d8d-8` | 2 | dense, INT8 | 1,104,144 | 25.6 | 56.3 | 42.6 | 100.9 | 2,752 |
| `qfn2-l35s8d-8` | 2 | sparse, INT8 | 593,721 | - | - | - | - | - |
| `qfn1-l35d8d-8` | 1 | dense, INT8, demo | 101,888 | 12.6 | 24.2 | 12.6 | 32.5 | 1,465 |
| `q36-35b-l35-8` | 2 | Qwen3.6-35B-A3B | 1,028,942 | - | - | - | - | - |
| `q38-27b-l35-8` | 2 | Qwen3.8-27B | 368,319 | - | - | - | - | - |
| `q4m2-l35d8d-8` | 2 | Qwen4 dense | 2,531,480 | 133 | 374 | 133 | 374 | 9,477 |
| `q4m1-l35d8d-8` | 1 | Qwen4 dense | 416,168 | 111 | 285 | 111 | 285 | 7,765 |
| `q4m2-l35s8d-8` | 2 | Qwen4 sparse | 2,058,142 | 133 | 336 | 136 | 336 | 8,956 |
| `q4m1-l35s8d-8` | 1 | Qwen4 sparse, fallback | 358,887 | 103 | 277 | 104 | 277 | 6,741 |

The names: D is dense and S sparse attention. 8 is INT8 execution on the W4A8 checkpoint; 16 is BF16 execution on Intel's W4A16 AutoRound weights. Every Flash-Next preset runs the INT8 KV cache. The INT8 presets need the W4A8 checkpoint, `Qwen3.8-Flash-Next-W4A8-AutoRound` ([model page](l35/models/qwen38-flash-next/meta.md#weights)). On 2 cards the release ships the W4A8 presets.


**Recommended preset:** `qfn4-l35d8d-8` on 4 cards -  dense, INT8 through W4A8 AutoRound checkpoint. Sparse runs about on par.


**Notes and comments:**

We recommend using the Intel AutoRound checkpoints. The recent releases of the engine are optimized to run on W4A8 quantization with full INT8 path. INT8 is the most optimal native math path for the Intel Xe2 GPUs, but also for most AMD and the older NVidia Ampere. While *FP4 and *FP8 are very popular they are only native to the last generations of NVidia. The Intel, AMD, and NV Ampere can only run natively BF16, INT8 and INT4. FP4/8 checkpoints help with smaller memory utilization for the model weights, but the GPUs upcast them to BF16 to compute them, and that's slower and heavier. 

For this engine, we've produced a W4A8 editions of the QFN & the Q4M models with INT8 Activations and INT4 experts with a custom fork of the Intel AutoRound tool [Lumnus/auto-round](https://github.com/Lumnus/auto-round/tree/lumnus/xpu-w4a8) with 200 passes. the PLE, MTP, and most other model components are also quantized to INT8, which enables INT8 x INT8 matrix math, unlike the W4A16 checkpoints, which compute at BF16. The native INT8 with a good AR shows neglectable degradations from the bigger W4A16 and BF16 chechpoints. Everything is carefully measured and examined. FP8 mostly works with lower performance, accuracy and fidelity. 

Everything runs from one engine tree based on vLLM 0.35. Each preset is a set of switches on that tree: take the presets as they are, or compose your own from the same switches. The provided presets are relatively well tuned for performance and decode accuracy. The engine be downloaded via local vLLM fork or as a massive patchset on top of a stock vLLM 0.35. We run lots of custom code, and cherry picks from upstream PRs and other projects. The PR we submit to vLLM and the XPU-related repos are stuck without reviews for weeks, so the fork is the path of least friction.

Non-English prompts can draw stray Chinese characters from Qwen3.8-Flash-Next. Every preset masks them at sampling time; the mask turns off when the user's own latest message is in Chinese or asks for it ([details](l35/models/qwen38-flash-next/meta.md#chinese-characters)).


The current engine is functionally capable of running even GLM 5.3 Flash and DeepSeek 4.1 Flash, with expert on RAM & NVMes. Multi-tier EPLB and CPU support (AVX2/512), extensible KV, and all other features make it functionally possible, but prefill and decode speeds are unreasonably low compared to QFN to be worth to stay serving. We find it a bit pointless to block 4x B70s system serving model at 10-15 t/s, while it can decode at 800t/s with QFN. If you really want to see DSF and/or GLMF through this vLLM fork on your 4x B65/70 rigs, please, let us knowx... we have it somewhat working, it's just not merged in here ... 


## Run

The checkpoints and drafters are on Hugging Face, AutoRound / compressed-tensors builds for any INT8/INT4-capable GPU (the two W4A8 checkpoints carry an [INT8 PLE table](docs/ple-int8.md) the engine has to read): [Qwen3.8-Flash-Next-W4A8-AutoRound](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound) · [Qwen3.8-Flash-Next-DFlash2-INT8](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8) · [Qwen4-35B-A3B-W4A8-AutoRound](https://huggingface.co/Lumnus/Qwen4-35B-A3B-W4A8-AutoRound) · [Qwen4-35B-A3B-Dflash2-INT8](https://huggingface.co/Lumnus/Qwen4-35B-A3B-Dflash2-INT8).

Install the stack and fetch the weights ([INSTALL.md](INSTALL.md)), then:

```bash
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn2-l35s8d-8
```

Two ways to get the engine, both in [INSTALL.md](INSTALL.md): the fork branch, or stock vLLM `v0.35.0` plus our patch set.

## More

1. [Engine page](l35/README.md): the engine, its stack, build and run.
2. [Model page](l35/models/qwen38-flash-next/meta.md): presets and how to compose other modes. [Qwen3.6-35B-A3B](l35/models/qwen36-35b-a3b/meta.md) · [Qwen3.8-27B](l35/models/qwen38-27b/meta.md) · [Qwen4-35B-A3B](l35/models/qwen4-35b-a3b/meta.md).
3. [Release notes](RELEASE-NOTES-b70.8.1.md) · [known limits](l35/docs/known-limits.md) · [stack](l35/docs/stack.md) · [provenance](l35/PROVENANCE.md) · [changelog](CHANGELOG.md) · [credits](docs/credits.md).
4. The engine code: [github.com/Lumnus/vllm](https://github.com/Lumnus/vllm/tree/l35), kernels: [github.com/Lumnus/vllm-xpu-kernels](https://github.com/Lumnus/vllm-xpu-kernels/tree/l35).
5. The b70.7 kit (vLLM 0.32, [`v0.32/`](v0.32/README.md)) and the l34 reference branch stay where they are.

Built on [vLLM](https://github.com/vllm-project/vllm) and [vllm-xpu-kernels](https://github.com/vllm-project/vllm-xpu-kernels), with work from the people named in [credits](docs/credits.md).

## License

Apache-2.0 (LICENSE). The vLLM and vllm-xpu-kernels changes modify Apache-2.0 code; third-party PRs keep their authorship. Model weights are not included and keep their own licenses. See NOTICE.
