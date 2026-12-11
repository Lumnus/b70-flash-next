0.35.0-b70.8 of b70-flash-next: vLLM `v0.35.0` serving for Intel Arc Pro B70, Qwen3.8-Flash-Next on 4 and 2 cards, W4A8 and W4A16, dense and sparse, with the INT8 KV cache on every preset, and a one-card demo; Qwen3.6-35B-A3B and Qwen3.8-27B on 2 cards; Qwen4-35B-A3B on 2 cards and on one, dense and sparse.

## What's new against b70.7

1. **New base: vLLM `v0.35.0`.** b70.7 was on vLLM 0.32. The line merges upstream's release branch and its final tag as they land and never rebases. vllm #70068 is in.
2. **W4A8 execution** on Flash-Next: int4 expert weights with int8 activations on an Xe2 W4A8 grouped GEMM, W8A8 attention, linear attention, shared expert and head, and an 8-bit drafter, on a calibrated W4A8 AutoRound checkpoint (`Qwen3.8-Flash-Next-W4A8-AutoRound`).
3. **INT8 KV per token and per head on every Flash-Next preset,** read natively in decode and in the chunked-prefill kernel. On 4 cards D8-8 holds 1,003,328 KV tokens; b70.7 D8-7 held 678,259.
4. **A persistent W4A8 expert workspace.** The W4A8 MoE call keeps one buffer per device and dtype for the process instead of allocating per call; `VLLM_XPU_MOE_W4A8_WORKSPACE=0` restores the per-call temporaries.
5. **Prefix caching on Flash-Next** works with warm prefix hits: the hybrid KV block follows the larger draft page, one 1,472-token block.
6. **Sparse attention memory is accounted.** The QSA attn2 workspace is bounded to 512-row launches and reserved by the memory profile, so the first long sparse prefill does not run out of device memory.
7. **Intel's KV cache-op fixes** (vllm-xpu-kernels #749 and #754) are on the KV write path.
8. **`reasoning_effort: ultra`** is accepted on Qwen3.8-Flash-Next and maps like `max`.
9. **S16-8 has a vision-on-CPU preset** (`qfn4-l35s16d-8h`): the vision tower stays on the CPU and about 120,000 more KV tokens stay on the cards.
10. **Driver stack:** compute-runtime 26.40.40196.8 with IGC 2.42.6 (b70.7: 26.35 with IGC 2.41.5), the first pair that clears Triton's INT8 dot path ([stack](l35/docs/stack.md)).
11. **Eight Flash-Next presets, one rule for the KV cache:** INT8 KV on all of them. The INT8 presets run the W4A8 checkpoint; the 16 presets run Intel's W4A16 weights in BF16. The one-card demo (`qfn1-l35d8d-8`) runs the 2-card D8-8 on a single card with the cold experts in host RAM.
12. **Qwen3.6-35B-A3B and Qwen3.8-27B 2-card presets** on this engine, on upstream's eager model with breakable graphs for this model family on XPU (vllm #64687). Both run on cards 1 and 2 at port 8001 with vision on, one at a time.
13. **Qwen4-35B-A3B** on 2 cards and on one, dense and sparse: Qwen's model as a W4A8 AutoRound-200 checkpoint (INT4 experts, INT8 attention, linear attention, shared expert, hyper-connections and head) with a W8A8 DFlash2 drafter (7 tokens), four presets: `q4m2-l35d8d-8`, `q4m1-l35d8d-8`, `q4m2-l35s8d-8` and the 1-card sparse fallback `q4m1-l35s8d-8` ([model page](l35/models/qwen4-35b-a3b/meta.md)).

Engine `0.35.0-b70.8` (branch `l35` on `Lumnus/vllm`, `61d9f4f8e0768b73287469960ee184451376cfac`); kernels branch `l35` on `Lumnus/vllm-xpu-kernels` at `611481e14f` (wheel `0.1.18+l35.k35h.611481e14`); Triton `3.9.1+gitcfbcbc60.l35`. The patch set against stock vLLM `v0.35.0` is in [`l35/patches/`](l35/patches/).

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

[Known limits](l35/docs/known-limits.md) · [provenance](l35/PROVENANCE.md) · [changelog](CHANGELOG.md).
