# l35

l35 of b70-flash-next: vLLM serving for Intel Arc Pro B70 on upstream's `v0.34.1rc0` release cut. Qwen3.8-Flash-Next on 4 and 2 cards, W4A8 and W4A16, dense and sparse, with the INT8 KV cache on all six presets; Qwen3.6-35B-A3B and Qwen3.8-27B on 2 cards.

## What's new against b70.7

1. **New base: vLLM `v0.34.1rc0`,** upstream's cut for this cycle; b70.7 was on vLLM 0.32. The line merges the release branch and its final tag as they land and never rebases. Upstream fixes past the cut are taken by named need; one is in (item 5).
2. **W4A8 execution** on Flash-Next: int4 expert weights with int8 activations on an Xe2 W4A8 grouped GEMM, W8A8 attention, linear attention, shared expert and head, and an 8-bit drafter, on a calibrated W4A8 checkpoint. b70.7's INT8 presets quantised Intel's W4A16 weights online instead.
3. **INT8 KV per token and per head on every Flash-Next preset,** read natively in decode and in the chunked-prefill kernel. On 4 cards D8-8 holds 1,009,555 KV tokens; b70.7 D8-7 held 678,259.
4. **Correctness fixes found in the merge, each caught before it reached serving:**
   1. W4A8 expert selection fell back to W4A16 without a word.
   2. The DFlash KV shrink raised `AttributeError`.
   3. The XPU growable-buffer path raised `TypeError` on `granularity`.
   4. The KV offload path raised `NameError`.
   5. The PLE checkpoint was misaligned.
   6. QSA's draft warm-up was broken (older than the merge).
   7. The Qwen3.5-family vision tower went to the host on XPU.
   8. Prefix caching was dead on Flash-Next: the cut sized the hybrid KV block from the least common multiple of the target and drafter pages, which split it into three groups. The block now follows the larger draft page, one 1,472-token block, and warm prefix hits are back.
   9. The vision tower's promote under load aborted on a hard fence; it now promotes on a soft fence.
   10. EPLB's load window never filled.
5. **vllm #70068** (from upstream main past the cut): with asynchronous scheduling and a preemption, a finished request could cache a block holding a later GDN state, and a later prefix hit then read wrong logits. Fixed on the line.
6. **QSA prefill scratch reserved at start-up.** The sparse indexer's 512 MiB prefill scratch is reserved with the weights and counted by the memory profile, so the first long prefill on 2-card sparse no longer runs out of device memory.
7. **Driver stack:** compute-runtime 26.40.40196.8 with IGC 2.42.6 (b70.7: 26.35 with IGC 2.41.5), the first pair that clears Triton's INT8 dot path ([stack](l35/docs/stack.md)).
8. **Six presets, one rule for the KV cache:** INT8 KV on all six. The INT8 presets run the W4A8 checkpoint; the 16 presets run Intel's W4A16 weights in BF16. On 2 cards the release ships D8-8 and S8-8.
9. **Qwen3.6-35B-A3B and Qwen3.8-27B 2-card presets** on this engine, on upstream's eager model with breakable graphs for this model family on XPU (vllm #64687). The 35B reads code 419 against 376 and prefill 32K 10,921 against 9,997 on b70.7's 2-card preset; the 27B holds level.

## Presets

| preset | package | cards | decode, 2K prompt, 16 streams | peak decode (streams) | prefill 32K / 128K | GPU KV (tokens) |
|---|---|---|---|---|---|---|
| D8-8 | `qfn4-l35d8d-8` | 4 | 895 | 1,756 (12) | 7,755 / 5,925 | 1,009,555 |
| S8-8 | `qfn4-l35s8d-8` | 4 | 843–845 | 1,757 (16) | 5,818 / 5,420 | 931,145 |
| D16-8 | `qfn4-l35d16d-8` | 4 | 859 | 1,746 (16) | 6,900 / 5,415 | 777,714 |
| S16-8 | `qfn4-l35s16d-8` | 4 | 802 | 1,757 (16) | 6,338 / 5,971 | 710,185 |
| D8-8 | `qfn2-l35d8d-8` | 2 | — | 99 (4) | 2,901 / 2,450 | 1,124,891 |
| S8-8 | `qfn2-l35s8d-8` | 2 | — | 99 (4) | 2,901 / 2,450 | 621,994 |

Every preset passed the gates on its signed-off body: burst, burst with prefix hits, structured output, vision, and the cold-against-warm prefix restore. Quality ran on D8-8 and S8-8. [Known limits](l35/docs/known-limits.md) · [provenance](l35/PROVENANCE.md) · [changelog](CHANGELOG.md).
