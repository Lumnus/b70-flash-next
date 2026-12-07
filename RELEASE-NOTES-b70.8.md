0.35.0rc2-b70.8 of b70-flash-next: vLLM `v0.35.0rc2` serving for Intel Arc Pro B70, Qwen3.8-Flash-Next on 4 and 2 cards, W4A8 and W4A16, dense and sparse, with the INT8 KV cache on all six presets; Qwen3.6-35B-A3B, Qwen3.8-27B and Qwen4-35B-A3B on 2 cards.

## What's new against b70.7

1. **New base: vLLM `v0.35.0rc2`,** upstream's cut for this cycle; b70.7 was on vLLM 0.32. The line merges upstream's release branch and its final tag as they land and never rebases. Upstream fixes past the cut are taken by named need; vllm #70068 is in (item 6).
2. **W4A8 execution** on Flash-Next: int4 expert weights with int8 activations on an Xe2 W4A8 grouped GEMM, W8A8 attention, linear attention, shared expert and head, and an 8-bit drafter, on a calibrated W4A8 AutoRound checkpoint (`Qwen3.8-Flash-Next-W4A8-AutoRound`). b70.7's INT8 presets quantised Intel's W4A16 weights online instead.
3. **INT8 KV per token and per head on every Flash-Next preset,** read natively in decode and in the chunked-prefill kernel. On 4 cards D8-8 holds 1,003,328 KV tokens; b70.7 D8-7 held 678,259.
4. **A persistent W4A8 expert workspace.** The W4A8 MoE call keeps one buffer per device and dtype for the process instead of allocating per call (414.2 MiB per card at 61,440 routed rows); `VLLM_XPU_MOE_W4A8_WORKSPACE=0` restores the per-call temporaries. Identical to the per-call path bit for bit on 52 CPU cases.
5. **Correctness fixes found in the merges, each caught before it reached serving:**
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
   11. The extensible KV cache keeps the torch budget across a weight-update release (upstream #71851 plus one XPU commit).
6. **vllm #70068** (from upstream main past the cut): with asynchronous scheduling and a preemption, a finished request could cache a block holding a later GDN state, and a later prefix hit then read wrong logits. Fixed on the line.
7. **Sparse attention memory is accounted.** The QSA attn2 partials workspace is bounded to 512-row launches and reserved by the memory profile (about 196 MiB per card on S16-8), next to the indexer's prefill scratch; the first long sparse prefill no longer runs out of device memory. The reservation is KV the pool no longer holds: S16-8 holds 659,872 tokens (the l35 pack: 710,185) and S8-8 901,061 (931,145).
8. **Intel's KV cache-op fixes** (vllm-xpu-kernels #749 and #754) are on the KV write path; the QSA prefill union kernel and the attn2 prefill tiling are in the wheel and off by default.
9. **`reasoning_effort: ultra`** is accepted on the release tree `34534f032e` (before, request validation refused it with a 400). Qwen3.8-Flash-Next's template maps it like `max`: the template's map reads `{'minimal': 'low', 'high': 'xhigh', 'max': 'xhigh', 'ultra': 'xhigh'}` (F5, `/etc/vllm-template/chat_template.jinja:54`). Qwen4-35B-A3B's own tree (`8b5c7c4e0f`) still refuses `ultra` with 400; once the Literal fix is in that tree, the Qwen4 encoder patch maps it to `xhigh`.
10. **HC down projection unfolded on D8-8 on 4 cards** (`VLLM_XPU_HC_DOWN_FOLD` unset). Against the folded body in the same window: decode code ladder +2.4 % mean (8 streams +4.4 %), prose 1 to 12 streams +2 to +7 %, KV +1.3 %, prefill 32K and 128K -2.7 % and -1.9 % on one run each.
11. **PENDING (release decision): S16-8 keeps the vision tower on the host** (`--mm-encoder-host-towers host`): the first image request no longer moves the tower onto the cards and takes about 120,000 KV tokens with it. 2K × 16 decode 786.8 against 677.5 once the tower has moved; the price is that image requests run the tower on the CPU (latency not measured: PENDING).
12. **Driver stack:** compute-runtime 26.40.40196.8 with IGC 2.42.6 (b70.7: 26.35 with IGC 2.41.5), the first pair that clears Triton's INT8 dot path ([stack](l35/docs/stack.md)).
13. **Six presets, one rule for the KV cache:** INT8 KV on all six. The INT8 presets run the W4A8 checkpoint; the 16 presets run Intel's W4A16 weights in BF16. On 2 cards the release ships D8-8 and S8-8.
14. **Qwen3.6-35B-A3B and Qwen3.8-27B 2-card presets** on this engine, on upstream's eager model with breakable graphs for this model family on XPU (vllm #64687). PENDING (re-measured on this body: decode, prefill, KV and the comparison against b70.7's 2-card presets).
15. **Qwen4-35B-A3B** on 2 cards and on one: Qwen's model as a W4A8 AutoRound checkpoint (INT4 experts, INT8 attention, linear attention, shared expert, hyper-connections and head), dense or with MTP (3 draft tokens) or DFlash2 (7). Dense on 2 cards: 3,299,398 KV tokens, 32K prefill 10,510 tok/s, MMLU 0.789 and TruthfulQA-MC1 0.799 thinking off, 0.877 / 0.880 thinking high ([model page](l35/models/qwen4-35b-a3b/meta.md)). PENDING (scope of the Qwen4 presets)

Engine `0.35.0rc2-b70.8` (branch `b70/v0.35.0rc2-b70.8` on `Lumnus/vllm`; tag PENDING (cut)); kernels `b70/v0.1.18-b70.8` (wheel `0.1.18+l35.k35h.611481e14`).

## Presets

| preset | package | cards | decode, 2K prompt, 16 streams | peak decode (streams) | prefill 32K / 128K | GPU KV (tokens) | b70.7 (decode 2K × 16 not published) |
|---|---|---|---|---|---|---|---|
| D8-8 | `qfn4-l35d8d-8` | 4 | 898.4 | 1,616 (12) | 7,529 / 5,952 | 1,003,328 | D8-7: 769 at 16 streams short; 6,772 / 5,004; 678,259 |
| S8-8 | `qfn4-l35s8d-8` | 4 | 841.1 | PENDING | 6,780 / 6,382 | 901,061 | S8-7: 741; 6,000 / 5,583; 631,240 |
| D16-8 | `qfn4-l35d16d-8` | 4 | 844.6 | PENDING | 7,030 / 5,620 | 749,694 | D16e-7: 682; 6,366 / 4,726; 606,145 |
| S16-8 | `qfn4-l35s16d-8` | 4 | PENDING (S16 vision-tower setting: 677.5 or 786.8) | PENDING | 6,298 / 5,952 | PENDING (S16 vision-tower setting) | S16e-7: 739; 5,395 / 5,050; 566,177 |
| D8-8 | `qfn2-l35d8d-8` | 2 | — | PENDING | PENDING | 1,137,701 | D8-7: 136 at 4 streams; 2,860 / 2,418; 474,109 |
| S8-8 | `qfn2-l35s8d-8` | 2 | — | PENDING | PENDING | PENDING | S8-7: 133 at 4 streams; 2,834 / 2,892; 559,191 |

Every 4-card preset passed the gates on its signed-off body: burst, burst with prefix hits, structured output, vision, and needles 9/9 (Flash-Next presets only; no needle row exists for the Qwen4 AR200 defs on this tree, whose only needle result is 9/9 from 2026-12-06 on the old tree, AR25, QSA against dense). The cold-against-warm prefix restore (41.5K prompt, 1,600 tokens out) is identical on D8-8 on 4 cards; on D16-8, S16-8 and S8-8 two cold runs of the same prompt already differ from each other, so the check reads against that spread (see [known limits](l35/docs/known-limits.md)). Quality PENDING (MMLU-300 and TruthfulQA-MC1-200 on the release body; D8-8 read 0.927 / 0.895 on the l35 pack's body). [Known limits](l35/docs/known-limits.md) · [provenance](l35/PROVENANCE.md) · [changelog](CHANGELOG.md).
