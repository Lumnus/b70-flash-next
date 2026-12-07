# PROVENANCE — l35, release 0.35.0rc2-b70.8

Where every number on the l35 pages was taken. Grades: **[M]** measured by us on our host, with no other client on the engine in the row. A row that carried foreign requests says so and is not quoted as a speed. Engine = vLLM `l35` body `8b5c7c4e0f` + kernels wheel `0.1.18+l35.k35h.611481e14` + Triton `3.9.1+gitcfbcbc60.l35` + compute-runtime 26.40.40196.8 / IGC 2.42.6, unless the row names an earlier body.

## 1. Code and binaries

| piece | identity | grade |
|---|---|---|
| vLLM | `Lumnus/vllm` `b70/v0.35.0rc2-b70.8` = `34534f032e` (PENDING: full 40-character sha at the cut); the numbers below were taken on its parent body `8b5c7c4e0fab0a93c586d261d0a8dee2b340432a`; the release commit adds `reasoning_effort: ultra` to the accepted values and nothing on the serving path (Qwen4-35B-A3B's own tree `8b5c7c4e0f` does not carry it: `ultra` is refused with 400 there); upstream base tag `v0.35.0rc2` (PENDING: sha) | M |
| kernels | `Lumnus/vllm-xpu-kernels` `b70/v0.1.18-b70.8` = `611481e14f` (PENDING: full sha); wheel `vllm_xpu_kernels-0.1.18+l35.k35h.611481e14-cp38-abi3-manylinux_2_28_x86_64.whl`, 234,888,472 bytes, sha256 `71769c83288cbd1bcaea8ab14eeb49c352e10b3664761ef67453a5cfa98d7179` | M |
| Triton | wheel `triton_xpu-3.9.1+gitcfbcbc60.l35`, sha256 `fb3b6d8ebe5b900c66b2ebccc904837a397fb74c6e368e4f1495da53633f8b69` (unchanged from the l35 pack) | M |
| W4A8 checkpoint | `Qwen3.8-Flash-Next-W4A8-AutoRound`, 29 own files and 31 unchanged shards, `MANIFEST.sha256` sha256 `0f62a5a8699dde502f7973d2263a1db5be8b711614b6f1e4cf1030e28a3f7ab8`; every file hashed against the manifest after the copy | M |
| presets | the `.env` / `.args` pairs here are the serving definitions of the signed-off bodies, with host paths replaced by `/models` and `/cache` placeholders, the served-model alias reduced to one name, and our host's RAM guard, driver wrapper, drain middleware and EPLB seed file left out. Regenerated from the final definitions of 2026-12-07; `VLLM_XPU_HC_DOWN_FOLD` is set only where the final definition sets it (S8-8 on 4 cards, the Qwen4 presets); each plain name is a field copy of a booted letter and is not re-booted | M |

## 2. Flash-Next rows

| row | preset | when | how | grade |
|---|---|---|---|---|
| GPU KV tokens, all four 4-card presets and D8-8 on 2 cards | each | 2026-12-07 | boot log, KV cache size at 262,144 | M |
| 2K prompt × 16 streams: decode 898.4 (897.2 / 910.2 / 887.8) | D8-8, 4 cards | 2026-12-07 | 16 streams started together, 2K prompt, 512 out, three runs, no foreign requests | M |
| 2K prompt × 16 streams: D16-8 844.6, S8-8 841.1, S16-8 677.5 | each | 2026-12-07 | same, three runs each, no foreign requests | M |
| 2K prompt × 16 streams, S16-8 with the vision tower on the host: 786.8 | S16-8, 4 cards | 2026-12-07 | same, three runs | M |
| prefill 32K / 131K tokens, uncached | each | 2026-12-07 | one run each, salted prompt with an exact token count | M |
| 1 stream, prose and code | each | 2026-12-07 | one run each, thinking off | M |
| concurrency ladder 1 / 4 / 8 / 12 streams, prose at temperature 0.7 and code at 0 | D8-8, 4 cards | 2026-12-07 | best of two reps per shape, one driver on the engine | M |
| code at one stream after a 21K context: 231.6 | D8-8, 4 cards | 2026-12-07 | temperature 0, 512 out, two runs | M |
| burst 0/186, burst with prefix hits 0/267, structured output 36 + 18, vision, needles 9/9 | each Flash-Next preset (no needle row for the Qwen4 AR200 defs; Qwen4's one needle result is 9/9 from 2026-12-06 on the old tree, AR25, QSA against dense) | 2026-12-07 | the gate suite on each signed-off body | M |
| cold against warm prefix restore, 41.5K prompt, 1,600 tokens out | D8-8, 4 cards: identical; D16-8, S16-8, S8-8: two cold runs differ from each other | 2026-12-07 | two cold runs and a warm run | M |
| token compare at one stream, 8 prompts, 256 tokens | each | 2026-12-07 | against the recorded capture of the preceding body; D8-8 and D16-8 identical, S8-8 7 of 8 identical, S16-8 0 of 8 identical (7 near-ties, 1 not) | M |
| quality D8-8 | D8-8, 4 cards | PENDING | MMLU-300 / TruthfulQA-MC1-200, thinking medium, temperature 0, on the release body | PENDING |
| D8-8 on 2 cards: KV 1,134,273, boot to ready 281 s, gates 9/9, 2K × 16 decode 69.2 (16 streams on 4 slots), determinism check 8/8 identical | D8-8, 2 cards | 2026-12-07 | booted under the plain name; boot log, gate suite, three speed runs; decode ladder and prefill rows PENDING | M |
| S8-8 on 2 cards: KV 593,721, boot to ready 311 s, gates 9/9, 2K × 16 decode 64.1 (16 streams on 4 slots) | S8-8, 2 cards | 2026-12-07 | booted under the plain name; boot log, gate suite, three speed runs | M |
| Qwen4-35B-A3B presets: KV 2,533,834 / 416,168 (dense, 2 / 1 cards), 2,058,142 / 358,887 (sparse, 2 / 1 cards); code and prose set rates 373.7 / 133.4 and 285.2 / 111.2 (dense) | Qwen4-35B-A3B | 2026-12-07 | boot lines and the model page's rows; sparse presets booted under the plain names, gates as stated on the model page | M |

## 3. Qwen3.6-35B-A3B, Qwen3.8-27B and Qwen4-35B-A3B rows

| row | when | how | grade |
|---|---|---|---|
| Qwen3.6-35B-A3B and Qwen3.8-27B: decode at one stream, 4 × 2K, prefill 32K, KV, weights per card, boot time, gates | PENDING (boot check on the release body, cards 1 and 2) | 512 out, `ignore_eos`, thinking off, prose at 0.7 and code at 0, two runs; prefill salted and uncached with exact token counts | PENDING |
| Qwen4-35B-A3B: decode, drafting, acceptance, KV, 32K and 2K × 16 prefill | 2026-12-07 | the speed rows of the model page: 512 generated tokens, about 450-token prompts, single runs unless two are shown; accept-pos sets of 4 prompts × 2 reps × 512 tokens, code at 0 and prose at 0.7 | M |
| Qwen4-35B-A3B: quality | 2026-12-07 | MMLU-800 / TruthfulQA-MC1-790, thinking off, 1,024 answer tokens; MMLU-300 / TruthfulQA-MC1-200 at effort high | M |
| Qwen4-35B-A3B: logit fidelity against BF16 | 2026-12-07 | CPU, 4 fp32 samples per row, KL in nats and top-1 agreement | M |
| Qwen4-35B-A3B: tool calling, 10 tasks | 2026-12-07 | one run per task, one preset, effort medium | M |
