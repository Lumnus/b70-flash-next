# PROVENANCE — l35

Where every number on the l35 pages was taken. Grades: **[M]** measured by us on our host, with no other client on the engine in the row. Engine = vLLM `l35` `8dd2a034e8` + kernels wheel `0.1.18.dev0+l35.k35d.5c6cadd79` + Triton `3.9.1+gitcfbcbc60.l35` + compute-runtime 26.40.40196.8 / IGC 2.42.6, unless the row names an earlier body.

## 1. Code and binaries

| piece | identity | grade |
|---|---|---|
| vLLM | `Lumnus/vllm` `l35` = `8dd2a034e8b708d963f3e41db8583500c8c6cfc5`; upstream base tag `v0.34.1rc0` = `f2f9edcac30d128bc090a3c032e4ba125716a641` | M |
| kernels | `Lumnus/vllm-xpu-kernels` `l35` = `999c6dedaf2da84f1fee457344dbe3e0e3d80e9a`; wheel sha256 `53f865c6db16106f1664c7caebaa378e6861ca97b18fc3cd947ff35c70846491` | M |
| Triton | wheel `triton_xpu-3.9.1+gitcfbcbc60.l35`, sha256 `fb3b6d8ebe5b900c66b2ebccc904837a397fb74c6e368e4f1495da53633f8b69` | M |
| presets | the `.env` / `.args` pairs here are the serving definitions of the signed-off bodies, with host paths replaced by `/models` and `/cache` placeholders, the served-model alias reduced to one name, and our host's RAM guard, driver wrapper, drain middleware and EPLB seed file left out | M |

## 2. Flash-Next rows

| row | preset | when | how | grade |
|---|---|---|---|---|
| GPU KV tokens, all six | each | 2026-11-27/28, the shipped bodies | boot log, KV cache size at 262,144 | M |
| 2K prompt × 16 streams: decode 895, prefill 7,634 | D8-8, 4 cards | 2026-11-27/28 | 16 streams started together, 2K prompt, 512 out, one run | M |
| 2K prompt × 16 streams: decode 843–845 | S8-8, 4 cards | 2026-11-28 | two boots of the shipped body, `VLLM_XPU_TOPK_DETERMINISTIC` at 1 and at 0, one run each | M |
| code at one stream after a 21K context: 233–240 tok/s, 4.1–4.2 accepted per step, 21.7–21.8 ms per step | D8-8, 4 cards | 2026-11-27/28 | temperature 0, 512 out, two runs | M |
| burst 0/186, burst with prefix hits 0/267, structured output 36 + 18, vision | each | 2026-11-27/28 | the gate suite on each shipped body | M |
| cold against warm prefix restore, 41.5K prompt, 1,600 tokens out | each | 2026-11-27/28 | two cold runs and a warm run; D16-8 and S16-8 read against the cold-against-cold spread (KL of the next-token distributions, top-1 agreement) | M |
| quality D8-8 0.927 / 0.895 | D8-8, 4 cards | 2026-11-26, an earlier l35 body token-identical at one stream to the shipped one (8/8 at each step since) | MMLU-300 / TruthfulQA-MC1-200, thinking medium, temperature 0 | M |
| quality S8-8 0.920 / 0.885 | S8-8, 4 cards | 2026-11-28, the shipped body booted with `VLLM_XPU_TOPK_DETERMINISTIC=1` | same items; McNemar against the D8-8 capture | M |
| W4A8 against W4A16: 0.923 / 0.885 against 0.920 / 0.880 | D8-8 body against Intel W4A16 AutoRound on the same engine | 2026-11-26 | same items, paired | M |
| device memory after the KV pool and a 41.5K prefill | each | 2026-11-27/28 | per-card VRAM in use from the `xe` driver's fdinfo | M |
| the hang | D8-8, 4 cards | 2026-11-27 | serving journal, `xe` kernel log, card power | M |

## 3. Qwen3.6-35B-A3B and Qwen3.8-27B rows

| row | when | how | grade |
|---|---|---|---|
| decode at one stream, 4 × 2K, prefill 32K, KV, weights per card, boot time, gates | 2026-11-28, both on the l35 engine, 35B on cards 0+3, 27B on cards 1+2 | 512 out, `ignore_eos`, thinking off, prose at 0.7 and code at 0, two runs; prefill salted and uncached with exact token counts | M |
| b70.7 comparison values | the b70.7 model pages of each model | as published there | M |
