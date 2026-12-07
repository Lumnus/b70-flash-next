# PROVENANCE — l35, release 0.35.0rc2-b70.8

Where the numbers on the l35 pages come from. Every number was measured by us on 4× Arc Pro B70 (AMD EPYC 7402, 256 GB RAM) with no other client on the engine. Engine = vLLM `l35` body `8b5c7c4e0fab0a93c586d261d0a8dee2b340432a` + kernels wheel `0.1.18+l35.k35h.611481e14` + Triton `3.9.1+gitcfbcbc60.l35` + compute-runtime 26.40.40196.8 / IGC 2.42.6.

## 1. Code and binaries

| piece | identity |
|---|---|
| vLLM | `Lumnus/vllm` `b70/v0.35.0rc2-b70.8` = `34534f032eea523ff28ea63bc28bd19762845023`; upstream base tag `v0.35.0rc2`. The release commit adds `reasoning_effort: ultra` to the accepted values and nothing on the serving path |
| kernels | `Lumnus/vllm-xpu-kernels` `b70/v0.1.18-b70.8` = `611481e14f119481ee40965888b81a5197fe8d38`; wheel `vllm_xpu_kernels-0.1.18+l35.k35h.611481e14-cp38-abi3-manylinux_2_28_x86_64.whl`, 234,888,472 bytes, sha256 `71769c83288cbd1bcaea8ab14eeb49c352e10b3664761ef67453a5cfa98d7179` |
| Triton | wheel `triton_xpu-3.9.1+gitcfbcbc60.l35`, sha256 `fb3b6d8ebe5b900c66b2ebccc904837a397fb74c6e368e4f1495da53633f8b69` |
| W4A8 checkpoint | `Qwen3.8-Flash-Next-W4A8-AutoRound`, 29 own files and 31 unchanged shards, `MANIFEST.sha256` sha256 `0f62a5a8699dde502f7973d2263a1db5be8b711614b6f1e4cf1030e28a3f7ab8` |
| presets | the `.env` / `.args` pairs here are the serving definitions, with host paths replaced by `/models` and `/cache` placeholders |

## 2. Speed rows

| row | preset | how |
|---|---|---|
| c1 / c4 / c8 / max | each preset | aggregate output tok/s over a concurrency ladder (code and prose, 512 tokens out, all streams started together), thinking off; max is the highest aggregate recorded on the preset |
| 32K prefill | each preset | one salted 32K-token prompt, uncached; tok/s |
| 2K prompt × 16 streams | 2-card Flash-Next presets, S16-8 with the vision tower on the CPU | 16 streams started together, 2K prompt, 512 out; aggregate decode tok/s |
| single card | `qfn1-l35d8d-8` | one and two streams, thinking off; one salted 32K-token prompt |
| Qwen4-35B-A3B | `q4m*` presets | decode at 1 and 4 streams, 512 tokens out; 32K prefill; code and prose sets |

## 3. Gates

Burst 0/186 bad, burst with prefix hits 0/267, structured output 36 + 18, vision and needles 9/9 on every 4-card and 2-card Flash-Next preset; Qwen4-35B-A3B as stated on its model page. Cold against warm prefix restore (41.5K prompt, 1,600 tokens out): identical on D8-8 on 4 cards; on the sparse and 16 presets two cold runs of the same prompt differ from each other.
