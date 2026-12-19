# PROVENANCE — l35, release 0.35.0-b70.8.1

Where the numbers on the l35 pages come from. Every number was measured by us on 4× Arc Pro B70 (AMD EPYC 7402, 256 GB RAM) with no other client on the engine. Engine = vLLM `l35` body `8b5c7c4e0fab0a93c586d261d0a8dee2b340432a` + kernels wheel `0.1.18+l35.k35h.611481e14` + Triton `3.9.1+gitcfbcbc60.l35` + compute-runtime 26.40.40196.8 / IGC 2.42.6. The release line `l35` `61d9f4f8e0` is the former `l35` `34534f032e` with the upstream tag `v0.35.0` merged in and the XPU extensible-KV accounting fix on top; its code is otherwise identical to `34534f032e`. Release 0.35.0-b70.8.1 moves the engine to `da55021e75`: one commit on top of `61d9f4f8e0`, the XPU KV sizing keeps half the profiled activation peak free for allocator fragmentation.

## 1. Code and binaries

| piece | identity |
|---|---|
| vLLM | `Lumnus/vllm` `l35` = `da55021e759c49cfd9b96e5f33cb7ee94f958fc1` (upstream `v0.35.0` plus ours); upstream base tag `v0.35.0` = `4cc0dd4cb95e7cbe783e2532778520cfda95b914`. The release adds `reasoning_effort: ultra` to the accepted values and nothing on the serving path |
| vLLM wheel | `vllm-0.35.0+b70.l35.gda55021e75.xpu-cp312-cp312-linux_x86_64.whl`, 16,819,038 bytes, sha256 `ab6a724403fe2f4c8437c43ef174cfcb0713d5abd3ea26057b9fe8f01c7197f9`; hosted as an asset of the [release `v0.35.0-b70.8.1`](https://github.com/Lumnus/b70-flash-next/releases/tag/v0.35.0-b70.8.1) (with `SHA256SUMS`) |
| kernels | `Lumnus/vllm-xpu-kernels` `l35` = `611481e14f119481ee40965888b81a5197fe8d38` (upstream base tag `v0.1.18` = `671f1202eb76a565406e915eab45c02ea76fadd5`); wheel `vllm_xpu_kernels-0.1.18+l35.k35h.611481e14-cp38-abi3-manylinux_2_28_x86_64.whl`, 234,888,472 bytes, sha256 `71769c83288cbd1bcaea8ab14eeb49c352e10b3664761ef67453a5cfa98d7179`; hosted as an asset of the [release `v0.35.0-b70.8.1`](https://github.com/Lumnus/b70-flash-next/releases/tag/v0.35.0-b70.8.1) (with `SHA256SUMS`) |
| Triton | `Lumnus/intel-xpu-backend-for-triton` `l35` = `cfbcbc607555e3d5d4e58359a93b336294d152af` (upstream base `787f62c901a734fdd6125892c7eb4d2adb2aa883`); wheel `triton_xpu-3.9.1+gitcfbcbc60.l35-cp312-cp312-manylinux_2_28_x86_64.whl`, 631,161,222 bytes, sha256 `fb3b6d8ebe5b900c66b2ebccc904837a397fb74c6e368e4f1495da53633f8b69`; hosted as an asset of the [release `v0.35.0-b70.8.1`](https://github.com/Lumnus/b70-flash-next/releases/tag/v0.35.0-b70.8.1) (with `SHA256SUMS`) |
| patch set | [`patches/`](patches/), `git diff <base> <l35>` per repository, applied to a fresh checkout of the base and tree-identical to `l35` in all three: `vllm-v0.35.0-to-l35.patch` (5,114,523 bytes, sha256 `50ccd8a6a2189e78c88653fd14cc32c0d63712666b6000addb209352d0fe8fc4`), `vllm-xpu-kernels-v0.1.18-to-l35.patch` (1,776,468 bytes, sha256 `4b956474151f98bc025d2dd92dbc1923060fdfcba281828e705b5fe82f6ea77f`), `intel-xpu-backend-for-triton-787f62c9-to-l35.patch` (178,146 bytes, sha256 `499faa64c80209f0ad91b5296ded2f1e030feb3a1dbfcb9c9ca982684dd6c922`) |
| W4A8 checkpoint | `Qwen3.8-Flash-Next-W4A8-AutoRound`, 29 own files and 31 unchanged shards, `MANIFEST.sha256` sha256 `0f62a5a8699dde502f7973d2263a1db5be8b711614b6f1e4cf1030e28a3f7ab8`; published on Hugging Face as tag `v1`, and as `v2` with the INT8 PLE table in place of the BF16 one |
| presets | the `.env` / `.args` pairs here are the serving definitions, with host paths replaced by `/models` and `/cache` placeholders |

## 2. Speed rows

| row | preset | how |
|---|---|---|
| single / max, prose and code | each preset | aggregate output tok/s, thinking off, 512 tokens out; single is one stream, max is the highest aggregate recorded on the preset at any concurrency; prose and code prompts are measured separately |
| 32K prefill | each preset | one salted 32K-token prompt, uncached; tok/s |
| 2K prompt × 16 streams | S16-8 with the vision tower on the CPU | 16 streams started together, 2K prompt, 512 out; aggregate decode tok/s |
| single card | `qfn1-l35d8d-8` | one and two streams, thinking off; one salted 32K-token prompt |
| Qwen4-35B-A3B | `q4m*` presets | decode at 1 and 4 streams, 512 tokens out; 32K prefill; code and prose sets |

## 3. Gates

Burst 0/186 bad, burst with prefix hits 0/267, structured output 36 + 18, vision and needles 9/9 on every 4-card and 2-card Flash-Next preset; Qwen4-35B-A3B as stated on its model page. Cold against warm prefix restore (41.5K prompt, 1,600 tokens out): identical on D8-8 on 4 cards; on the sparse and 16 presets two cold runs of the same prompt differ from each other.

KV size: `qfn2-l35d8d-8` 1,104,144 tokens, measured on the tree `l35` `61d9f4f8e0` (the extensible-KV accounting fix). The 4-card KV sizes in the tables were measured on the b70.8 pre-release tree; on `61d9f4f8e0` they are about 3 % lower (≈ −3 % vs b70.8 pre-release), not re-measured per preset. Release 0.35.0-b70.8.1 (`l35` `da55021e75`) sizes the XPU KV cache with an allocator-fragmentation allowance of half the profiled activation peak, so the KV sizes in the tables and in the paragraph above are those of the earlier trees and are not re-measured on this build; the tables are unchanged.
