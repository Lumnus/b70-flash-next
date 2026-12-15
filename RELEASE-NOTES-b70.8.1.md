0.35.0-b70.8.1 of b70-flash-next: a one-commit engine fix on top of [0.35.0-b70.8](RELEASE-NOTES-b70.8.md). Presets, models, kernels and Triton are the b70.8 ones.

## What's new against b70.8

1. **KV sizing keeps room for allocator fragmentation.** The XPU extensible KV cache now leaves half of the profiled activation peak free above the transient, on top of the non-torch reserve. On the 4-card D8-8 preset at utilisation 1.0, b70.8 could fail with a torch out-of-memory error on the first long prefill (torch at its cap with part of its reservation stranded by fragmentation); the 2-card shape had been proven, the 4-card shape had not. Other platforms are unchanged.
2. **KV token counts are somewhat lower** than in the b70.8 tables, because the allowance comes out of the KV cache. The tables and the model pages are not re-measured for this release.

## Identity

Engine `0.35.0-b70.8.1` (branch `l35` and release branch `b70/v0.35.0-b70.8.1` on `Lumnus/vllm`, `da55021e759c49cfd9b96e5f33cb7ee94f958fc1`); kernels branch `l35` on `Lumnus/vllm-xpu-kernels` at `611481e14f` (wheel `0.1.18+l35.k35h.611481e14`); Triton `3.9.1+gitcfbcbc60.l35`. The vLLM wheel is `vllm-0.35.0+b70.l35.gda55021e75.xpu-cp312-cp312-linux_x86_64.whl` (16,819,038 bytes, sha256 `ab6a724403fe2f4c8437c43ef174cfcb0713d5abd3ea26057b9fe8f01c7197f9`). The patch set against stock vLLM `v0.35.0` is in [`l35/patches/`](l35/patches/). Install: [INSTALL.md](INSTALL.md).
