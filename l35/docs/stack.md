# The stack

| part | where | version |
|---|---|---|
| vLLM engine | `Lumnus/vllm` branch `l35` | `34534f032e` = upstream `v0.35.0rc2` + zhaohb's Qwen4Exp XPU branch (vllm #61607) + the carried PRs + our changes; run from the source tree (`PYTHONPATH`) or installed as a wheel built from it ([INSTALL.md](../../INSTALL.md)). PENDING (the branch moves at the cut) |
| XPU kernels | `Lumnus/vllm-xpu-kernels` branch `l35` | `611481e14f`, wheel `vllm_xpu_kernels-0.1.18+l35.k35h.611481e14-cp38-abi3-manylinux_2_28_x86_64.whl`, sha256 `71769c83288cbd1bcaea8ab14eeb49c352e10b3664761ef67453a5cfa98d7179`. PENDING (the branch moves at the cut; wheel hosting) |
| SYCL templates | intel/sycl-tla `3091ee426b` | built into the kernels wheel |
| Triton | `triton_xpu 3.9.1+gitcfbcbc60.l35` | wheel sha256 `fb3b6d8ebe5b900c66b2ebccc904837a397fb74c6e368e4f1495da53633f8b69`, [below](#triton) |
| PyTorch | official `torch 2.15.0+xpu` | PyTorch XPU index |
| oneAPI runtime | pip `intel-sycl-rt 2026.2.0`, `oneccl 2022.1.2` | Python 3.12; the full pin list is [`requirements-stock.txt`](../requirements-stock.txt) |
| GPU driver | compute-runtime **26.40.40196.8**, IGC **2.42.6**, gmmlib 22.10.2 | Linux 6.18.63 `xe`, GuC 70.72.1 |

## Triton

intel-xpu-backend-for-triton `main` at `787f62c901`, with:

1. the open PRs #8122 (at `1c986328a7`), #8289 (at `bb3e892e9d`) and #8391;
2. the release branch's two cache-key reverts, #8948 and #8973;
3. our INT8 dot fix: the dp4a operand order is keyed on the driver build, and the INT8 FMA match looks through a `local_alloc` → `local_load` round trip, so an `arith.extsi` ahead of it still lowers to dp4a.

Our branch head is `cfbcbc607555e3d5d4e58359a93b336294d152af`.

## Why this driver pair

vLLM's own XPU image pins `intel-omix 0.4.1`, which resolves to compute-runtime 26.31 + IGC 2.40.16. That is older than the IGC 2.42 that carries the dp4a operand-order fix Triton's INT8 dot path waits for. The newer `intel-omix 0.5.0` packages 26.35.39758.21 + IGC 2.41.16, still below that line, and its own notes list a multi-GPU large-copy failure on eight B70s, close to our KV-offload shape. So the engine runs the newest compute-runtime release with the IGC it was built against.
