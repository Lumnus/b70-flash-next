# The l35 engine

vLLM's `v0.35.0rc2` with zhaohb's Qwen4Exp XPU branch, the carried upstream PRs and our B70 work on top, for Intel Arc Pro B70 (32 GB). One tree serves every preset: card count, attention, execution precision, drafter and offload are flags and environment switches. The line merges upstream's release branch and its final tag as they land; it never rebases.

| part | source | commit |
|---|---|---|
| vLLM | [`Lumnus/vllm`](https://github.com/Lumnus/vllm/tree/l35) branch `l35` | `34534f032eea523ff28ea63bc28bd19762845023` (version string `dev+b70.l35.g34534f032e`; the numbers on the model pages were taken on its parent `8b5c7c4e0fab0a93c586d261d0a8dee2b340432a`, see [provenance](PROVENANCE.md)). PENDING (the `l35` branch moves to this commit at the cut) |
| vllm-xpu-kernels | [`Lumnus/vllm-xpu-kernels`](https://github.com/Lumnus/vllm-xpu-kernels/tree/l35) branch `l35` | `611481e14f119481ee40965888b81a5197fe8d38`, wheel `0.1.18+l35.k35h.611481e14`. PENDING (the branch moves at the cut) |
| SYCL templates | [intel/sycl-tla](https://github.com/intel/sycl-tla) | `3091ee426b39e870c0f5f7499cbb24678b5a86aa` |

Tested host: AMD EPYC 7402, 256 GB RAM, NVMe, 4× B70. Versions and hashes of every piece: [stack](docs/stack.md).

## Build and run

Install: [INSTALL.md](../INSTALL.md) (the stock packages, our two wheels, the engine tree, the weights, the environment). Then run a preset:

```bash
VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8
DRY=1 VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn2-l35s8d-8     # print the command only
```

`serve.sh` sources the preset's `.env`, reads its `.args`, serves the weights the `.env` names (or `MODEL_PATH`), and puts `$VENV/lib` first on `LD_LIBRARY_PATH`. Presets on disjoint cards run side by side: set `ZE_AFFINITY_MASK`, the port and the `/cache` paths per engine.

<a id="first-start"></a>
**A first start** has no saved expert placement and decodes slower until EPLB has moved under load once. Let it move for a few minutes of real traffic, then put it back to observing; the placement is saved under `/cache/eplb/` and restored on every later start:

```bash
python /opt/b70/vllm-l35/tools/runtime_control.py --url http://127.0.0.1:8000 eplb set --step-interval 300
python /opt/b70/vllm-l35/tools/runtime_control.py --url http://127.0.0.1:8000 eplb set --step-interval 2000000000
```

<a id="host-ram"></a>
## Host RAM

Pinned memory does not count against a container limit, so watch the host's MemAvailable. Each GiB of KV tier is one GiB of pinned host RAM.

| preset | pinned host RAM |
|---|---|
| Flash-Next, 4 cards | the 128 GiB KV tier plus the 49 GiB INT8 PLE table |
| Flash-Next, 2 cards | the 8 GiB KV tier plus 18 GiB of routed experts per card; the PLE table is read from NVMe through a 4 GiB row cache |
| Qwen3.6-35B-A3B and Qwen3.8-27B, 2 cards | the 64 GiB KV tier each |
