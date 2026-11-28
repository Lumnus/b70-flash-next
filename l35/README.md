# The l35 engine

vLLM's `v0.34.1rc0` release cut with zhaohb's Qwen4Exp XPU branch, the carried upstream PRs and our B70 work on top, for Intel Arc Pro B70 (32 GB). One tree serves every preset: card count, attention, execution precision, drafter and offload are flags and environment switches. The line merges upstream's release branch and its final tag as they land; it never rebases.

| part | source | commit |
|---|---|---|
| vLLM | [`Lumnus/vllm`](https://github.com/Lumnus/vllm/tree/l35) branch `l35` | `8dd2a034e8b708d963f3e41db8583500c8c6cfc5` (version string `dev+b70.l35.g8dd2a034e8`) |
| vllm-xpu-kernels | [`Lumnus/vllm-xpu-kernels`](https://github.com/Lumnus/vllm-xpu-kernels/tree/l35) branch `l35` | `999c6dedaf2da84f1fee457344dbe3e0e3d80e9a`, wheel `0.1.18.dev0+l35.k35d.5c6cadd79` |
| SYCL templates | [intel/sycl-tla](https://github.com/intel/sycl-tla) | `3091ee426b39e870c0f5f7499cbb24678b5a86aa` |

Tested host: AMD EPYC 7402, 256 GB RAM, NVMe, 4× B70. Versions and hashes of every piece: [stack](docs/stack.md).

## Build and run

The commands behind our environment, with our paths as placeholders. They follow that environment piece by piece; a clean machine has not run them end to end.

1. **Host.** Linux with the `xe` driver (6.18 on our host), compute-runtime **26.40.40196.8**, IGC **2.42.6** and gmmlib 22.10.2 from Intel's compute-runtime release packages. When they live in their own directory, point `COMPUTE_RUNTIME` at its libraries and `serve.sh` puts them first on `LD_LIBRARY_PATH`. oneAPI DPC++ 2026.1 for the kernels build.

2. **The Python environment** (Python 3.12):
   ```bash
   git clone -b l35 https://github.com/Lumnus/vllm.git /opt/b70/vllm-l35
   uv venv --python 3.12 /opt/b70/venv
   uv pip install --python /opt/b70/venv/bin/python --index-strategy unsafe-best-match \
       --extra-index-url https://download.pytorch.org/whl/xpu \
       -r /opt/b70/vllm-l35/requirements/xpu.txt torch==2.15.0+xpu intel-sycl-rt==2026.2.0 oneccl==2022.1.2
   ```
   The engine runs from the source tree: `serve.sh` puts `VLLM_TREE` on `PYTHONPATH`.

3. **vllm-xpu-kernels, a whole wheel.** A build venv with `torch==2.15.0+xpu cmake ninja 'setuptools<80' setuptools-scm wheel packaging jinja2 regex psutil build`; ccache on `PATH` makes later builds incremental.
   ```bash
   git clone -b l35 https://github.com/Lumnus/vllm-xpu-kernels.git
   git clone https://github.com/intel/sycl-tla.git && git -C sycl-tla checkout 3091ee426b39e870c0f5f7499cbb24678b5a86aa
   source /opt/intel/oneapi/2026.1/oneapi-vars.sh
   export VLLM_CUTLASS_SRC_DIR=$PWD/sycl-tla VLLM_XPU_ENABLE_XE3P=OFF VLLM_XPU_ENABLE_ONEDNN=ON MAX_JOBS=10
   export VLLM_XPU_XE2_AOT_DEVICES=bmg-g31-a0 VLLM_XPU_AOT_DEVICES=bmg-g31-a0 VLLM_VERSION_OVERRIDE=0.1.18.dev0+l35.k35d.5c6cadd79
   cd vllm-xpu-kernels && python setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp38
   uv pip install --python /opt/b70/venv/bin/python --no-deps dist/*.whl
   ```

4. **Triton:** `triton_xpu 3.9.1+gitcfbcbc60.l35` ([stack](docs/stack.md#triton)), into the same venv with `--no-deps`.

5. **Weights:** [Flash-Next](models/qwen38-flash-next/meta.md#weights) · [Qwen3.6-35B-A3B](models/qwen36-35b-a3b/meta.md) · [Qwen3.8-27B](models/qwen38-27b/meta.md).

6. **Run.** Presets on disjoint cards run side by side: set `ZE_AFFINITY_MASK`, the port and the `/cache` paths per engine.
   ```bash
   VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8
   DRY=1 VLLM_TREE=/opt/b70/vllm-l35 l35/engine/serve.sh qwen38-flash-next qfn2-l35s8d-8     # print the command only
   ```
   `serve.sh` sources the preset's `.env`, reads its `.args`, serves the weights the `.env` names (or `MODEL_PATH`), and puts `$VENV/lib` first on `LD_LIBRARY_PATH`.

7. **A first start** has no saved expert placement and decodes slower until EPLB has moved under load once. Let it move for a few minutes of real traffic, then put it back to observing; the placement is saved under `/cache/eplb/` and restored on every later start:
   ```bash
   python /opt/b70/vllm-l35/tools/runtime_control.py --url http://127.0.0.1:8000 eplb set --step-interval 300
   python /opt/b70/vllm-l35/tools/runtime_control.py --url http://127.0.0.1:8000 eplb set --step-interval 2000000000
   ```

## Host RAM

Pinned memory does not count against a container limit, so watch the host's MemAvailable. Each GiB of KV tier is one GiB of pinned host RAM.

| preset | pinned host RAM |
|---|---|
| Flash-Next, 4 cards | the 128 GiB KV tier plus the 49 GiB INT8 PLE table |
| Flash-Next, 2 cards | the 8 GiB KV tier plus 18 GiB of routed experts per card; the PLE table is read from NVMe through a 4 GiB row cache |
| Qwen3.6-35B-A3B and Qwen3.8-27B, 2 cards | the 64 GiB KV tier each |
