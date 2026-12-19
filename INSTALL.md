# Install the b70.8.1 engine (the `l35` line)

Release **0.35.0-b70.8.1**: vLLM `v0.35.0` with our patch set, for Intel Arc Pro B70 cards (Xe2, 32 GB). Everything below uses [uv](https://docs.astral.sh/uv/) and Python 3.12. The compiled wheels are assets of the [GitHub release `v0.35.0-b70.8.1`](https://github.com/Lumnus/b70-flash-next/releases/tag/v0.35.0-b70.8.1); section 3 downloads and verifies them, section 4 builds them from source instead.

There are two ways to get the engine: (a) the fork branch `l35` of `Lumnus/vllm` plus our wheels (section 3), or (b) stock vLLM `v0.35.0` source plus our patch set, plus the same wheels (section 5).

## 1. What is stock and what is ours

The environment has three parts that are ours and everything else stock. Stock means a published wheel from PyPI, the PyTorch XPU index or the vLLM XPU index, pinned in [`l35/requirements-stock.txt`](l35/requirements-stock.txt).

| part | version | origin | where it comes from |
|---|---|---|---|
| PyTorch, torchvision, torchaudio | `2.15.0+xpu`, `0.29.2+xpu`, `2.11.1+xpu` | stock | `https://download.pytorch.org/whl/xpu` |
| `torchcodec` | `0.17.0+cpu` | stock | the same index |
| Triton (base) | `triton 3.9.0+xpu` | stock | `https://wheels.vllm.ai/xpu/` |
| Intel runtimes | `intel-sycl-rt`, `intel-cmplr-lib-rt`, `intel-cmplr-lib-ur`, `intel-cmplr-lic-rt`, `intel-opencl-rt`, `dpcpp-cpp-rt`, `intel-openmp` `2026.2.0`; `oneccl` and `oneccl-devel` `2022.1.2`; `impi-rt 2021.18.1`; `mkl`, `onemkl-*` `2026.1.0`; `tbb 2023.1.0`; `tcmlib 1.5.0`; `umf 1.2.0`; `intel-pti 1.1.0`; `pyzes 0.1.3` | stock | PyPI |
| `auto-round-lib` | `0.16.0` | stock | PyPI |
| `transformers`, `numpy`, `numba`, `ray`, `xgrammar`, `compressed-tensors` and the rest | see the file | stock | PyPI |
| **vLLM** | `0.35.0-b70.8.1` (`l35` `da55021e759c49cfd9b96e5f33cb7ee94f958fc1`: `v0.35.0` plus ours) | **ours** | [`Lumnus/vllm`](https://github.com/Lumnus/vllm) branch `l35`; upstream `v0.35.0` (`4cc0dd4cb95e7cbe783e2532778520cfda95b914`) plus our patches |
| **vllm-xpu-kernels** | `0.1.18+l35.k35h.611481e14` (`611481e14f119481ee40965888b81a5197fe8d38`) | **ours** | [`Lumnus/vllm-xpu-kernels`](https://github.com/Lumnus/vllm-xpu-kernels) branch `l35`; the compiled wheel |
| **triton-xpu** | `3.9.1+gitcfbcbc60.l35` (`cfbcbc607555e3d5d4e58359a93b336294d152af`) | **ours** | `intel-xpu-backend-for-triton` at our `l35` branch; it overlays the stock `triton` files |

Two things about the stock half:

1. torch `2.15.0+xpu` declares `intel-sycl-rt==2026.1.2` and `umf==1.1.0` in its metadata. The tested environment runs the 2026.2.0 runtimes the kernels wheel is built against, so the stock file is installed with `--no-deps` (its pins are complete). Resolving torch's own dependencies instead replaces the runtimes with the 2026.1 set.
2. With `--extra-index-url` and `unsafe-best-match`, an unpinned `torch==2.15.0` resolves to the CUDA build on PyPI. The file pins `+xpu`; do not loosen it.

The compiled wheels (kernels, Triton) and the optional vLLM wheel are built from our branches; section 4 builds them.

## 2. Host

1. Linux with the `xe` kernel driver (6.18 on the tested host), GuC 70.72.1 firmware.
2. compute-runtime **26.40.40196.8**, IGC **2.42.6**, gmmlib **22.10.2**, from Intel's compute-runtime release packages. Older IGC lacks the dp4a operand-order fix the INT8 Triton path needs. When they live in their own directory, set `COMPUTE_RUNTIME` to its library directory and `serve.sh` puts it first on `LD_LIBRARY_PATH`.
3. Python 3.12 and `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`, or `pip install uv`); glibc 2.31 or newer (the pinned `llguidance` wheel is `manylinux_2_31`; on an older glibc uv falls back to a Rust source build). The cards: 4 for the 4-card presets, 2 for the 2-card ones.
4. Host RAM for pinned memory (the KV tier and the PLE table), and an NVMe volume for the 2-card presets: see [Host RAM](l35/README.md#host-ram).
5. oneAPI DPC++ 2026.1 and `gcc-toolset-13` (or GCC 13) only to build the wheels yourself.

## 3. Install path (a): our fork branch

0. The kit (requirements, presets, patches, `serve.sh`) is this repository. Fetch it once; the commands of sections 3, 5 and 8 run from its root:
   ```bash
   git clone -b b70.8.1 https://github.com/Lumnus/b70-flash-next.git /opt/b70/kit && cd /opt/b70/kit
   ```
1. The environment:
   ```bash
   uv venv --python 3.12 /opt/b70/venv
   uv pip install --python /opt/b70/venv/bin/python --no-deps --index-strategy unsafe-best-match \
       -r l35/requirements-stock.txt
   ```
2. vLLM from the branch. It is pure Python on XPU (no native extension), and the engine can run from the checkout, which is how `serve.sh` starts it:
   ```bash
   git clone -b l35 https://github.com/Lumnus/vllm.git /opt/b70/vllm-l35
   ```
   To install it into the environment instead (`VLLM_TARGET_DEVICE=xpu` selects the XPU build; `--no-build-isolation` uses the torch already in the environment):
   ```bash
   VLLM_TARGET_DEVICE=xpu SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0+b70.l35.gda55021e75 \
       uv pip install --python /opt/b70/venv/bin/python --no-deps --no-build-isolation /opt/b70/vllm-l35
   ```
   Pin by commit when you need the exact tree: `git -C /opt/b70/vllm-l35 checkout da55021e759c49cfd9b96e5f33cb7ee94f958fc1`. Without the pretend version the install reads `0.35.1.dev...`. After an install into the environment, `vllm.__version__` carries the sha of the checkout's HEAD (path (b) below: `g4cc0dd4cb9`, the `v0.35.0` sha, because `git apply` leaves the tree uncommitted); the tree is what is equal, not the version string. The built vLLM wheel (below) installs the same way as the other two. The presets run from the checkout (`VLLM_TREE`), so the wheel is optional.
3. Download the wheels from the release and verify them. All three are assets of `v0.35.0-b70.8.1`, with a `SHA256SUMS` file:
   ```bash
   mkdir -p /opt/b70/wheels && cd /opt/b70/wheels
   REL=https://github.com/Lumnus/b70-flash-next/releases/download/v0.35.0-b70.8.1
   curl -fLO "$REL/SHA256SUMS"
   curl -fLO "$REL/vllm_xpu_kernels-0.1.18+l35.k35h.611481e14-cp38-abi3-manylinux_2_28_x86_64.whl"
   curl -fLO "$REL/triton_xpu-3.9.1+gitcfbcbc60.l35-cp312-cp312-manylinux_2_28_x86_64.whl"
   curl -fLO "$REL/vllm-0.35.0+b70.l35.gda55021e75.xpu-cp312-cp312-linux_x86_64.whl"   # optional
   sha256sum -c --ignore-missing SHA256SUMS
   cd /opt/b70/kit
   ```
   | wheel | sha256 | bytes |
   |---|---|---|
   | `vllm_xpu_kernels-0.1.18+l35.k35h.611481e14-cp38-abi3-manylinux_2_28_x86_64.whl` | `71769c83288cbd1bcaea8ab14eeb49c352e10b3664761ef67453a5cfa98d7179` | 234,888,472 |
   | `triton_xpu-3.9.1+gitcfbcbc60.l35-cp312-cp312-manylinux_2_28_x86_64.whl` | `fb3b6d8ebe5b900c66b2ebccc904837a397fb74c6e368e4f1495da53633f8b69` | 631,161,222 |
   | `vllm-0.35.0+b70.l35.gda55021e75.xpu-cp312-cp312-linux_x86_64.whl` (optional) | `ab6a724403fe2f4c8437c43ef174cfcb0713d5abd3ea26057b9fe8f01c7197f9` | 16,819,038 |

   The kernels wheel is ours and compiled; stock `vllm_xpu_kernels 0.1.18` does not carry our ops and fails the presets:
   ```bash
   uv pip install --python /opt/b70/venv/bin/python --no-deps "/opt/b70/wheels/vllm_xpu_kernels-0.1.18+l35.k35h.611481e14-cp38-abi3-manylinux_2_28_x86_64.whl"
   ```
   To build it yourself instead: section 4.
4. The Triton wheel (ours), after the stock `triton`, so its files win:
   ```bash
   uv pip install --python /opt/b70/venv/bin/python --no-deps "/opt/b70/wheels/triton_xpu-3.9.1+gitcfbcbc60.l35-cp312-cp312-manylinux_2_28_x86_64.whl"
   ```
   To build it yourself instead: section 4. The optional vLLM wheel installs with `uv pip install --python /opt/b70/venv/bin/python --no-deps /opt/b70/wheels/vllm-0.35.0+b70.l35.gda55021e75.xpu-cp312-cp312-linux_x86_64.whl`.
5. Check: `/opt/b70/venv/bin/python -c "import torch, vllm_xpu_kernels; print(torch.__version__, torch.xpu.device_count())"` lists your cards.

## 4. Build the wheels yourself

**vLLM** (optional; pure Python on XPU, about a minute; run it after the environment of 3.1, which carries the build tools):

```bash
git clone -b l35 https://github.com/Lumnus/vllm.git /opt/b70/vllm-l35
cd /opt/b70/vllm-l35
git checkout da55021e759c49cfd9b96e5f33cb7ee94f958fc1
export VLLM_TARGET_DEVICE=xpu SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0+b70.l35.gda55021e75
uv build --wheel --no-build-isolation --python /opt/b70/venv/bin/python --out-dir /opt/b70/wheels
```

**vllm-xpu-kernels** (about 4 minutes with a warm ccache, much longer cold; `ccache` on `PATH`):

```bash
uv venv --python 3.12 /opt/b70/build && uv pip install --python /opt/b70/build/bin/python \
    --extra-index-url https://download.pytorch.org/whl/xpu --index-strategy unsafe-best-match \
    torch==2.15.0+xpu cmake ninja 'setuptools<80' setuptools-scm wheel packaging jinja2 regex psutil build
git clone https://github.com/Lumnus/vllm-xpu-kernels.git && git -C vllm-xpu-kernels checkout 611481e14f119481ee40965888b81a5197fe8d38
git clone https://github.com/intel/sycl-tla.git && git -C sycl-tla checkout 3091ee426b39e870c0f5f7499cbb24678b5a86aa
source /opt/intel/oneapi/2026.1/oneapi-vars.sh
export VLLM_CUTLASS_SRC_DIR=$PWD/sycl-tla VLLM_XPU_ENABLE_XE3P=OFF VLLM_XPU_ENABLE_ONEDNN=ON MAX_JOBS=10
export VLLM_XPU_XE2_AOT_DEVICES=bmg-g31-a0 VLLM_XPU_AOT_DEVICES=bmg-g31-a0
export VLLM_VERSION_OVERRIDE=0.1.18+l35.k35h.611481e14
cd vllm-xpu-kernels && /opt/b70/build/bin/python setup.py bdist_wheel --dist-dir=dist --py-limited-api=cp38
```

Toolchain of the release wheel: oneAPI 2026.1 (`icpx 2026.1.0.20260617`), GCC 13, sycl-tla `3091ee426b`, torch `2.15.0+xpu`, ahead-of-time target `bmg-g31-a0`.

**triton-xpu** (`intel-xpu-backend-for-triton`, our `l35` branch at `cfbcbc607555e3d5d4e58359a93b336294d152af`: upstream main, the open pull requests #8122, #8289 and #8391, the release branch's two cache-key reverts, and our INT8 dot fix; see [stack](l35/docs/stack.md#triton)):

```bash
uv venv --python 3.12 /opt/b70/build-triton && uv pip install --python /opt/b70/build-triton/bin/python \
    setuptools wheel build 'cmake<4' ninja nanobind==2.10.2 lit pyelftools
git clone https://github.com/Lumnus/intel-xpu-backend-for-triton.git triton && git -C triton checkout cfbcbc607555e3d5d4e58359a93b336294d152af
cd triton
export MAX_JOBS=8 TRITON_PARALLEL_LINK_JOBS=2 TRITON_WHEEL_NAME=triton-xpu TRITON_WHEEL_VERSION_SUFFIX="+l35"
/opt/b70/build-triton/bin/python -m build --wheel --no-isolation
```

The wheel comes out as `triton_xpu-3.9.1+gitcfbcbc60.l35-cp312-cp312-manylinux_2_28_x86_64.whl`; sha256 of the release wheel `fb3b6d8ebe5b900c66b2ebccc904837a397fb74c6e368e4f1495da53633f8b69`.

## 5. Install path (b): stock vLLM `v0.35.0` plus our patch set

The patch set is one monolithic diff per repository, in [`l35/patches/`](l35/patches/), each against its upstream base. Every file was applied to a fresh checkout of its base and the resulting tree is identical to our `l35` tree.

| patch | base | result | size |
|---|---|---|---|
| `vllm-v0.35.0-to-l35.patch` | vLLM tag `v0.35.0` | `l35` `da55021e75` | 499 files, 125,054 lines |
| `vllm-xpu-kernels-v0.1.18-to-l35.patch` | vllm-xpu-kernels tag `v0.1.18` | `l35` `611481e14f` | 173 files, 44,930 lines |
| `intel-xpu-backend-for-triton-787f62c9-to-l35.patch` | intel-xpu-backend-for-triton `787f62c901` (upstream main of 2026-11-25) | `l35` `cfbcbc6075` | 25 files, 3,200 lines |

sha256 of each file is in [PROVENANCE](l35/PROVENANCE.md#1-code-and-binaries). The same diffs as compare views: [vLLM](https://github.com/Lumnus/vllm/compare/v0.35.0...l35), [kernels](https://github.com/Lumnus/vllm-xpu-kernels/compare/v0.1.18...l35), [Triton](https://github.com/Lumnus/intel-xpu-backend-for-triton/compare/787f62c901...l35).

1. Stock vLLM at the tag, with the patch applied. The kit is the clone of 3.0 (`/opt/b70/kit`):
   ```bash
   KIT=/opt/b70/kit
   git clone https://github.com/vllm-project/vllm.git /opt/b70/vllm-l35
   git -C /opt/b70/vllm-l35 checkout v0.35.0
   git -C /opt/b70/vllm-l35 apply --check "$KIT/l35/patches/vllm-v0.35.0-to-l35.patch"
   git -C /opt/b70/vllm-l35 apply "$KIT/l35/patches/vllm-v0.35.0-to-l35.patch"
   ```
   The tree now equals `l35`; `git apply` leaves it uncommitted. The engine runs from this directory (`VLLM_TREE`), or install it as in 3.2 with `SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0+b70.l35.gda55021e75` set (the version then reads `0.35.0+b70.l35.g4cc0dd4cb9`, see 3.2).
2. The environment and the compiled wheels as in 3.1, 3.3 and 3.4: the vLLM patch does not replace them.
3. To build the kernels and Triton wheels from upstream sources plus the patches instead of from our branches (the commands of section 4 with these checkouts):
   ```bash
   git clone https://github.com/vllm-project/vllm-xpu-kernels.git
   git -C vllm-xpu-kernels checkout v0.1.18
   git -C vllm-xpu-kernels apply "$KIT/l35/patches/vllm-xpu-kernels-v0.1.18-to-l35.patch"
   git clone https://github.com/intel/intel-xpu-backend-for-triton.git triton
   git -C triton checkout 787f62c901a734fdd6125892c7eb4d2adb2aa883
   git -C triton apply "$KIT/l35/patches/intel-xpu-backend-for-triton-787f62c9-to-l35.patch"
   ```
   Then build as in section 4 from `vllm-xpu-kernels` and `triton`. The stock half is the same `l35/requirements-stock.txt`.

## 6. Weights

The model pages list every checkpoint with its revision and checksum: [Flash-Next](l35/models/qwen38-flash-next/meta.md#weights), [Qwen3.6-35B-A3B](l35/models/qwen36-35b-a3b/meta.md), [Qwen3.8-27B](l35/models/qwen38-27b/meta.md), [Qwen4-35B-A3B](l35/models/qwen4-35b-a3b/meta.md). The presets read `/models` and write `/cache`; both are paths you choose (a volume, a bind mount), set once in the preset `.env` or by `MODEL_PATH`.

```bash
uv pip install --python /opt/b70/venv/bin/python --no-deps huggingface_hub   # already in the stock file
hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --revision 4c67bf68 --local-dir /models/qwen3.8-flash-next/W4A16-AutoRound
hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision a22a1744 --local-dir /models/qwen3.8-flash-next/DFlash2
hf download Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound --local-dir /models/qwen3.8-flash-next/Qwen3.8-Flash-Next-W4A8-AutoRound
hf download Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8 --local-dir /models/qwen3.8-flash-next/DFlash2-w8a8
mkdir -p /models/qwen3.8-flash-next/int8-ple
ln -s ../Qwen3.8-Flash-Next-W4A8-AutoRound/ple_ngram_int8_rowscale.safetensors /models/qwen3.8-flash-next/int8-ple/
```

The INT8 PLE table every Flash-Next preset reads comes with our W4A8 checkpoint. For the Intel presets alone, download just the table: `hf download Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound ple_ngram_int8_rowscale.safetensors --local-dir /models/qwen3.8-flash-next/int8-ple`.

Qwen4-35B-A3B (the checkpoint carries its INT8 PLE table, tokenizer and chat template):

```bash
hf download Lumnus/Qwen4-35B-A3B-W4A8-AutoRound --local-dir /models/qwen4-35b-a3b/W4A8-AutoRound-200
hf download Lumnus/Qwen4-35B-A3B-Dflash2-INT8 --local-dir /models/qwen4-35b-a3b/DFlash2-w8a8
ln -s W4A8-AutoRound-200 /models/qwen4-35b-a3b/tokenizer-effortmap
mkdir -p /models/qwen4-35b-a3b/int8-ple
ln -s ../W4A8-AutoRound-200/ple_ngram_int8_rowscale.safetensors /models/qwen4-35b-a3b/int8-ple/
```

The published tokenizer takes the four native reasoning efforts; our serving copy also maps `minimal`, `medium`, `max` and `ultra` onto them.

Both downloads can also be built: the INT8 PLE table from the standard BF16 one ([docs/ple-int8.md](docs/ple-int8.md)), and the 8-bit drafter (`quantize_dflash2_w8a8.py`, see the Flash-Next page; same bytes as `Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8`). The 2-card presets also build an expert store on NVMe at the first start.

## 7. Environment

Presets carry their environment: each `.env` is a `docker --env-file` file (no quotes, no expansion) that `serve.sh` sources, with one comment per switch. The names you set outside a preset:

| name | what it does | default |
|---|---|---|
| `VENV` | the Python environment of section 3 | `/opt/b70/venv` |
| `VLLM_TREE` | the vLLM checkout the engine runs from | `/opt/b70/vllm-l35` |
| `COMPUTE_RUNTIME` | directory with compute-runtime 26.40's libraries, put first on `LD_LIBRARY_PATH` | the system's |
| `MODEL_PATH` | the weights, overriding `SERVE_WEIGHTS` in the preset | the preset's path |
| `DRY=1` | print the command and exit | off |
| `ZE_AFFINITY_MASK` | the cards of this engine (side-by-side engines need disjoint masks) | the preset's |

Inside every preset: `ZE_FLAT_DEVICE_HIERARCHY=FLAT`, the `CCL_*` oneCCL switches, `VLLM_TARGET_DEVICE=xpu`, `VLLM_XPU_*` and `B70_*` engine switches, the compute-runtime debug keys (`NEOReadDebugKeys` and the three it enables), `PYTORCH_ALLOC_CONF=pinned_max_cached_size_mb:1024` (no expandable segments: oneCCL 2022.1.2 crashes with them on torch 2.15), the offline switches (`HF_HUB_OFFLINE` and friends) and the cache directories under `/cache` (`HF_HOME`, `TRITON_CACHE_DIR`, `VLLM_CACHE_ROOT`, `XDG_CACHE_HOME`, `TMPDIR`; keep `TMPDIR` short, zmq socket paths are limited to 107 characters). [docs/switches.md](docs/switches.md) lists the engine switches.

## 8. Launch

`serve.sh` sources the preset's `.env`, reads its `.args` (one flag per line), serves the weights the `.env` names and appends your extra flags. It runs from the kit root so the chat-template paths resolve.

If you installed vLLM into the environment (3.2, second form, or the vLLM wheel), do not set `VLLM_TREE`: a checkout on the path shadows the installed copy. `serve.sh` then runs the installed copy.

```bash
export VENV=/opt/b70/venv VLLM_TREE=/opt/b70/vllm-l35   # run from the checkout; drop VLLM_TREE after an install
cd /opt/b70/kit
l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8                      # D8-8, 4 cards, 16 slots, W4A8, dense
l35/engine/serve.sh qwen38-flash-next qfn4-l35s8d-8                      # S8-8, 4 cards, sparse
l35/engine/serve.sh qwen38-flash-next qfn4-l35d16d-8                     # D16-8, 4 cards, Intel W4A16, BF16
l35/engine/serve.sh qwen38-flash-next qfn4-l35s16d-8                     # S16-8, 4 cards, sparse, BF16
l35/engine/serve.sh qwen38-flash-next qfn2-l35d8d-8                      # D8-8, 2 cards (0 and 3), 4 slots
l35/engine/serve.sh qwen38-flash-next qfn2-l35s8d-8 --port 8001          # S8-8, 2 cards
l35/engine/serve.sh qwen38-flash-next qfn4-l35s16d-8h                    # S16-8, vision on CPU
l35/engine/serve.sh qwen38-flash-next qfn1-l35d8d-8                      # D8-8 demo on one card (needs the expert store a 2-card preset built)
l35/engine/serve.sh qwen38-27b q38-27b-l35-8                             # Qwen3.8-27B, 2 cards
l35/engine/serve.sh qwen36-35b-a3b q36-35b-l35-8                         # Qwen3.6-35B-A3B, 2 cards
DRY=1 l35/engine/serve.sh qwen38-flash-next qfn4-l35d8d-8                # print the command only
```

```bash
l35/engine/serve.sh qwen4-35b-a3b q4m2-l35d8d-8                          # Qwen4-35B-A3B dense, 2 cards (1 and 2), port 8001
l35/engine/serve.sh qwen4-35b-a3b q4m1-l35d8d-8                          # dense, 1 card
l35/engine/serve.sh qwen4-35b-a3b q4m2-l35s8d-8                          # sparse, 2 cards
l35/engine/serve.sh qwen4-35b-a3b q4m1-l35s8d-8                          # sparse, 1 card (fallback)
```

Qwen4-35B-A3B: see the [model page](l35/models/qwen4-35b-a3b/meta.md).

The first start has no saved expert placement and decodes slower until EPLB has moved once under load: [Build and run, step 7](l35/README.md#first-start). Check the server:

```bash
curl -s http://127.0.0.1:8000/v1/models
```
