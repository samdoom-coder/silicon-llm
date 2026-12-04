# Zero-`libcuda` T4 launcher — scope

Status: **scoped, not implemented.** The engine still loads its SM75 cubin through
`libcuda.so` (`cuModuleLoadData` + `cuLaunchKernel`). This document is the concrete
port plan for replacing that with `/dev/nvidia*` ioctls.

## Target

- GPU: Tesla T4, TU104, PCI `10de:1eb8`, compute capability 7.5 (SM75)
- Driver: 580.178.04
- Device nodes: `/dev/nvidia0`, `/dev/nvidia1`, `/dev/nvidiactl`
- Existing artifact: `qwen06_sm75.cubin` (60 KB), with one `.text.<kernel>`
  section per kernel (`q8gemv`, `q8gemm16`, `rmsnorm`, `ropeb`, `attnb`, ...)

## Turing object classes

These differ from the SM86 paths in `llm.asm`:

| Object | Class |
|---|---:|
| `TURING_CHANNEL_GPFIFO_A` | `0xC46F` |
| `TURING_COMPUTE_A` | `0xC5C0` |
| `TURING_USERMODE_A` | `0xC461` |
| `NV01_ROOT_CLIENT` / `NV01_DEVICE_0` / `NV20_SUBDEVICE_0` | `0x0` / `0x80` / `0x2080` |
| `FERMI_VASPACE_A` | from `nvrm_consts.inc` |
| `KEPLER_CHANNEL_GROUP_A` | `0xA06C` |

`llm.asm` allocates `AMPERE_CHANNEL_GPFIFO_A (0xC56F)` and
`AMPERE_COMPUTE_B (0xC7C0)`. Both must become the Turing classes above.

## QMD: Turing is v02_02, not v03_00

This is the main difference from the existing SM86/Ada code.

- Ampere/Ada use **QMD v03_00**, 256 bytes.
- Turing uses **QMD v02_02**, 256 bytes (`u32[64]`).
- `QMD_MAJOR_VERSION = 2`, `QMD_VERSION = 2`.
- `SASS_VERSION = 0x75` (Ampere is `0x86`, Ada `0x89`).
- v02_02 has a **64-bit program address**, `REGISTER_COUNT_V`, and
  `SHARED_MEMORY_SIZE`; the field positions come from
  NVIDIA `open-gpu-doc` `classes/compute/clc5c0qmd.h`.

Do not reuse the v03 QMD fill code from `kernels/sm86/dense/gpu_model.asm`.
It will place fields at the wrong offsets.

## Driver ABI

`NV_CHANNEL_ALLOC_PARAMS` changed size across releases:

- R610: 376 bytes (`hHandleVASpace@32`, `userdOffset@72`, `engineType@136`)
- R595: 368 bytes (`hUserdMemory@32`, `userdOffset@64`, `engineType@128`)

R580 is probably the 368-byte layout, but the launcher should probe both like
`nvrm.asm` does: try 376 bytes, retry 368 on `NV_ERR_INVALID_ARGUMENT (0x1f)`
or `NV_ERR_INVALID_PARAM_STRUCT (0x20)`.

## Port plan

### Stage 1 — `hello` on GPU 1

No LLM, no weights. One trivial SM75 kernel (`out[tid] = tid*3 + base`, 256
threads), one QMD, one DMA readback. This validates:

1. `/dev/nvidiactl` open + `NV01_ROOT_CLIENT`
2. device/subdevice allocation
3. VASpace + channel group + `TURING_CHANNEL_GPFIFO_A`
4. `TURING_USERMODE_A` BAR0 doorbell mapping
5. QMD v02_02 fill + pushbuffer + compute kickoff
6. DMA copy back and compare

If this does not pass, nothing above it matters.

### Stage 2 — one real kernel

Extract `.text.q8gemv` from `qwen06_sm75.cubin` (readelf shows the sections and
sizes), allocate/upload the Q8 weights and scales, build the QMD with the
kernel's SASS address and 256-thread CTA, launch, and compare the output
against the current `libcuda` path. Repeat for `q8gemm16`, `rmsnorm`, etc.

### Stage 3 — full engine

Replace `t4ptx.GPU` with an NVRM launcher that has the same `launch()` API.
The Python engine and all PTX/cubin kernels stay unchanged. Keep the
`libcuda` path selectable for A/B validation.

### Stage 4 — validate

Same checks as now: kernel unit tests, HF logits cosine, greedy tokens,
prefill/decode throughput.

## Risks

- A wrong QMD v02 field or channel class can hang the GPU or wedge the driver.
  Test on GPU 1, not GPU 0, and expect to reset/reload the driver.
- R580's channel ABI may differ from R595/R610.
- BAR0 doorbell and pushbuffer layout must match what the channel expects.
- No GSP firmware work is needed: `nvidia.ko` already initialized the GPU; this
  is only object/channel/queue setup.

## Rough effort

This is a multi-day driver port, not a one-afternoon patch. The kernel side is
already done: `qwen06_sm75.cubin` contains the SM75 SASS and per-kernel
sections that the launcher would map.

## Safer intermediate already shipped

`T4PTX_CUBIN=qwen06_sm75.cubin` loads the precompiled SM75 SASS instead of
JIT-compiling PTX. It removes the PTX JIT step but still uses `libcuda`.
