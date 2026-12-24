<!-- Copyright (c) 2026 Hygon Information Technology Co., Ltd. -->
<!-- SPDX-License-Identifier: MIT -->

# fused multi-head attention

The HCU examples in `example_hcu/ck_tile/01_fmha/` run CK Tile fused multi-head attention (FMHA).

## Directory layout

- The example launch interfaces are [fmha_fwd.hpp](fmha_fwd.hpp) and [fmha_bwd.hpp](fmha_bwd.hpp). The [forward runner](fmha_fwd_runner.hpp) and [backward runner](fmha_bwd_runner.hpp) prepare inputs and validate results.
- Library kernels live in [include/ck_tile/ops/fmha/kernel/](../../../include/ck_tile/ops/fmha/kernel/). The packed FP16/BF16 kernels share the Dropout implementation in [block_dropout.hpp](../../../include/ck_tile/ops/fmha/block/block_dropout.hpp).
- [generate.py](generate.py) uses [codegen/](codegen/) to generate kernel instances and dispatch code.
- [tests/](tests/) contains HCU code generation and numerical regression tests. The ROCm shell suites in [script/](script/) also cover configurations outside the gfx936/gfx938 builds.
- [benchmarks/](benchmarks/) contains the benchmark drivers, scripts and performance reports for [FP16/BF16](benchmarks/FMHA_FP16_BF16_PERF.md) and [FP32/TF32](benchmarks/FMHA_FP32_TF32_PERF.md).

## Build

Run the commands in this README from the repository root in a DTK environment.
For a fresh build, set `CK_GPU_TARGETS` for the [CMake wrapper](../../../script/cmake-ck-dev.sh).
The default configuration uses receipt 3 for FP16/BF16 in both directions.

```bash
arch=gfx936  # or gfx938
mkdir build && (
  cd build && CK_GPU_TARGETS="$arch" bash ../script/cmake-ck-dev.sh ..
) && cmake --build build --parallel 16 --target tile_example_fmha_fwd tile_example_fmha_bwd
```

The executables are in `build/bin/`. For an existing build, use the CMake
commands in the relevant precision section to change the generated instances.

## Pure FP32 training on gfx936 and gfx938

With `-prec=fp32`, Q, K, V, O, dO, dQ, dK and dV are FP32. Both passes use
FP32 for GEMM operands, accumulation and softmax without converting to FP16 or BF16.

From the repository root, use an existing DTK build directory and set both
receipts to 800 for FP32 only, or 802 to include the default FP16/BF16 kernels
(receipt 3). Set `arch` to the target device.

```bash
arch=gfx938  # or gfx936
receipt=800
cmake -S . -B build -DGPU_TARGETS="$arch" -DBUILD_EXAMPLE=ON \
  -DFMHA_FWD_ENABLE_APIS=fwd -DFMHA_FWD_RECEIPT="$receipt" -DFMHA_BWD_RECEIPT="$receipt" \
  -DFMHA_FWD_OPT_DIM=32,48,64,96,128,192,256 -DFMHA_BWD_OPT_DIM=32,64,128 \
  -DFMHA_MASK_IMPL=simplified -DFMHA_FWD_KERNEL_FILTER= -DFMHA_BWD_KERNEL_FILTER=
cmake --build build --target tile_example_fmha_fwd tile_example_fmha_bwd -j 16
```

Run both examples and the regression tests from the repository root.

```bash
build/bin/tile_example_fmha_fwd -prec=fp32 -b=1 -h=1 -s=37 -s_k=53 -d=64 -lse=1 -v=1 -kname=1
build/bin/tile_example_fmha_bwd -prec=fp32 -b=1 -h=1 -s=37 -s_k=53 -d=64 -v=1 -kname=1
python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_codegen.py
python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_fp32.py build/bin --arch "$arch" --jobs 4
```

This build supports head dimensions 1–256 for FWD (row-major V) and 1–128 for
BWD. Q/K and V may have different head dimensions. Batch and variable-length
group modes support GQA/MQA, padding, causal and sliding window masks, bias
and its gradient, ALiBi, dropout replay and sink. Use the default `simplified`
mask implementation for FP32/TF32 sliding windows. The cache APIs are separate.

`-kname=1` prints the selected kernel. With `-v=1`, both examples should report `valid:y`.
The FP32 examples compare against a CPU reference with `atol=rtol=1e-5` for
O and LSE and `atol=rtol=1e-4` for gradients. See the
[FP32 results](benchmarks/FMHA_FP32_TF32_PERF.md#fp32) for timings against PyTorch 2.14.1 Eager.

## TF32 training on gfx936 and gfx938

TF32 uses the same FP32 tensors and supports the same features as FP32.
Only GEMM operands use TF32. Accumulation, softmax, exp, LSE and gradient
reductions remain FP32.

Run the [CMake commands above](#pure-fp32-training-on-gfx936-and-gfx938) with
`receipt=810` for TF32 only or `receipt=812` for both FP32 and TF32. Run the following checks after rebuilding.

```bash
build/bin/tile_example_fmha_fwd -prec=tf32 -b=1 -h=8 -s=512 -s_k=512 -d=128 -lse=1 -v=1 -kname=1
build/bin/tile_example_fmha_bwd -prec=tf32 -b=1 -h=8 -s=512 -s_k=512 -d=128 -v=1 -kname=1
python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_fp32.py build/bin --prec tf32 --arch "$arch" --jobs 4
```

The standalone TF32 BWD example reconstructs O and LSE on the CPU using TF32
GEMM operands. See the [accuracy checks](benchmarks/FMHA_FP32_TF32_PERF.md#accuracy) for
both modes against strict FP32 Eager and the [TF32 results](benchmarks/FMHA_FP32_TF32_PERF.md#tf32)
for timings with TF32 enabled in PyTorch.

For training, set `data_type` to `"fp32"` or `"tf32"` in both `fmha_fwd_traits`
and `fmha_bwd_traits`. Pass the actual FWD outputs O and LSE (`-lse=1`) to BWD
and allocate `launcher.workspace_size` bytes as in [benchmark_fp32.cpp](benchmarks/benchmark_fp32.cpp).

On gfx938, FP32 Batch backward with D=128 and S=2048 can reuse score
gradients across the dK, dV and dQ kernels. Causal attention stores the
lower triangle of 32×32 tiles. For dense attention the launcher can group
heads across batches when all affected strides permit it. Each pass fits
the workspace selected by the launcher, including the last partial group.

The gfx938 FP32 path can also share dS for unmasked D=64 at S=512,
1024 and 2048. The default dS budget is 256 MiB. For example, eight
heads at S=2048 use 128 MiB for dS, compared with 4 MiB for dQ scratch.
Use the launcher overload with an explicit byte budget to limit this
allocation. With a zero budget the D=64 FP32 path uses the vector kernel.
Always allocate the full workspace size reported by the launcher.

With receipt 812 and Batch Dropout instances enabled, build the benchmark
and check the keep rate independently of mask replay.

```bash
cmake --build build --target tile_fmha_fp32_benchmark -j 16
for prec in fp32 tf32; do
  python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_fp32.py build/bin \
    --arch "$arch" --prec "$prec" --op dropout
done
```

## HCU extended forward validation

The gfx936/gfx938 generators provide FP16/BF16 append-KV, split-KV and paged-KV
prefill instances. QK uses MMAC 16x64x32; PV uses 16x32x64 with an LDS probability
layout conversion. Split/paged prefill use head-dimension buckets 64 and 128.

To enable the extended APIs in an existing HCU CMake build, configure from the
repository root (retain the compiler and toolchain settings of that build):

```bash
cmake -S . -B build \
  -DFMHA_FWD_ENABLE_APIS=all \
  -DFMHA_FWD_RECEIPT=600 -DFMHA_FWD_OPT_DIM=64,128 \
  '-DFMHA_FWD_KERNEL_FILTER=*_psddv_nlogits_nbias_nmask_nlse_*,*_batch*_psdv_*@*_batch*_psskddv_*_nsink,*_psskddv*,*_pssk_*_nskip_*_nsink'
cmake --build build --target tile_example_fmha_fwd -j 16
python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_codegen.py
python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_extended_fwd.py \
  build/bin/tile_example_fmha_fwd --output build/fmha_validation
```

Receipt 600 includes the split-KV softcap instances required by this suite;
receipt 4 excludes them. The numerical suite checks 104 cases against the runner's CPU reference,
including actual API names to detect fallback. It covers both data types and head
buckets, uneven/empty splits, GQA decode, causal/sliding masks, bias, softcap,
head-dimension tails for split-KV, group-mode paged prefill, cache indirection,
append-KV and both rotary layouts. The paged runner requires page sizes divisible
by 128. This configuration excludes sink and FP8; this suite does not validate
backward or performance.

For the D=64 split/paged edge cases, use this smaller receipt 600 build instead.
It checks negative score scales, per-head sinks in GQA decode, a sliding window
with an empty first split, and rejection of effective lengths when automatic
split selection chooses multiple splits.

```bash
cmake -S . -B build \
  '-DFMHA_FWD_ENABLE_APIS=fwd;fwd_splitkv;pagedkv_prefill' \
  -DFMHA_FWD_RECEIPT=600 -DFMHA_FWD_OPT_DIM=64 -DFMHA_MASK_IMPL=simplified \
  '-DFMHA_FWD_KERNEL_FILTER=*_psddv_nlogits_nbias_nmask_nlse_ndropout_*,*_batch*_psdv_*@*_batch*_psskddv_nlogits_nbias_*mask_lse_nsquant_*pagedkv_*,*_batch*_pssk_nlogits_nbias_mask_nlse_nskip_nsquant_pagedkv_*'
cmake --build build --target tile_example_fmha_fwd -j 16
python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_extended_fwd.py \
  build/bin/tile_example_fmha_fwd --edge-cases --hdim 64 --output build/fmha_edges
```

## HCU backward Dropout

For FP16/BF16 on gfx936/gfx938, receipts 3 and 802 use the load policy:
`rand_val_ptr` must contain the bytes captured by FWD, with valid row, head
and batch strides. Load does not consume seed/offset.
Receipts 2, 4, 300, 400, 600 and 700 use a separate replay policy
matching the 16x64 QK tiles of `qr_async`. They accept host values or device
pointers for the same FWD seed/offset. Replay without random-value output accepts
a null `rand_val_ptr` and zero strides. Receipt 600 also generates a replay
variant that writes random bytes for validation.

The backward example selects the policy of the generated instance. With
`-v=1` and Dropout enabled it checks random bytes when storage is available.
In this validation mode, `-s_randval=0` skips the byte check; the load policy
still needs the FWD bytes. Use `-s_randval=1` to require a storage instance.
The latter fails for replay-only builds such as receipt 400.

On gfx936/gfx938, FP16, BF16, FP32 and TF32 use 16 extra Philox bits
at the keep threshold for 24-bit sampling. Stored bytes still use `byte <= floor(255 * (1 - p_drop))`, but
boundary bytes can differ from earlier builds. Use the same CK version,
architecture and logical head and row indices for FWD and replay.
FP16/BF16 use the basic lane mapping on gfx936 and LitLts on gfx938.
FP32/TF32 use the basic mapping on both. For FP32/TF32 GQA with Dropout,
use `-pack_gqa=0` in FWD when BWD uses the original query heads.

Group random bytes use physical Q offsets and sequence-local K indices.
When saving them, set `seqlen_q` to the total physical Q length and
`fmha_fwd_args::max_seqlen_k` to the longest valid K length. The default
`-1` checks the row stride against the full physical `seqlen_k` instead.
The caller must ensure the totals and maxima match the device length
arrays; the launcher does not read them back.

## FP16/BF16 on gfx936 and gfx938

Receipt 3 builds both batch and packed Group (`-mode=1`)
FP16/BF16 forward and backward. Receipt 400 selects Group backward only.
Use head dimensions divisible by 8 up to 128 for both directions. Backward
also handles dimension tails down to 1. Bias, dBias, sink gradients and
deterministic backward are unavailable for these types. The backward launcher
rejects sink arguments even when validation is disabled. gfx946 retains its
batch-only backward path.

For packed backward, pass cumulative physical Q and KV offsets of length
`batch + 1`, total storage lengths in `seqlen_q/k`, and the largest valid
per-sample lengths in `max_seqlen_q/k`. Supply logical lengths for padded
sequences. Reuse the corresponding forward O and LSE. For GQA, reduce dK and
dV over query heads sharing the same KV head.

For packed `[heads, total_tokens, D]` MHA with D=64 or 128 and no padding
or bias, use `-lse=1` and `-mask=0` or `-mask=t`. Forward uses online
softmax. Backward shares Q and dO tiles and accumulates dQ in the existing
FP32 workspace. With Dropout, the packed forward path requires receipt 4
and packed backward requires replay without storing bytes. Load and replay
with byte output use the generic backward kernel. Other supported layouts
and masks use the generic kernels.
In receipts 3 and 4, Batch and Group support both
`-DFMHA_MASK_IMPL=simplified` (default) and
`-DFMHA_MASK_IMPL=generic`. Both honor finite left windows such as `-mask=t:1,0`.
This example permits only the current key and its immediate predecessor.
Kernels scale scores before applying the mask, including for negative
`-scale_s` (forward) and `-scale` (backward).

```bash
build/bin/tile_example_fmha_bwd -prec=fp16 -mode=1 -b=2 -h=8 -s=65,127 -s_k=65,127 -d=64 -kname=1 -v=1
build/bin/tile_example_fmha_bwd -prec=bf16 -mode=1 -b=2 -h=8 -s=65,127 -s_k=65,127 -d=128 -mask=t -kname=1 -v=1
```

For PyTorch integration on gfx936/gfx938, configure both directions with
`-DFMHA_FWD_RECEIPT=4 -DFMHA_BWD_RECEIPT=4`. Pass the same `p_drop`, seed and
offset to both calls. The backward launcher derives `p_undrop = 1.f - p_drop`.
Set `is_store_randval=false` in the backward traits to replay the mask without
a `rand_val_ptr` buffer.

```bash
build/bin/tile_example_fmha_bwd -prec=bf16 -mode=1 -b=2 -h=8 -s=65,127 -s_k=65,127 -d=128 -mask=t -p_drop=0.22 -s_randval=0 -kname=1 -v=1
```

The launcher checks that `0 <= p_drop < 1` and `has_dropout == (p_drop > 0)`.
Load/store policies require a buffer with non-overlapping strides and 32-bit
offsets within each sequence. Device seed and offset pointers must both be
valid when generating or replaying the mask.

Backward normally computes the row sum as `(1 - p_drop) * dot(O, dO)`.
Rounding O can introduce a small error that accumulates in dK across many
queries. Both packed and generic kernels can recompute the sum in FP32
from the softmax probabilities and the masked `dO @ Vᵀ` before applying
the inverse keep probability. Use the actual FWD outputs O, LSE and the
same Dropout mask when checking the gradients.

The dQ and dK products accumulate in FP32 and can include the residual
lost when rounding dS to the input type. FP16 also splits dS by magnitude
to protect small gradients from underflow and large ones from overflow.
For the FP16 PV and dV products, the kernels scale probabilities by 2^15
and undo the scaling in FP32. Each Batch or Group backward iteration
clears its dQ accumulation buffer, including when reusing a workspace.

Receipt 4 also provides `bf16_fp32kv` for Batch backward only on gfx936/gfx938.
Select it via `fmha_bwd_traits::data_type`; it is not a `-prec` option.
Inputs, O, dO and dQ remain BF16; dK and dV pointers must refer to
FP32 storage, with strides measured in FP32 elements. This variant lets a GQA
caller sum query-head groups in FP32 before converting the final gradients to
BF16. The existing `bf16` key retains BF16 dK/dV storage.

Use [test_hcu_fmha.py](tests/test_hcu_fmha.py) with the option matching the build.
Receipt 3 uses `--full` for fixed-length tests and `--varlen` for packed cases
including padding, empty rows and GQA. Receipt 4 uses `--receipt4` for packed
forward, backward, finite windows, negative scales and Dropout replay.
Use `--benchmark build/bin/tile_fmha_fp16_bf16_benchmark` with `--varlen` or
`--receipt4` to check large logits, dQ and dK cancellation, error accumulation
across queries, FP16 underflow and gradient range. The C++ benchmark option
`--logical-lengths` passes explicit logical lengths equal to physical lengths
to exercise generic Group backward on the same tensors as the packed path.
Receipt 4 also checks Dropout sampling, replay, overflow, underflow and
invalid arguments.

With Batch forward and backward instances enabled, run `--batch-repeat`
with `--benchmark` and `--output` to check dQ workspace reuse, multi-tile
softmax and cancellation. The benchmark option `--batch` accepts one
sequence without Dropout.

With Batch FWD dropout instances enabled, run `--batch-dropout` with
`--fwd` and `--output` to check the Philox mapping for host and device seeds.
Run `--windows` with Batch and Group instances enabled to check finite
windows, negative scales and effective KV lengths. To check the
backward policy alone, pass `--replay` with `--bwd` and `--output`.
The `--receipt4` and `--replay` suites enable `CK_TILE_FMHA_BWD_DEBUG_D=1`.
For packed FP16/BF16, validation records which rows recomputed D. It checks
those rows against `sum(P * masked_dP)` and the others against
`(1 - p_drop) * dot(O, dO)` using the stored O. The timed launch does not
allocate or write row flags.

The following checks use a receipt 3 build with the default dimensions and no kernel filters.

```bash
cmake --build build --parallel 16 --target tile_example_fmha_fwd \
  tile_example_fmha_bwd tile_fmha_fp16_bf16_benchmark
python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_codegen.py
python3 -B example_hcu/ck_tile/01_fmha/tests/test_hcu_fmha.py \
  --fwd build/bin/tile_example_fmha_fwd \
  --bwd build/bin/tile_example_fmha_bwd \
  --benchmark build/bin/tile_fmha_fp16_bf16_benchmark \
  --output build/fmha_regression --varlen
```

## Performance benchmarks

Both benchmarks validate O, LSE, dQ, dK and dV against strict FP32 Eager.
They time CK and PyTorch 2.14.1 Eager on the same idle HCU using HIP events.
The reports include the build and test commands for each precision.

- [FP16/BF16](benchmarks/FMHA_FP16_BF16_PERF.md#reproduce) uses receipt 4
  and packed Group inputs with Dropout probabilities 0 and 0.22. Timed
  Eager calls use the input dtype. Precision checks reuse the CK mask.
- [FP32/TF32](benchmarks/FMHA_FP32_TF32_PERF.md#reproduce) uses receipts
  800 and 810 respectively, with Batch inputs and no Dropout. Eager timing
  disables TF32 for FP32 and allows it for TF32.

Pass `--check-speedup` to either Python benchmark to fail a run if the CK
median time exceeds the Torch Eager median for any case in either direction.
The check applies to each invocation before results from separate runs are combined.

## Kernel

The library defines [FmhaFwdKernel](../../../include/ck_tile/ops/fmha/kernel/fmha_fwd_kernel.hpp)
and the [backward kernels](../../../include/ck_tile/ops/fmha/kernel/fmha_bwd_kernel.hpp).
The forward template combines a [tile partitioner](../../../include/ck_tile/ops/fmha/kernel/fmha_fwd_tile_partitioner.hpp),
an [FMHA pipeline](../../../include/ck_tile/ops/fmha/pipeline/) and an
[epilogue](../../../include/ck_tile/ops/epilogue/) that writes the output.

## Codegen

[CMakeLists.txt](CMakeLists.txt) invokes [generate.py](generate.py) to list and
write C++ sources under `build/example_hcu/ck_tile/01_fmha/` for the build above.
The forward template `FMHA_FWD_KERNEL_BODY_TEMPLATE` is in
[codegen/ops/fmha_fwd.py](codegen/ops/fmha_fwd.py). The backward templates are in
[codegen/ops/fmha_bwd.py](codegen/ops/fmha_bwd.py).

## Executable

The entry points are [example_fmha_fwd.cpp](example_fmha_fwd.cpp) and
[example_fmha_bwd.cpp](example_fmha_bwd.cpp). Use `build/bin/tile_example_fmha_fwd -?`
or `build/bin/tile_example_fmha_bwd -?` to list the current options.
The following excerpt lists parser options. The available kernels depend on the
architecture, API, receipt and build filters.

```text
args:
          -v    0:no validation, 1:CPU validation, 2:GPU validation (experimental) (default:1)
       -mode    kernel mode. 0:batch, 1:group (default:0)
          -b    batch size (default:2)
          -h    num of head, for q (default:8)
        -h_k    num of head, for k/v, -1 means equal to h (default:-1)
                if not equal to h, then this is GQA/MQA case
          -s    seqlen_q. if group-mode, means the average value of seqlen_q (default:3328)
                total_seqlen_q = seqlen_q * batch, and seqlen_q per batch may vary
                also with "-s=s0,s1,s2..." comma-separated ints to set per batch seqlen (group mode)
        -s_k    seqlen_k (including new key/value), -1 means equal to s (default:-1)
                also with "-s_k=s0,s1,s2..." comma-separated ints to set seqlen per batch (group mode)
     -s_qpad    seqlen_q stride between 2 batches (group-mode optional) (default:-1)
                Provide positive strides per-batch to simulate physical padding on Q
     -s_kpad    seqlen_k stride between 2 batches, currently used in group-mode only  (default:-1)
                for kv-cache case, each batch [1,s,h,d]/[1,h,s,d] can have a stride
                along seqlen, instead of packed, same as xformer kv_padding,
                must be greater than or equal to s_k
          -d    head dim for q, k (default:128)
        -d_v    head dim for v, -1 means equal to d (default:-1)
    -scale_s    scale factor of S. 0 means equal to 1/sqrt(hdim). (default:0)
     -qscale    n or 0, no scaling (default:n)
                pt or 1, per-tensor scale
                bs or 2, block scale
                kvbs or 3, Q per-tensor, K/V per-page block scale, only in batch_prefill
                mx or 4, microscaling (exclusively for mxfp8/mxfp4)
      -iperm    permute input (default:1)
                if true, will be b*h*s*d, else b*s*h*d
      -operm    permute output (default:1)
       -bias    n or 0, no bias (default:n)
                e(lementwise) or 1, elementwise bias with 1*1*s*s. e:1, 1*h*s*s. e:2, b*h*s*s
                a(libi) or 2, alibi with 1*h. a:1, b*h
       -prec    precision: fp32/tf32/fp16/bf16/fp8/fp8bf16/fp8fp32 (default:fp16)
       -mask    0: no mask, 1: top-left(same as 't'), 2:bottom-right(same as 'b') (default:0)
                't', top-left causal mask, 'b', bottom-r causal mask
                't:l,r[,sink]', top-left sliding window with optional retained KV prefix
                'b:l,r[,sink]', bottom-right sliding window with optional retained KV prefix
                'xt:window_size', xformer style masking from top-left, window_size negative is causal, positive is swa
                'xb:window_size', xformer style masking from bottom-r, window_size negative is causal, positive is swa
                'g:y,x', debug mask, passes y and x as left and right window sizes
    -vlayout    r for row-major(seqlen*hdim), c for col-major(hdim*seqlen) (default:r)
        -lse    0 not store lse, 1 store lse (default:0)
      -kname    if set to 1 will print kernel name (default:0)
       -init    init method. ui, uniform random int, ni, normalized random int (default:uf)
                uf or 1, uniform random float; nf, normal random float; tf or 2, trig float
                3, uniform random Q/K/V over the range of each data type
       -seed    random seed used for initializing input tensors. 0 for non-deterministic seed (default:11939)
     -p_drop    probability of dropout in [0, 1) (default:0)
  -drop_seed    seed for dropout random number generator (default:1)
-drop_offset    offset for random number generator (default:0)
 -drop_prefs    seed and offset values are present on GPU; 0 - host, 1 - device/GPU (default:0)
 -num_splits    number of splits for key/value. 0 to determine actual number by heuristic (default:1)
     -warmup    number of iterations before benchmark the kernel (default:5)
     -repeat    number of iterations to benchmark the kernel (default:20)
       -json    0: No Json, 1: Dump Results in Json format (default:0)
   -jsonfile    json file name to dump results (default:fmha_fwd.json)
 -q_eff_lens    Batch-mode only: per-batch effective seqlen for Q (exclude PAD) (default:"")
                Comma-separated list of length 'b'. If empty, no override
-kv_eff_lens    Batch-mode only: per-batch effective seqlen for KV (exclude PAD) (default:"")
                Comma-separated list of length 'b'. If empty, no override
```
Example 1: `build/bin/tile_example_fmha_fwd -b=1 -h=16 -s=16384 -d=128` will run a fmha case with batch=1, nhead=16, sequence length=16384, hdim=128, fp16 case.
Example 2: `build/bin/tile_example_fmha_fwd -b=1 -h=8 -s=16384 -d=64 -p_drop=0.1 -drop_prefs=1 -drop_seed=10 -drop_offset=1234` will run a fmha case with
  batch=1, nhead=8, sequence length=16384, hdim=64, p_drop=0.1, drop_seed=10 (in GPU memory), drop_offset=1234 (in GPU memory) fp16 case

## Padding Examples
Example 3 (Group mode with padding): `build/bin/tile_example_fmha_fwd -mode=1 -b=2 -h=8 -s=1024,2048 -s_k=1024,2048 -s_qpad=1536,3072 -s_kpad=1536,3072 -d=128` will run group mode with 2 batches having different sequence lengths (1024, 2048) but physically padded to (1536, 3072) respectively.

Example 4 (Batch mode with effective lengths): `build/bin/tile_example_fmha_fwd -mode=0 -b=2 -h=8 -s=2048 -s_k=2048 -d=128 -q_eff_lens=1024,1536 -kv_eff_lens=1024,1536` will run batch mode where all batches use 2048 as physical sequence length but have effective lengths of (1024, 1536) for Q and KV respectively.

## support features
The following notes describe the regular FMHA APIs on gfx936 and gfx938.
For split-KV and other cache APIs, see [extended forward validation](#hcu-extended-forward-validation).

### hdim

The default HCU build generates FP16/BF16 instances for head-dimension buckets
64 and 128. See [FP16/BF16](#fp16bf16-on-gfx936-and-gfx938) and
[FP32](#pure-fp32-training-on-gfx936-and-gfx938) for supported dimensions.

### group/batch mode
Currently we support both `batch mode` and `group mode` (or `varlen`, in FA's term), by setting `-mode` = `0` or `1`. In `group mode` different kind of attention mask is also supported(see below)

### MQA/GQA
Set `-h` for Q heads and `-h_k` for KV heads. GQA requires `h % h_k == 0`. For MQA, set `-h_k=1`.

### input/output permute, and `b*s*3*h*d`
In [fmha_fwd_kernel.hpp](../../../include/ck_tile/ops/fmha/kernel/fmha_fwd_kernel.hpp), we support providing arbitrary stride for seqlen(stride_q/k/v), nhead, batch of q/k/v matrix, hence it is very flexible to support `b*h*s*d` or `b*s*h*d` input/output permute. The `-iperm=0/1`, `-operm=0/1` is a convenient way to achieve this through the executable. We didn't provide a command-line arg to test `b*s*3*h*d` layout which is by default used by torch/FA, but it's trivial to achieve this if one set the proper `stride_q/k/v` value as `3*h*d`.

### Attention bias and ALiBi
Full FP32/TF32 builds support elementwise bias (`-bias=e`, `e:1` or `e:2`)
and ALiBi (`-bias=a` or `a:1`). Regular FP16/BF16 kernels require `-bias=n`.

### lse
For training kernels, "log sum exp" need to store out in forward and used in backward. We support this by setting `-lse=1`

### vlayout
All four precisions use row-major V (`-vlayout=r`), with the head dimension contiguous.

### attention mask
we support `causal mask` and `sliding window attention(swa)` mask in both batch and group mode, either from top-left or bottom-right.
Underneath, we unify the mask expression into `generic attention mask coordinate`, providing an uniformed approach for each batch to locate the corresponding pixel need to be masked out.
![](misc/gamc.png)

Since FA/xformer style with window_size_left/right is more popular, we accept window_size as parameter and convert that internally to our generic coordinate(this coordinate can express more cases). Below shows some example of how to achieve different kind of mask through cmdline.

| mask case|  cmdline    | FA style | xformer style |
|----------|:-------------:|:-------------:|:-------------:|
| no mask |  `-mask=0`(default) | | |
| causal mask from top-left | `-mask=1` or `-mask=t` | `-mask=t:-1,0` | `-mask=xt:-1` |
| causal mask from bottom-right | `-mask=2` or `-mask=b` | `-mask=b:-1,0` | `-mask=xb:-1` |
| swa from top-left | | `-mask=t:2,1` | `-mask=xt:4` |
| swa from bottom-right | | `-mask=b:8,7` | `-mask=xb:16` |

Choose top-left or bottom-right alignment explicitly. The optional third
window argument is a retained KV prefix for forward, distinct from a learnable
per-head softmax sink. The backward example does not pass this prefix to the kernel.

### dropout
Set `-p_drop` to enable Dropout. See [HCU backward Dropout](#hcu-backward-dropout) for the load and replay policies.

### sequence padding and variable length support
We support sequence padding and variable-length processing in both batch and group modes fmha forward to handle real-world scenarios where sequences have different lengths.

**Group Mode Padding**: Use `-s_qpad` and `-s_kpad` to specify physical stride between batches, enabling padded layouts. Each batch can have different logical sequence lengths (`-s`, `-s_k`) but use larger physical strides for memory alignment.

**Batch Mode Variable Length**: Use `-q_eff_lens` and `-kv_eff_lens` to specify the valid lengths per sample. Storage still uses the full physical lengths `-s` and `-s_k`.

## FP8 support
FP8 FMHA kernels are supported on gfx942/gfx950 machines with ROCm 6.0+. Three fp8-based precision modes are available via `-prec`:

| `-prec` value | Q/K/V input type | Output type | Description |
|---|---|---|---|
| `fp8` | fp8 | fp8 | Fully fp8: both inputs and output are in fp8 |
| `fp8bf16` | fp8 | bf16 | Mixed precision: fp8 inputs, bf16 output — useful when the consumer expects a wider-range output format |
| `fp8fp32` | fp8 | fp32 | Mixed precision: fp8 inputs, fp32 output — highest-precision output, suitable for debugging or further fp32 processing |

The following quantization scale modes are available via `-qscale`:

| `-qscale` value | Description |
|---|---|
| `n` or `0` | No quantization scale (default) |
| `pt` or `1` | Per-tensor quantization scale — a single scale factor is applied to the entire tensor |
| `bs` or `2` | Per-block quantization scale — a scale factor is applied per block of elements |
| `kvbs` or `3` | Q per-tensor + K/V per-page block scale (batch_prefill only) |
| `mx` or `4` | Microscaling (MX format), exclusively for `mxfp8` and `mxfp4` data types |

Currently only `-vlayout=r` (`seqlen*hdim` for V matrix) is supported for fp8 data types.
