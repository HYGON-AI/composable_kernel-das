# CK Grouped GEMM Offline Tuning & Playback Guide

本目录提供面向 `composable_kernel-das` 全部 4 类集成算子（`w16a16_nn`、`w16a16_nt`、`w8a8_int8_nn`、`w8a8_int8_nt`，覆盖 `fp16` / `bf16` / `int8->bf16` / `int8->fp16`）的离线 Candidate 枚举、安全性/正确性探测、两阶段性能 Tuning，以及 Benchmark 查表回放框架。

---

## 1. 编译构建（gfx936）

在包含 `aicc` / `cmake` / `ninja` 的开发环境中，在仓库根目录配置并构建 `tile_example_grouped_gemm_benchmark` 及 C/C++ 测试目标（以下默认以仓库根目录为工作目录，构建目录为 `build`）：

```bash
export HIP_CLANG_INCLUDE_PATH=$(/opt/dtk/bin/aicc -print-resource-dir)/include

cmake -S . -B build \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=/opt/dtk/bin/aicc \
      -DBUILD_EXAMPLE=ON \
      -DUSE_BITINT_EXTENSION=ON \
      -DGPU_TARGETS=gfx936

cmake --build build --target \
      tile_example_grouped_gemm_bf16_fast \
      tile_example_grouped_gemm_int8_fast \
      tile_example_grouped_gemm_benchmark \
      tile_example_grouped_gemm_device_args_c_header_smoke \
      tile_example_grouped_gemm_device_args_query_test \
      tile_example_grouped_gemm_device_args_smoke \
      -j32
```


运行 CTest 验证：

```bash
ctest --test-dir build \
      -R "tile_example_grouped_gemm_device_args_(query_test|smoke)" \
      --output-on-failure
```

---

## 2. 如何运行 Offline Tuning

调优入口脚本为 [tune_ck_grouped_gemm.py](tune_ck_grouped_gemm.py)，默认读取同目录下的 [shapes_1191.csv](shapes_1191.csv)（`ID,M,N,K,G,phase`）：
- **Step A（Enumerate & Probe）**：调用 `--tune-enumerate=1`，通过 `list_candidates_*` 与 `probe_instance_*` 过滤出已编译且满足该 shape 对齐/步长/LDS/32-bit 寻址/非 fallback 约束的实例，并将当前默认 Selector 实例保底纳入候选集。
- **Step B（Stage 1 批量初筛）**：通过 `--instance-ids=...` 批量下发受支持候选，在同一进程内复用设备输入/输出显存运行快速 timing（默认 `--screen-warmup=3 --screen-repeat=5`）；默认 `--screen-validate=1`，使用 GPU Reference 完成精度与越界校验。
- **Step C（Stage 2 精测）**：取 Stage 1 最优 `Top-K`（默认 `--top-k=5`）外加当前默认 Selector 实例作为 baseline，以正式次数（默认 `--warmup=10 --repeat=20`）+ HIP Graph capture 检查精测并选出 winner。

初筛的 `--screen-validate` 和精测的 `--validate`（别名 `--v`）均支持 `0`（关闭校验）、`1`（GPU Reference）、`2`（CPU Reference），默认均为 `1`。

### 常用命令示例

建议通过 `HIP_VISIBLE_DEVICES` 显式隔离单卡，并在可见设备集合内传入 `--gpu=0`（或实际逻辑卡号）：

1. **单 shape 调试或 dry-run 枚举**

```bash
BENCH=./build/bin/tile_example_grouped_gemm_benchmark

HIP_VISIBLE_DEVICES=0 python3 example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=int8 --output-dtype=bf16 --layout=NT \
  --m=2048 --n=4096 --k=2048 --groups=4 \
  --gpu=0 --dry-run --out=./tune_dry
```

2. **对 1191 个 shape 运行某类算子的完整 Tuning（支持断点续跑与 `--detach` 后台）**

```bash
# W8A8 INT8 NT (输出 bf16)
HIP_VISIBLE_DEVICES=0 python3 example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=int8 --output-dtype=bf16 --layout=NT \
  --all --gpu=0 --out=./out_int8_nt_bf16 --detach

# W8A8 INT8 NN (输出 bf16)
HIP_VISIBLE_DEVICES=0 python3 example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=int8 --output-dtype=bf16 --layout=NN \
  --all --gpu=0 --out=./out_int8_nn_bf16 --detach

# W16A16 BF16 NN / NT 与 FP16 NN / NT
HIP_VISIBLE_DEVICES=0 python3 example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=bf16 --layout=NN --all --gpu=0 --out=./out_bf16_nn --detach

HIP_VISIBLE_DEVICES=0 python3 example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=fp16 --layout=NT --all --gpu=0 --out=./out_fp16_nt --detach
```

3. **多卡分片并行（例如 4 张 GPU 并行跑完 1191 shape）**

```bash
for g in 0 1 2 3; do
  python3 example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py \
    --bench-bin "$BENCH" \
    --dtype=int8 --output-dtype=bf16 --layout=NT \
    --all --gpu=$g --shard="$((g+1))/4" \
    --out="./out_int8_nt_shard$((g+1))" --detach
done
```

4. **按 case ID 或 phase（`prefill` / `decode`）子集运行**

```bash
HIP_VISIBLE_DEVICES=0 python3 example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py \
  --bench-bin "$BENCH" \
  --dtype=int8 --output-dtype=bf16 --layout=NT \
  --case-ids=1-10,500,900 --phase=all \
  --gpu=0 --out=./out_subset
```

### 产出文件说明（`--out` 目录下）

- `tuning_table.csv`：精简回放查找表，供 Benchmark `--tuning-table=...` 直接加载。字段包含：`case_id,arch,a_dtype,b_dtype,c_dtype,layout,quant_mode,groups,m,n,k,uniform_dense,winner_instance_id,winner_canonical_name,winner_instance_name,winner_avg_ms,winner_tflops,default_instance_id,default_avg_ms,speedup_vs_default,status`。
- `results.csv`：全量汇总报告（含 `total_candidates`、`supported_candidates`、`screen_passed`、`default_canonical_name`、`error` 等诊断列）。
- `cases/<case_id>/`：每个 shape 的中间工件（`enumeration.json`、`stage1_<id>.json`、`stage2_<id>.json`、`result.json`）。重新运行不加 `--force` 会自动跳过已有 `result.json` 的 case。
- `progress.json` / `runner.log`：进度快照与后台日志。

---

## 3. 在 Benchmark 中如何使用产出的 Tuning 表

`tile_example_grouped_gemm_benchmark` 支持以下运行模式（且保留原有默认 Selector 测试契约不变）：

1. **按 Tuning 表自动选核并校验回放（推荐）**

```bash
$BENCH --dtype=int8 --output-dtype=bf16 --layout=NT \
  --groups=4 --m=2048 --n=4096 --k=2048 \
  --tuning-table=./out_int8_nt_bf16/tuning_table.csv \
  --tuning-miss=error \
  --warmup=10 --repeat=50 --validate=1
```

- 匹配键为 `(arch, a_dtype, b_dtype, c_dtype, layout, quant_mode, groups, m, n, k, uniform_dense)`。
- 命中后会自动调用 `query_instance` / `probe_instance` 核验 `winner_canonical_name` 与当前构建一致性以及 shape 合法性，再通过 `run_instance_*` 强制下发目标实例。
- `--tuning-miss=fallback`（默认）：若查表未命中或名称/约束失效，打印警告并回落至默认 Selector。
- `--tuning-miss=error`：未命中或校验失败时直接报错退出，适合严格 CI 验收。

2. **配合 `--cases-file` 批量按表评测**

```bash
$BENCH --cases-file=cases.txt \
  --tuning-table=./out_int8_nt_bf16/tuning_table.csv \
  --tuning-miss=fallback --warmup=10 --repeat=50
```

3. **手动指定单个或多个实例 ID**

```bash
# 单实例运行
$BENCH --dtype=bf16 --layout=NN --groups=8 --m=32 --n=2048 --k=2048 \
  --instance-id=7040 --warmup=10 --repeat=50 --validate=1

# 多实例批测（GPU Reference 校验 + JSON 输出）
$BENCH --dtype=bf16 --layout=NN --groups=64 --m=256 --n=1024 --k=2048 \
  --instance-ids=5016,7040 --validate=1 --correctness-repeats=1 --time=1 --json=1
```

4. **单独导出某 shape 的可用候选清单**

```bash
$BENCH --dtype=fp16 --layout=NN --groups=4 --m=256 --n=2048 --k=2048 --tune-enumerate=1
```

---

## 4. 相关文件说明

### Tuning 目录文件
1. `example_hcu/ck_tile/19_grouped_gemm/tuning/shapes_1191.csv`：1191 个基准 shape 清单。
2. `example_hcu/ck_tile/19_grouped_gemm/tuning/tune_ck_grouped_gemm.py`：支持 `--instance-ids` 批测与断点续跑的两阶段离线调优脚本。
3. `example_hcu/ck_tile/19_grouped_gemm/tuning/README.md`：本使用与改动说明文档。
