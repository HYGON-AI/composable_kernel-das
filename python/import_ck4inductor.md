# ck4inductor HCU 移植总结

`ck4inductor` 将 CK 的模板参数、头文件和实例描述提供给 TorchInductor。本文记录 HCU 移植中的源码布局、验证方法和常见编译问题。文中的路径均相对于 CK 根目录，即 AITER 源码树中的 `3rdparty/composable_kernel/`。

## 目标与范围

安装 `rocm-composable-kernel` 后，Python 通过 `ck4inductor` 导入生成器。生成器负责枚举候选及其参数；TorchInductor 根据输入的 dtype、layout 和形状筛选候选，编译模板并选择实现。各模块的入口见 [Python 包目录](ck4inductor/)。

## 移植步骤

### 1. 新增 Python 包骨架

`python/ck4inductor/` 下包含生成器共用的文件：

- `__init__.py`
- `util.py`
- `_template_parser.py`
- 各算子子包的 `op.py`、`gen_instances.py`

在 [pyproject.toml](../pyproject.toml) 中显式声明 setuptools package，分发名沿用 `rocm-composable-kernel`，Python import 名沿用 `ck4inductor`，避免 PyTorch 侧 import 路径变化。

### 2. 配置 package-data

`pip install .` 后 PyTorch 是从 site-packages 中读取 `ck4inductor.include` 和 `ck4inductor.library`，不是直接读取源码树。因此需要把必要头文件和实例文件放进 package-data。

`ck4inductor.include` 包含 `include/ck/` 和 `include/ck_tile/` 下的 `.h`、`.hpp`。`ck4inductor.library` 包含 `library/include/` 下的头文件，以及 GEMM、Batched GEMM、Multi-ABD GEMM 和 grouped convolution 的实例文件。各目录的扩展名匹配规则见 [package-data 配置](../pyproject.toml)。

后续新增实例时，先确认实例文件是否能被 package-data 覆盖。若安装后 generator 枚举为空，优先查 package-data。

### 3. 使用通用模板解析器

上游 github CK 的 Python 逻辑偏向简单文本扫描。HCU 版本新增 `_template_parser.py`，用 Python 原生 `pathlib.Path.rglob()` 扫描文件，并用括号深度解析模板参数。

后续新增实例不要写 shell `grep` 依赖，统一走：

- `find_template_instances()`
- `parse_template_instances_from_file()`
- `split_template_args()`

这样能正确处理 `S<...>`、`Sequence<...>`、`Tuple<...>`、多行模板、嵌套逗号。

### 4. 移植 universal_gemm

[Universal GEMM 生成器](ck4inductor/universal_gemm/gen_instances.py) 扫描 `library/src/tensor_operation_instance_hcu/gpu/gemm_universal/` 下的 `DeviceGemm_Xdl_CShuffleV3` 和 `DeviceGemmMultiD_Xdl_CShuffle_V3`。`gen_ops_library()` 解析具体的数据类型，并展开实例中尚未固定的 scheduler 和 padding 参数。

`gen_ops_preselected()` 在当前实现中直接返回 `gen_ops_library()` 的候选列表；针对具体形状的性能排序需要设备上的 benchmark。PyTorch 渲染模板时可以修改 `CKGemmOperation` 的字段，`__post_init__()` 将布尔字段转换为 C++ 字面量 `true` 或 `false`。

### 5. 移植 batched_universal_gemm

当前按 PyTorch 需求补的是 HCU batched instance 路径：

- 路径：`library/src/tensor_operation_instance_hcu/gpu/gemm_universal_batched/`
- 模板：`DeviceBatchedGemmMultiD_Xdl_CShuffle_V3`
- 当前实例覆盖 BF16，`Row/Col/Row`，包括带 D 张量的 Add epilogue。

注意：

- 当前实例是 PyTorch CK template 能消费的 MultiD CShuffle V3 形式，不是 HCU 老的 `DeviceBatchedGemmXdl` dtype-first 形式。
- `CKBatchedGemmOperation` 同样不能 frozen。
- `a_block_lds_extra_m`、`b_block_lds_extra_n` 等字段需输出 C++ 字面量。

### 6. 移植 grouped_conv_fwd

标准 grouped conv 保留在：

- 路径：`library/src/tensor_operation_instance_hcu/gpu/grouped_conv2d_fwd/`
- 模板：`DeviceGroupedConvFwdMultipleD_Xdl_CShuffle`

HCU grouped conv 另建模块：

- 模块：`ck4inductor.hcu_grouped_conv_fwd`
- 路径：`library/src/tensor_operation_instance_hcu/gpu/grouped_conv2d_fwd_gfx*/`
- 覆盖 `gfx928/gfx936`，后续可继续扩展 `gfx938`
- 解析 HCU `mmac`、`mmac_v2_cshuffle`、`ck_tile` 等 family

不要把 HCU MMAC grouped conv 强塞进标准 `grouped_conv_fwd` dataclass。两者模板体系不同，混在一起会让字段语义失真。

### 7. 移植 ck_tile_universal_gemm

`ck_tile_universal_gemm` 当前是 Python 枚举，不扫描 C++ instance。HCU 侧只保留已在示例中有依据的组合：

- pipeline: `Mem`、`CompV4`
- scheduler: `Intrawave`
- dtype/layout 只保留当前 allowlist

`CompV3` 暂不进入稳定输出；后续如果 HCU 示例或 benchmark 确认可用，再加入 allowlist。

### 8. CK Tile Grouped GEMM

[Grouped GEMM 生成器](ck4inductor/ck_tile_grouped_gemm/gen_instances.py) 的 `ops()` 返回 FP16、BF16 与 NT、NN、TN 的六种组合。每个描述提供公开头文件、工作区查询符号 `ck_tile_hcu_grouped_gemm_workspace_size`、运行符号 `ck_tile_hcu_grouped_gemm_run` 和 CMake 目标 `ck_tile_hcu_grouped_gemm`。Torch 后端需要对应的 grouped lowering 和模板来调用这组接口。构建与接口约定见 [Grouped GEMM 示例](../example_hcu/ck_tile/19_grouped_gemm/README.md)。

### 9. 补 header-only 安装闭包

PyTorch CK template 编译的是 header-only package 路径。`pip install .` 不会执行 CK CMake，因此 CMake 生成或全局定义的内容要在 Python 包路径里补齐。

当前已补：

- `include/ck/config.h`
- `pyproject.toml` 中 `ck/**/*.h`
- `include/ck/ck.hpp` 包含 `ck/utility/data_type.hpp`
- `include/ck/tensor_operation/gpu/element/element_wise_operation.hpp` 补 `MultiplyMultiply`

`config.h` 需要提供默认宏：

- `CK_EXPERIMENTAL_BIT_INT_EXTENSION`
- `CK_ENABLE_INT8`
- `CK_ENABLE_FP8`
- `CK_ENABLE_BF8`
- `CK_ENABLE_FP16`
- `CK_ENABLE_BF16`
- `CK_ENABLE_FP32`
- `CK_ENABLE_FP64`

原因是 CMake 构建会通过 `add_compile_definitions()` 定义这些宏，但 PyTorch JIT 编译 CK template 时不会自动获得它们。

### 10. 安装与验证

从 CK 根目录在同一个 Python 环境中执行以下命令。第二条命令打印实际导入的包和实例库路径，并检查生成器读取的 HCU 实例目录。

```shell
python -m pip install -e .
python -c "from pathlib import Path; import ck4inductor; from ck4inductor.util import library_path; root = Path(library_path()); print(ck4inductor.__file__, root, sep='\n'); assert (root / 'src/tensor_operation_instance_hcu/gpu').is_dir()"
```

运行[仓库中的生成器测试](test/test_gen_instances.py)。第一条覆盖整个测试文件；第二条可以单独检查 Grouped GEMM 的六种组合、公开头文件、C ABI 名称和形状约束。这些检查在 CPU 上即可运行。

```shell
python -m unittest discover -s python/test -p test_gen_instances.py -v
python -m unittest discover -s python/test -p test_gen_instances.py -k TestCKTileGroupedGemmGenerator -v
```

在 CK 提交 `220afc2` 对应的工作树上，全套 31 项中有 29 项通过，Grouped GEMM 的 4 项均通过。其余两项的断言与当前实现存在以下差异：

| 测试方法 | 断言与实测结果 |
|---|---|
| `test_preselected_gemm_is_disabled_until_hcu_benchmark` | 期望预选列表为空；生成器返回了与实例库相同的 67 个候选。 |
| `test_gen_grouped_conv_instances` | 期望 `LoopScheduler::Default`；生成器返回 `ck::LoopScheduler::Default`。 |

### 11. 核实 TorchInductor 是否使用 CK

在目标 PyTorch/HIP 环境中排查时，先确认 CK 后端已启用、架构在后端支持列表中，并核对实际输入的 dtype 和 stride。以 BF16 RCR 候选为例，A、C 为行主序，B 为列主序；逻辑形状相同的 B 张量可能因 stride 不同而被筛除。

编译日志中的 CK 候选及其计时表明它参与了 autotune。要确认某个形状最终使用的实现，查看生成代码中对 CK 或 ATen 的实际调用。上节的单测验证 Python 包与实例描述，GPU 上的模板编译、数值结果和性能需要在目标环境中分别验证。

## 与 github CK 的主要差异

### package 与路径差异

github CK 的 package-data 默认不够 HCU 使用，尤其缺 `.h`、HCU instance 路径、grouped conv sidecar 文件。HCU 版本必须显式加入 HCU 路径。

`universal_gemm` 和 `batched_universal_gemm` 从 `library/src/tensor_operation_instance_hcu/gpu/` 中的对应目录解析实例。`hcu_grouped_conv_fwd` 在同一路径下按 `grouped_conv2d_fwd_gfx*` 区分架构。

### 模板体系差异

HCU 标准 grouped conv 使用：

- `DeviceGroupedConvFwdMultipleD_Xdl_CShuffle`

github CK/PyTorch 侧常见命名可能带：

- `MultipleABD`
- `_V3`

不要按名字相似强行复用字段顺序。必须以 HCU 实际模板签名为准。

### HCU 与标准 XDL 差异

HCU MMAC/ck_tile grouped conv 与标准 XDL grouped conv 是两套模板体系。HCU 路径要独立 parser/dataclass，字段至少需要带：

- `arch`
- `family`
- `template_name`
- `source_path`
- `raw_args`

这样后续扩展 `gfx938` 或新增 family 时不会污染标准 XDL generator。

### PyTorch 消费端差异

PyTorch CK template 当前直接 import：

- `ck4inductor.universal_gemm`
- `ck4inductor.batched_universal_gemm`

并要求实例字段能直接渲染到 C++。因此 op 字段不是只用于 Python key，还会影响生成 C++，bool、tuple、dtype alias 都要兼容 PyTorch template。

## 已踩坑点

### 1. `pip install .` 不会生成 `ck/config.h`

CK CMake 会从 `include/ck/config.h.in` 生成 `config.h`，但 Python 包安装不走 CMake。缺失时 PyTorch 编译报：

```text
fatal error: 'ck/config.h' file not found
```

解决：新增 `include/ck/config.h`，并在 package-data 中加入 `ck/**/*.h`。

### 2. CMake compile definitions 在 PyTorch JIT 中不存在

`CK_EXPERIMENTAL_BIT_INT_EXTENSION` 在 CMake 中定义，但 PyTorch CK template 编译没有这个宏，会导致：

```text
no type named 'f8_t' in namespace 'ck'
no type named 'bf8_t' in namespace 'ck'
no type named 'pk_i4_t' in namespace 'ck'
```

解决：在 `include/ck/config.h` 默认定义 `CK_EXPERIMENTAL_BIT_INT_EXTENSION`。

### 3. PyTorch 生成 C++ 会引用 `MultiplyMultiply`

即使当前 BF16 pass-through 实例不使用 multiply-multiply epilogue，PyTorch template 头部仍会生成 alias：

```cpp
using MultiplyMultiply = ck::tensor_operation::element_wise::MultiplyMultiply;
```

HCU header 里缺这个 struct 会直接编译失败。解决：补 `MultiplyMultiply` 到 `element_wise_operation.hpp`。

### 4. `ck/utility/data_type.hpp` include 顺序不能太早

`data_type.hpp` 依赖 `ck::index_t`。当前 `ck.hpp` 先包含定义 `index_t` 和 `long_index_t` 的 `ck/utility/index_type.hpp`，再包含 `ck/utility/data_type.hpp`。调整头文件顺序时需保留这层依赖。

### 5. editable install 下 `resources.files()` 可能返回 `MultiplexedPath`

editable 安装下，`importlib.resources.files("ck4inductor.library")` 可能返回 `MultiplexedPath`。直接调用 `str()` 得到的文本可能无法作为文件系统路径使用。

解决：`library_path()` 需要识别 `_paths`，选出包含 `src` 的真实 path；若失败再回退到 editable 源码树的 `library`。

### 6. dataclass 不能 frozen

PyTorch CK template 渲染时会改 op 字段。如果 `@dataclass(frozen=True)`，会报 `FrozenInstanceError`。

解决：`CKGemmOperation`、`CKBatchedGemmOperation` 使用普通 dataclass。

### 7. Python bool 会被渲染成非法 C++ `False`

op 字段如果保留 Python bool，生成 C++ 时可能出现：

```cpp
/* a_block_lds_extra_m */ False
```

解决：在 `__post_init__()` 中把相关字段转成 `"true"` 或 `"false"` 字符串。

## 后续补充 CK 实例流程

1. 先确认 PyTorch 需要的 layout/dtype/shape。
2. 在 HCU 现有 example 或 profiler 中找到已能编译运行的模板参数。
3. 把模板参数整理成对应 instance hpp/cpp，放入当前 package-data 覆盖的路径。
4. 若新增路径不在 package-data，先更新 `pyproject.toml`。
5. 更新对应 `gen_instances.py` 的 parser 或 allowlist。
6. 在 `python/test/test_gen_instances.py` 中增加覆盖：
   - 解析 token 数量
   - dtype/layout/family/arch
   - generator 非空与 name 稳定
7. 按“安装与验证”运行生成器测试，核对新增实例的参数及公开接口。
8. 在目标 HCU 上验证编译与数值结果；若要把实例列为某类形状的优选项，再测量对应形状的性能。
