# GGUF → i4r 专家补丁

保持 GGUF 文本本体不变，只把路由专家转换成 i4r 补丁，让 prefill 走
`v_wmma_i32_16x16x16_iu4`（`QWENOX_MOE_A4`）。

## 工具

- `tools/gguf/gguf_expert_rows.cpp` — 复用 `src/engine/gguf.h:dequant_row`，按
  专家/行 dump `blk.N.ffn_{gate,up,down}_exps` 的 f32。
- `tools/gguf/gguf_i4r_patch.py` — 64 专家/块，自动从 GGUF 识别主干层数、`E`、`d`、`mid`（如 3.8 的 48 层/512 专家 `[1280,2560]` 与 35B 的 40 层/256 专家 `[1024,2048]`），gate+up 融合并做 H128 旋转 + per-128 scale 的 i4r 编码，按 `[全部 codes][全部 scales]` 写 hgn payload。
- `tools/gguf/bench_i4r_patch.py` — 纯 GGUF / A4=0/2/3 的 prefill、decode
  对比 harness。

helper 不存在时 Python 脚本会自动编译：

```bash
g++ -O2 -std=c++17 -Isrc/engine tools/gguf/gguf_expert_rows.cpp -o tools/gguf/gguf_expert_rows
```

## 转换

```bash
OMP_NUM_THREADS=1 PYTHONPATH=/path/to/pylib \
python3 tools/gguf/gguf_i4r_patch.py \
  --gguf models/<shard1>.gguf \
  --sidecar-src /path/to/reference-v2.hgn \
  --out /path/to/i4r-expert-patch.hgn \
  --workers 12
```

- **用途与输入**：自动从 `--gguf` 读取主干层数（自动剥离尾部内嵌 MTP block）、专家数与维度，将全部路由专家转成完整 i4r 补丁（支持 3.8 的 48 层/512 专家/topk=10 与 35B 的 40 层/256 专家/topk=8）。`--sidecar-src` 可选：传入参考 v2 HGN 时复用其 `su/svh` sidecar；省略时由 `--sidecar-seed` 确定性合成 `±1` Rademacher sidecar。i4r 权重全部来自 `--gguf`，可使用 Q8/BF16 GGUF 生成质量更高的补丁并与同架构量化 GGUF 本体组合（层数、专家数和张量形状必须一致）。
- **前置依赖**：Python 3、NumPy、C++17 编译器（`--cxx`，默认 `g++`），以及足够存放输出的磁盘。
  gate/up 转换约需每 worker 2–4 GiB RAM；workers 应按可用内存调整。
- **必须加 `OMP_NUM_THREADS=1`**：否则 BLAS 线程互相抢，明显变慢。
- i4r 每个权重占 4 bit code，再加每 128 个权重一个 f16 scale，合计
  4.125 bit/权重。源权重精度、workers 和 `MOE_A4` 都不改变补丁大小。
- 完整补丁大小：3.8（48 层 × 512 专家）为 62,286,136,448 B（58.008 GiB）；35B（40 层 × 256 专家）为 16,609,932,928 B（15.469 GiB）。
- **完成判定**：进程退出码为 0，末尾 `done:` 中的字节数等于上述完整大小；
  rel-L2 只用于转换诊断，不能代替模型质量测试。
- **产物与失败清理**：转换器直接预分配并写入 `--out`，失败或中断留下的文件
  不得用于启动，应删除该输出后重跑。输入 GGUF 和 sidecar 来源始终只读。
- 量化 GGUF 来源实测：12 workers / 679 s，rel-L2 mean 0.09690，max 0.09718。
- BF16 来源实测（gfx1151）：8 workers / 1272 s，rel-L2
  mean 0.09689，max 0.09720；输出大小同为 62,286,136,448 B。

## 内嵌 i4r 的专用 GGUF

`tools/gguf/gguf_i4r_embed.py` 可把完整补丁合并进一个新的 Qwenox 专用 GGUF，
替换原 routed-expert 张量，不再保留外挂补丁：

```bash
python3 tools/gguf/gguf_i4r_embed.py \
  --gguf models/<shard1>.gguf \
  --patch /path/to/i4r-expert-patch.hgn \
  --out /path/to/model-i4r.gguf
```

输入 GGUF 可以是多分片的第一片；输出是合并后的单文件。原 GGUF 和补丁只读，
非专家张量逐字节保留。输出先写 `<out>.partial`，成功后原子改名；输出或
`.partial` 已存在时拒绝覆盖，输出名也不能伪装成多分片之一。`--dry-run`
只计算张量数、元数据数和输出大小。

格式使用三个 `uint32` 元数据键：`qwenox.i4r.version=1`、`qwenox.i4r.layers`、
`qwenox.i4r.experts`。i4r 权重使用自定义 GGUF tensor type 256，dims 按 GGUF
约定写成 `[K,O,E]`；payload 仍是 HGN i4r 的 `[全部 codes][全部 scales]`。
sidecar 使用 F16 tensor。加载器把这些数据映射为现有 HGN dtype 23/2 视图，
因此 arena、MoE、WMMA 和控制向量继续共用原路径。这是 Qwenox 专用扩展，
普通 llama.cpp 不能把它当作标准量化模型运行。

运行时把 `GGUF_FILE` 指向新文件，`GGUF_I4R_PATCH=""`，不再传第二个位置参数。
内嵌专家与外挂补丁同时存在会明确报错。可以按标准 GGUF 方式搭配独立的 MTP
sidecar（`GGUF_MTP_FILE` / `QWENOX_GGUF_MTP`，如 `mtp-*.gguf`），主干专家走内嵌
i4r、MTP 草稿头专家走 GGUF sidecar；不用 MTP 时将 `GGUF_MTP_FILE=""` 或
`QWENOX_GGUF_MTP=none`。`MOE_A4` 的含义不变。

### 真实 IQ4 模型验证

验证环境为 Ryzen AI MAX+ 395、Radeon 8060S（gfx1151）、Linux、
TheRock 10.1.0、Python 3.13 / NumPy 2.5.3；模型为 UD-IQ4_XS 四分片权重。
转换耗时 682 s，rel-L2 mean 0.09690、max 0.09718。嵌入后的单文件 GGUF 为
95,573,589,376 B（89.010 GiB），含 1368 个张量和 67 个元数据项。

同一输入、A4=0 下，原 IQ4 GGUF 加外挂补丁与内嵌 GGUF 各写出一份
`--kld-save` logits；两个文件逐字节一致，SHA-256 均为
`c2237dcf362e0e8bc10cb6d563f06cc511f39a51fd702f8f10cf21a6289676ef`，
PPL 均为 38.256525。内嵌加载日志确认 96 个 i4r 专家和 192 个 sidecar。

同一内嵌文件在 A4=3 + project 控制向量（4..44 层）下成功生成。第 20 层
两个 prefill 的 CVEC probe 均为 PASS；关闭 probe 后 decode graph 正常捕获，
生成也正常。

同一内嵌文件搭配 `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`（Q4_K gate/up、Q8_0
down，1.71 GiB）在 A4=3、Q8 KV、256-token prompt 下完成 MTP 投机验证：
256-token greedy `--spec-gen`（`--gamma 0`）达 46.4 tok/s（86 轮、
commit/round=2.98，depth acc `1:0.872 2:0.878 3:0.816 4:0.808`），
`P=2` verify `segsum` 为 43.4 ms、`P=256` prefill `segsum` 为 407.4 ms；
采样投机（`QWENOX_SPEC_SAMPLE=1.0,20,0.95,42`）达 45.3 tok/s（99 轮、
commit/round=2.59）；512-token A4=0 PPL 为 57.1892692925。真实模型验证目前
只覆盖上述 Linux / gfx1151 环境，Windows 尚未实机验证。

### 格式与加载回归

- **目的**：验证嵌入前后 payload 不变、原输入不变，以及内嵌专家能映射到
  现有 i4r 运行时。
- **场景**：微小 IQ4 来源 GGUF、元数据数组、原专家删除、非专家保留、HGN dims
  与 GGUF dims 转换、sidecar 类型/大小、重复生成确定性、已有输出拒绝覆盖、
  重复嵌入或外挂冲突；真实模型验证覆盖生成和控制向量运行。
- **依赖**：Python 3 标准库、支持 C++17 的编译器；不需要 GPU 或真实模型。
- **运行**：Linux 在仓库根目录执行
  `python3 tools/gguf/gguf_i4r_embed_test.py --cxx g++`；Windows 在 Git Bash 执行
  `python tools/gguf/gguf_i4r_embed_test.py --cxx /c/therock-dist-windows-gfx1151-10.1.0/lib/llvm/bin/clang++.exe`。
  `bash build.sh test` / `bash build_win.sh test` 也包含该测试。
- **判定**：两个程序退出码均为 0，末尾为 `GGUF I4R LOADER TEST: PASS` 和
  `GGUF I4R EMBED TEST: PASS`。
- **产物与清理**：测试在 `build/tmp/gguf_i4r_embed_*` 创建合成输入、输出和
  测试二进制，退出时自动删除；不会写入模型目录。

## 运行

```bash
GGUF=models/<shard1>.gguf
PATCH=/path/to/i4r-expert-patch.hgn
QWENOX_GGUF="$GGUF" \
QWENOX_GGUF_DENSE=1 \
QWENOX_GGUF_EXPERTS=0 \
QWENOX_MOE_A4=3 \
qwenox "$GGUF" "$PATCH" --tokens ... --gen 1
```

- `QWENOX_GGUF_EXPERTS=0` 是关键：专家不再从 GGUF 读，改从 hgn 补丁读；
  dense/router/shared expert 仍来自 GGUF。
- `QWENOX_MOE_A4`：0 = 只换 i4r，不量化激活；1 = gate/up；
  2 = down；3 = 两者。A4 只作用于 prefill。
- 补丁必须覆盖全部 48 层且 gate/up + down 都提供；当前不支持按层混合。

## 启动器配置（start_gguf.sh）

在 `service.conf` 的 GGUF 段加：

```bash
GGUF_I4R_PATCH="$MODEL_DIR/qwen38-swift-i4r-expert-patch.hgn"
MOE_A4=3                 # 2 = 质量/速度折中，3 = 最大 prefill
MEMORY_CAP_GB=100        # 补丁专家 58 GiB pinned；默认 86 可能不够
MIN_AVAILABLE_GB=110     # 按机器实际内存调整
```

启用补丁时可以继续配合 `GGUF_MTP_FILE` 指向独立的 GGUF MTP sidecar（不启用
MTP 时设 `GGUF_MTP_FILE=""`）；引擎主干专家从补丁读，MTP 草稿头从 GGUF
sidecar 读。

`start_gguf.sh` 会自动：

- 校验补丁是 `.hgn` 且文件存在（空 = 不用补丁）；
- 把补丁作为第二个位置参数传给引擎：
  `MODEL_ARGS=("$GGUF_FILE" "$GGUF_I4R_PATCH")`；
- `export QWENOX_GGUF_EXPERTS=0`；
- `MOE_A4` 非 0 时由 `serve_common.sh` 导出 `QWENOX_MOE_A4`；
- 补丁已启用但 `MOE_A4=0` 或 `MEMORY_CAP_GB<100` 时打印警告。

`bash start_gguf.sh --check` 应看到：

```text
i4r 专家补丁：.../qwen38-swift-i4r-expert-patch.hgn（QWENOX_GGUF_EXPERTS=0，MOE_A4=3）
ENV QWENOX_GGUF_EXPERTS=0
ENV QWENOX_MOE_A4=3
CMD .../qwenox-engine ...-00001-of-00002.gguf ...-i4r-expert-patch.hgn --serve ...
```

实测启动日志（`MAX_CONTEXT=262144`、4 路、补丁）：`registered mmap 58.01`,
`process RSS 63.98 GiB`, `gpu-accessible committed 82.10 GiB`；`MEMORY_CAP_GB=110`
可以正常启动，默认 86 不建议。

### 转换来源与权重误差

同基准对照环境为 Ryzen AI MAX+ 395、Radeon 8060S（gfx1151）、
Linux、TheRock 10.1.0；llama.cpp 0.4.0-dev 从 `Qwen3.8-Flash-Next-BF16.gguf`
生成 BF16 基准，BF16 来源补丁也来自该文件。三个候选使用同一个 Swift 量化
GGUF 本体、BF16 KV、A4=0，统计 8×512 KLD 的 2040 个位置。纯 GGUF 候选不使用补丁。

| 专家来源 | Mean KLD | 99.9% KLD | Same top p | PPL(Q) |
|---|---:|---:|---:|---:|
| 纯量化 GGUF | 0.217587 ± 0.012636 | 4.835950 | 90.294% | 1.830781 |
| 量化 GGUF → i4r 补丁 | 0.271951 ± 0.015522 | 5.340174 | 89.265% | 1.872220 |
| BF16 GGUF → i4r 补丁 | **0.123617 ± 0.007754** | **3.176421** | **92.255%** | **1.750752** |

该基准的 PPL(base) 为 1.754368。BF16 补丁相对量化来源补丁的 Mean KLD
降低约 54.5%，相对纯量化 GGUF 降低约 43.2%；PPL 与 BF16 基准接近，但不能
据此宣称优于 BF16。KLD 仍明确非零，因此 BF16 来源转换不是无损转换。

权重往返检查覆盖第 0、23、47 层的不同专家，共 14,745,600 个 BF16 权重。
经过旋转、i4r 编码、解码和反旋转后只有 12 个值逐位一致，汇总 rel-L2 为
0.0968829。单纯旋转/反旋转的最大绝对误差约为 `1.19e-7`，完整 i4r 往返的
抽样最大绝对误差约为 `0.00836`，主要误差来自 int4 量化。

BF16 来源与量化来源的 rel-L2 几乎相同，但 KLD 差异很大；rel-L2 只能作为
转换诊断指标，不能代替 KLD、PPL 或目标任务评测。

### A4 激活档位代价

下表是量化 GGUF 来源补丁的 8×512 KLD 与 qsa 2048 PPL。它与上表使用不同的
基准文件和运行配置，不能交叉计算增量。

| 配置 | Mean KLD | PPL (qsa 2048) |
|---|---:|---:|
| 纯 GGUF | 0.221430 | 15.1930 |
| A4=2 | 0.281927 | 15.2020 (+0.06%) |
| A4=3 | 0.290159 | 15.9580 (+5.03%) |

对这组量化来源权重，转换本身贡献大部分 KLD 增量（A4=0 已 +0.048）；A4=3
在速度和质量之间取舍最大。上述来源对照和 A4 对照均为 8 chunk；选择默认来源
和档位前，需要跑完整 64-chunk KLD 和目标任务评测。

## 限制

- 补丁本身不含 `mtp.*`；需要 MTP 时可通过 `GGUF_MTP_FILE` / `QWENOX_GGUF_MTP`
  挂载独立 GGUF MTP sidecar（或从 v2 hgn 补 31 个 `mtp.*` 张量进补丁）。
- `gg_on()` 是全局开关，不能只补一部分层；per-layer 混合需要改引擎。
- Linux 下补丁专家 `hipHostRegister` 直读；Windows 会拷进 device arena。
- 磁盘：GGUF 77.98 GiB + 补丁 58.01 GiB。

---

## GGUF → ht4r 专家补丁（Trellis-4，`dtype=26`）

`ht4r` 是基于公开 QTIP（*Quantization with Trellises and Incoherence Processing*, Apache 2.0）算法的 Qwenox 原生 4.00 bpw 格状矢量量化补丁格式，同时支持 3D 路由专家与 2D Dense / `lm_head` 权重，与 `i4r`（`dtype=23`）并行共存。相比 `i4r` 的标量均匀 4-bit（4.125 bpw），`ht4r` 采用 128×128 Sylvester Hadamard 旋转、per-expert / 1D `.suh/.svh` sidecar、14-bit 格状窗口（`L=14`，1024 状态精确闭环 GPU Viterbi）以及 Qwenox 自有 16-bit 哈希乘子（`0x6ef9` / `0x690d`），在更小体积下提供更高的权重保真度。

### 工具与编译

- **工具路径**：`tools/gguf/gguf_ht4_patch.hip`
- **测试/转换目的**：将 GGUF 中的路由专家和/或 2D Dense（GDN、QSA 含 `index_qk_proj`、SharedExp）与 `lm_head` 无损反量化后在 `gfx1151` GPU 上编码为 `ht4r`（`dtype=26`）外挂 `.hgn` 补丁，并可选通过 `--verify` 往返解码核对 SQNR 与 rel-L2。
- **适用场景**：支持 `--mode experts|dense|full|mtp`（默认 `experts`，`--no-lm-head` 可跳过 `lm_head`，`mtp` 转换内置 MTP 层路由专家），自动识别 `qwen4exp` 主干层数、专家数、GDN value-head 置换与维度，要求输出与输入维均为 128 的倍数。
- **前置依赖**：可用 `gfx1151` GPU、ROCm/TheRock 10.1.0 `hipcc`（带 OpenMP 与 `rocBLAS`）、输入 GGUF 权重及约 1–56 GiB 磁盘空间（取决于模式与模型规模）。

编译与运行（仓库根目录）：

```bash
hipcc -O3 -Werror -fopenmp -std=c++17 --offload-arch=gfx1151 \
  -Isrc/engine -Isrc tools/gguf/gguf_ht4_patch.hip -lrocblas -o build/gguf_ht4_patch

# 收集多领域 Full-K Hessian（建议 ≥256 chunks × 512 混合中/英/代码/对话与工具调用语料，与评测集严格隔离；使用 Q8 源并设 QWENOX_LT_BF16=0 以完整采集 161 个矩阵）
QWENOX_HESSIAN_OUT=models/<model>-hessian.hgn QWENOX_LT_BF16=0 \
  build/qwenox-engine models/<q8-shard1>.gguf --tokens-file <cal_multidomain.ids> --kld-save /dev/null --kld-ctx 512 --kld-chunks 256

# 路由专家补丁（--mode experts，默认；支持 --hessian 层共享 mlp_in Full-K LDLQ、--imatrix 逐专家 down_proj Block-16 LDLQ 与 --refine-sv 带阻尼闭式行缩放精调，缩放限幅 [0.80, 1.25]）
build/gguf_ht4_patch \
  --gguf models/<bf16-shard1>.gguf \
  --out models/<model>-ht4r-patch.hgn \
  --mode experts --hessian models/<model>-hessian.hgn \
  --imatrix models/<model>-imatrix.gguf --imatrix-damp 0.05 --refine-sv

# 2D Dense + lm_head 独立补丁（Full-K Block-16 LDLQ，含自适应阻尼、带阻尼 --refine-sv，以及 --imatrix 兜底且兼容拆分 GDN 的 attn_qkv_gate.weight.in_sum2 回退）
build/gguf_ht4_patch \
  --gguf models/<bf16-shard1>.gguf \
  --out models/<model>-ht4r-dense.hgn \
  --mode dense --hessian models/<model>-hessian.hgn \
  --imatrix models/<model>-imatrix.gguf --imatrix-damp 0.05 --refine-sv --verify
```

- **判定标准**：进程退出码为 `0`，末尾打印 `done: <path> (<bytes>, <GiB>)`；启用 `--verify` 时，无校准 Q8/BF16 来源的路由专家与 GDN/QSA/SharedExp 往返 SQNR 应 ≥ 22.0 dB（`lm_head` ≥ 21.5 dB）；开启 Hessian/imatrix LDLQ 校准时权重域 SQNR 约为 19.8–21.5 dB（误差向低能量激活方向转移，KLD 显著降低）。
- **产物与清理**：写入期间先生成 `<out>.partial`，完成后原子重命名为 `<out>`；输入 GGUF 只读。单层烟测产物用完自行删除；全量 `.hgn` 补丁保留在模型目录供引擎复用。

### 运行方式

支持两种加载方式：

1. **单文件内嵌 GGUF（推荐，直接把 `.gguf` 传给引擎/启动器，无需额外参数）**：
   使用 `tools/gguf/gguf_ht4r_embed.py` 将一个或多个 `.hgn` 补丁（3D 专家、2D Dense + `lm_head`、以及可选的 `--mode mtp` 内置 MTP 专家补丁）内嵌进基础 GGUF，删掉被替换的原张量并合并为单个 Qwenox 专用 GGUF v3 文件（自定义张量类型 `QWENOX_HT4R = 257`，元数据 `qwenox.ht4r.{version,layers,experts,dense,mtp}`；不兼容标准 `llama.cpp`）：
   - **测试目的**：验证多分片/单文件 GGUF 合并、被替换张量裁剪、扩展类型 `257` 与 `F16` sidecar 维度翻转及字节一致性。
   - **测试场景**：`tools/gguf/gguf_ht4r_embed_test.py` 覆盖多分片 GGUF + 3D 专家 + 2D Dense/lm_head 组合打包；修改嵌入器或 `gguf_map::build_ht4r` 时必须运行。
   - **前置依赖**：Python 3 标准库（打包无需 GPU）；输入 GGUF（或其首分片）与 `ht4r` `.hgn` 补丁，输出路径所在磁盘有足够空间。
   - **运行方法**：
     ```bash
     # 回归测试
     python3 tools/gguf/gguf_ht4r_embed_test.py

     # 打包完整单文件 GGUF（--patch 可重复传入多个补丁，可先加 --dry-run 核对体积）
     python3 tools/gguf/gguf_ht4r_embed.py \
       --gguf models/<shard1>.gguf \
       --patch models/<model>-ht4r-patch.hgn \
       --patch models/<model>-ht4r-dense.hgn \
       --out models/<model>-HT4R.gguf
     ```
   - **判定标准**：回归测试退出码 `0` 且输出 `PASS: gguf_ht4r_embed_test`；打包命令退出码 `0` 且末尾打印 `done: <out> <bytes> B`，引擎直接加载 `<out>` 启动无报错并显示 `gguf ht4r: embedded weights and rotation sidecars`。
   - **产物与清理**：打包过程写入 `<out>.partial` 并在完成后原子重命名为 `<out>`，输入文件只读；单测使用临时目录并自动清理。

2. **外挂 `.hgn` 补丁**：
   设置 `QWENOX_GGUF_EXPERTS=0`，并将一个或多个 `ht4r` 补丁作为位置参数传入引擎（例如同时传入专家补丁与 Dense 补丁）。`gguf_dense_apply` 自动保留 overlay 中的 `dtype=26` 权重不被 GGUF 覆盖。

两种方式在引擎内共享同一套 `dtype=26` 零拷贝视图与执行路径；同一套 3D 格状路由专家内核也原生兼容 Halogen v2 `dtype=16` 与 0.22+ `dtype=27` 3D 格状专家（`L4` 4.0 bpw / `L3` 3.0 bpw `ht43`，`gate_up_proj` 按 `g` 组交错排列 `[gate_g, up_g]`，按张量载荷字节数自动识别 4-bit 与 3-bit；`d=2560` 与 `d=2048` 模型的 `dtype=7` `q8g64` Hyper-Connection 权重原生支持无损 P=1 3-launch HC 融合并折叠并行共享专家写回，且 `d=2560` 另支持 `P<=8` 2-launch WMMA verify HC 融合）：
- 3D 路由专家：P=1 decode 下 `ht4r`（Mode 0）走旋转域融合 `gate+up+SiLU*up+dn.suh+FWHT128` 的 `k_ht43_moe_gu_mid`（可用 `QWENOX_HT4R_GU_MID=0` 回退两步核）+ 无循环屏障 `k_ht4r_moe_dn`，Halogen `ht4/ht3`（Mode 1..4）默认走 FP16 `fdot2` 的 256 线程合并 `uint4 → LDS` 预取内核 `k_ht43_moe_gu_mid_h` + 双缓冲 LDS `k_ht4r_moe_dn_h`（设 `QWENOX_HT4R_P1_F16=0` 可回退 FP32），配合并行共享专家流与融合共享专家门控写回的 `k_hcf_wn_bf16` / `k_hcf_wn_q8g64`（可用 `QWENOX_HCF_MOE_POST=0` 关闭）；`P = 2..48` verify 与并发会合走按专家聚批去重内核（Halogen `ht4/ht3` 在 `P*k <= 512` 时走单 block `k_moe_group2`/`k_moe_group` + 单趟 `TM=5` FP16 `fdot2` 256 线程 `uint4 → LDS` 预取融合核 `k_ht43_moe_gu_mid_g2_h` / 双缓冲 LDS `k_ht4r_moe_dn_g2_h` + `k_ht4r_reduce_slot_f32`，设 `QWENOX_HT4R_G2_F16=0` 回退 FP32 `g2`；其余与 `ht4r` 走 `k_ht4r_moe_gu_grp` / `k_ht4r_mid_rot_grp` / `k_ht4r_moe_dn_grp` + 确定性 `k_ht4r_reduce_f32`，均配共享专家并行流，可用 `QWENOX_HT4R_GRP=0` 回退）；`P > 16` prefill 自动走 `BN=128/64` 混合分桶 FP16 WMMA：统一使用双缓冲 XOR-swizzle + 2×NPT 寄存器分块的单遍融合 `k_ht4r_wmma_gu_mid`（合并 `gate+up+SiLU*up+dn.suh+FWHT128`，消除 `guv16` 显存往返与 `k_ht4r_mid_rot_h`）、`d % 256 == 0` 时自动启用双块 `BM=256` 融合 `k_ht4r_wmma_dn256m`（否则回退 `k_ht4r_wmma_dn`），以及按 `d/8` 自适应块尺寸且支持共享专家门控与 HC 写回融合的 `k_ht4r_reduce_f16`（旋转域 `hv2::fwht128` 在 `gfx1151` 上采用纯 VALU DPP/`permlane16`/`permlanex16` 实现，HC `q8g64` 反量化 `k_dequant_q8g64_bf16` 采用合并向量化访存，并启用 `hc2_skip_xb` 跳过冗余 FP32 `d_xb`）。
- 2D Dense 与 `lm_head`：P=1 decode 走按批总块数与最少 4 个 K-tile 保底预算 split-K 的 `k_ht_gemv<..., true>` 及同输入多矩阵融合 `k_ht_gemv_multi<true>`（覆盖 SharedExp `gate+up`、GDN `qkv+z`、QSA `q+k+v+index_qk_proj` 四矩阵融合），P≥2 verify / 小批次走 `k_ht_wmma<..., true>`（含 SharedExp `ht_wmma_pair` 融合），大 prefill 走 `k_ht_deq_bf16_h<true>` + hipBLASLt；`lm_head` 支持按高频词表聚合成 `IQ4_NL` `draft vocab`，且并发 MTP 起草支持 `mtp_draft_batch` 与聚批 `ht4r` MTP MoE。35B 与 80B P=1 decode 默认启用无损 HC 融合（纯 GGUF Q8_0 走 `k_hcf_q8_d2048_fused`，可用 `QWENOX_HCF_Q8_FUSE=0` 关闭；混合 `q8g32+bf16` 如 `UD-Q8_K_XL` 及全原生 `BF16` GGUF 走 `gemv_silu` + `bf16/q8g32` `hc_up_combine` + `k_hcf_wn_bf16`；原生 HGN `q8g64` 走 `k_hcf_down_c8k_q8g64`/`k_hcf_down_c10k_q8g64` + `k_hcf_upc_128_q8g64`/`k_hcf_upc_160_q8g64` + `k_hcf_wn_q8g64_d2048`/`k_hcf_wn_q8g64`）、无原子 GDN 前端融合（BF16 走 `k_gdnf_bf16_pre`，Q4CP 走 `k_gdnf_q4cp_pre`）、`hv <= 40` 单块无原子 `k_gdn_step_gn_f2`（可用 `QWENOX_GDN_STEP_F2=0` 切回）、PLE BF16 `bf16_gemv_brow` 投影、20-block 旁路流预取（覆盖下一层 `attn_hyper_connection` 权重，可用 `QWENOX_DECODE_PF_BLOCKS` / `QWENOX_DECODE_PF_NEXT_HC=0` 调整）以及可选的 `QWENOX_ROUTER_Q8`（支持 `E=256, K=8` 32-block 与 `E=512, K=10` 64-block 单 launch 融合 `k_router_q8_topk_p1`，同步完成 `ht4r`/`ht43` FP32/FP16 输入旋转与专家累加器清零，默认关闭，设 `QWENOX_ROUTER_Q8=1` 开启），启用量化缓存时自动刷新 decode 预取表指向量化后权重。格状专家路径不使用 `QWENOX_MOE_A4`。

### 实测对照（Qwen4-35B-A3B，`gfx1151`，Linux / TheRock 10.1.0）

- **硬件与模型**：AMD Ryzen AI MAX+ 395 / Radeon 8060S（`gfx1151`），`Qwen4-35B-A3B-UD-Q8_K_XL`（Q8_0 PLE）。
- **转换实测**（BF16 源，开启 `--hessian` + `--imatrix` + `--refine-sv`）：
  - 路由专家（40 层 × 256 专家）：`1404.0 s`，`15.07 GiB`（无校准约 `895.6 s`，`gate_up` `22.53 dB`、`down` `22.54 dB`）。
  - 2D Dense + `lm_head`（261 矩阵，`lm_head` 自适应阻尼 `0.64`）：`128.9 s`，`0.90 GiB`。
- **KLD / PPL 与速度**：WikiText-2 test 32 chunks × 512（8,160 计分位置，以 `UD-Q8_K_XL` 为基准）；串行速度取 2K / 8K / 32K prompt + `--gen 128`；MTP 取 77-tok C++ 代码任务 `--spec-gen 256 --gamma 0`。

| 方案 | 补丁体积 | Mean PPL(Q) | Mean KLD | Same Top-1 | Decode (2K / 8K / 32K) | MTP 代码 | Prefill (2K / 8K / 32K) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `UD-Q8_K_XL`（基线） | — | 6.0526 | 0.0000 | 100.00% | 48.1 / 47.7 / 48.0 tok/s | 70.6 tok/s | 2728 / 2917 / 2912 tok/s |
| `i4r`（专家, A4=3） | 15.47 GiB | 6.0928 | 0.0799 | 89.65% | 52.3 / 52.0 / 52.4 tok/s | 89.6 tok/s | 3085 / 3689 / 3362 tok/s |
| `ht4r`（仅专家, BF16 源校准） | 15.07 GiB | 6.0572 | 0.0488 | 91.96% | 53.7 / 52.8 / 52.7 tok/s | 77.8 tok/s | — |
| `ht4r`（仅 Dense + `lm_head`, BF16 源校准） | 0.90 GiB | 6.0727 | 0.0383 | 91.67% | — | — | — |
| `ht4r`（专家 + Dense + `lm_head`, data-free） | 15.97 GiB | 6.2109 | 0.1128 | 85.80% | 69.0 / 68.8 / 68.8 tok/s | 91.4 tok/s | 2874 / 3264 / 3106 tok/s（16K 3281） |
| **`ht4r`（BF16 源，专家 + Dense + `lm_head` 全校准）** | **15.97 GiB** | **6.0544** | **0.0619** | **89.89%** | **69.0 / 68.8 / 68.8 tok/s** | **91.4 tok/s** | **2874 / 3230 / ~3150 tok/s**（16K **3281**） |

- 16-chunk 单模块 KLD 消融（仅该模块为 data-free `ht4r`，其余 Q8）：`idx = 0.0000`、`lm_head = 0.0145`、`shared = 0.0295`、`qsa = 0.0457`、`gdn = 0.0497`。
- Windows 平台尚未实机验证。
