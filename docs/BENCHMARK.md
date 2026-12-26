# 性能测试工具

引擎内置性能测试模式：`qwenox-engine --bench`。模型和 tokenizer 路径
统一从项目根目录的 `service.conf` 读取，与正式运行使用同一份配置。

## 编译

```bash
# Linux
bash build.sh

# Windows（在 Git Bash 中，或双击 build_win.bat）
bash build_win.sh
```

编译产物（默认名；用 `bash build.sh engine <名字>` 或
`QWENOX_ENGINE_OUT=...` 自定义输出名时按实际路径替换）：

- Linux：`build/qwenox-engine`
- Windows：`build/qwenox-engine-win.exe`

## 运行

```bash
# Linux
build/qwenox-engine --bench

# Windows
build/qwenox-engine-win.exe --bench
```

`run` 关键字可加可不加，`--bench`、`--bench run`、`--bench --run` 三者
等价。测试的状态、错误和汇总输出全部使用英语；引擎初始化阶段会输出
引擎自身的诊断信息。

## 测试内容

测试按以下顺序执行；加载和 prefill 阶段出错即终止，decode 段在条件
不满足时跳过：

1. **加载模型权重**：加载 `service.conf` 中当前选定的 HGN 或 GGUF
   配置，包括 overlay 和 MTP 权重。模型文件不存在、映射失败、HIP
   初始化、arena、graph 或内存分配等任意异常都会终止测试。HGN
   overlay 文件缺失只警告并跳过（v2 权重不需要 overlay）；MTP 未
   配置时 decode 段跳过。
2. **Prefill 性能**：先做一次不计时的引擎预热，然后读取
   `data/qsa-oracle/*.tokens` 中的 token 文件，每个文件单独测量
   （每次采样前重置状态），最后输出每个 prompt 和整体加权平均值。
3. **增量 prefill（KV 延续）**：先用最大的 token 文件建立一个深上下文
   基座（默认 32768 token，不计时），然后链式地追加测量若干小批量
   增量（默认 101/301/501/1001/2501 token），深度随阶梯递增，模拟
   agent 式多轮对话的增量 prefill 路径。可用 `BENCH_INCREMENT=0` 关闭。
4. **TG / MTP 解码性能**：GGUF 模式优先直接读取当前模型内嵌词表
   （`tokenizer.ggml.*`），缺失时再依次回退到 `TOKENIZER_DIR` 和仓库内置的
   `data/tokenizer`；HGN 模式读取 `TOKENIZER_DIR`（支持目录或 `.gguf` 文件），
   不可用时回退到 `data/tokenizer`。对话模板与 API 服务一致：GGUF 模式执行权重
   内嵌的 `tokenizer.chat_template`，HGN 模式使用内置 HGN 聊天模板，并按
   `LiteralRange` 隔离提示词正文中的字面量控制符。使用三类固定的英语测试场景：
   Python 代码生成、创意写作、常识问答。贪心 MTP 解码，gamma 取 `MTP_GAMMA`
   （钳制在 1–8）。每个场景输出 TG 速度和 MTP 草稿 token 接受率。没有可用的
   MTP 权重、tokenizer 加载失败或 GGUF 缺少内嵌 `tokenizer.chat_template` 时
   该段整体跳过，且本次 bench 以退出码 1 结束。

## 配置覆盖

这些环境变量只调整测试行为，模型文件的选择始终由 `service.conf` 决定：

| 变量 | 默认值 | 说明 |
|---|---:|---|
| `QWENOX_BENCH_FORMAT` | 自动 | 强制选择 `hgn` 或 `gguf`（也可写在 `service.conf` 的 `BENCH_FORMAT` 里，环境变量优先；均未指定时优先遵循启动器写入 `service.conf` 的 `# start_win: weights=` 权重类型，其次按文件存在性在 `MODEL_FILE` / `GGUF_FILE` 间自动选择） |
| `QSA_INDEXER_BUDGET` | 0 | 0 取 2048 token，4096 取 4096 token。显式 `QWENOX_INDEXER_BUDGET`（2048 或 4096）优先。对比前核对日志 `qsa: indexer budget`。 |
| `BENCH_PREFILL` | `1` | 是否运行 prefill 与增量段（`0` 两段一起跳过） |
| `BENCH_PREFILL_REPEATS` | `2` | 每个 prefill prompt 的采样次数 |
| `BENCH_INCREMENT` | `1` | 是否运行增量 prefill 段（`0` 关闭） |
| `BENCH_INCREMENT_REPEATS` | `2` | 增量阶梯的重复轮数 |
| `BENCH_INCREMENT_BASE` | `32768` | 增量段的基座上下文深度（token） |
| `BENCH_INCREMENT_SIZES` | `101,301,501,1001,2501` | 增量批量大小阶梯（逗号分隔） |
| `BENCH_DECODE_REPEATS` | `2` | 每个解码场景的采样次数 |
| `BENCH_DECODE_TOKENS` | `128` | 每次解码生成的 token 数 |
| `BENCH_THINKING` | `1` | 解码场景模板是否启用思考模式（`1` 使用模板默认思考配置，`0` 传入 `enable_thinking=false` 直接生成正文） |
| `BENCH_CHAIN` | `0` | `1` 时走 serve 同款的链式投机解码（n-gram + MTP 联合起草），并追加英文「复述编辑」和三个中文对照场景 |
| `BENCH_SERIAL` | `0` | `1` 时追加一段纯串行 AR 解码（无投机）作对照，配合 `QWENOX_PERF=1` 输出分段耗时 |
| `MTP_GAMMA` | `4` | MTP 投机步数，钳制在 1–8 |
| `QWENOX_PURGE_STANDBY` | 关 | 仅 Windows：每次 prefill 采样前清空系统 Standby 页缓存，量真冷态；需要管理员权限，失败打警告后继续 |
| `PREFILL_CHUNK` | `0` | prefill 分段大小；`0` 使用平台默认值 |

### MTP 解码

在 `service.conf` 指定主模型和草稿文件。在 Linux gfx1151 仓库根目录逐个运行进程，同一格式固定 tokenizer、PLE、KV 类型和权重文件。以下命令对比同一程序的[草稿子表](MTP.md#草稿头高频子词表qdv1)。对比完整引擎时，另用基线二进制和默认草稿表运行同一命令。

```bash
for fmt in hgn gguf; do
  (
    unset QWENOX_SPEC_COST_T
    if [[ "$fmt" == hgn ]]; then
      export QWENOX_SPEC_COST_T=16,13.36
    fi
    for q2 in 0 1; do
      QWENOX_BENCH_FORMAT="$fmt" QWENOX_DRAFT_Q2="$q2" MTP_GAMMA=7 \
      MAX_CONTEXT=16384 PREFILL_CHUNK=4096 BENCH_PREFILL=0 BENCH_SERIAL=1 \
      BENCH_DECODE_REPEATS=3 BENCH_DECODE_TOKENS=128 \
        python3 tools/power/power_guard.py --track-child --interval 0.25 \
        --abort-on-violation -- build/qwenox-engine --bench || exit 1
    done
  ) || exit 1
done
```

启用时检查日志中的 `q2+top16-rescore`。同时报告三个场景、加权 TG、接受率和串行速度。模型加载、预热和提示预填充不计入 TG。自动规划用固定提示配合 `--spec-gen 256 --gamma 0`。测固定输出下的贪心耗时时，将 `QWENOX_SPEC_FORCE` 指向参考序列文件，文件从预填充首个预测之后的 token ID 开始。此模式覆盖验收结果，不能用于证明自然输出一致。采样对照可设 `QWENOX_SPEC_SAMPLE=1,20,0.95,42`，更换末尾种子多次运行，按总输出 token 数除以总耗时比较。每轮记录芯片温度，超过 100 °C 立即中止。测试不生成权重。

单独测量验证耗时时，使用相同的参考序列和 `--spec-gen 256 --gamma 0`，按 A/B/B/A 的顺序交错运行两份二进制，比较 `spec time` 中的 `verify`，同时核对轮数和各深度接受率。分段诊断另设 `QWENOX_KPROF=1 QWENOX_KPROF_V=1`，对齐 `base` 和 `P` 再比较。GDN 投影时间已包含在 `gdn` 中。GGUF 并行共享专家路径的 `moe:shared` 计时可包含路由专家执行时间。分段计时会影响图执行，须与 TG 吞吐分开测量。

单路参考值（tok/s）采用上面的命令，`QWENOX_DRAFT_Q2=1`，开启思考。Linux 6.18.20、TheRock 10.1.0、Ryzen AI MAX+ 395 / Radeon 8060S（gfx1151），分页 BF16 KV、PLE 开启、`ROUTER_Q8=0`。HGN 使用 Qwen3.8 Flash Next HT43 和 r2 HT4 草稿头。GGUF 使用 Dongfangshuo Qwen3.8 Flash Next UD-Q4_K_XL、Q4_K_M MTP、外置 BF16 PLE 和 `GGUF_NATIVE=bf16`。两种模型的聊天模板和提示长度不同，应在同一格式内比较。

单独评估批次规划时，固定二进制与 Q2 设置，先取消 `QWENOX_SPEC_COST_T`，分别测试 4 步和 7 步上限，再单独测 HGN 的预算覆盖。7 步上限对应包含当前 token 在内的最多 8 行验证。草稿头可以提前收链。接受率下降时，每次验证提交的 token 数仍可能增加，应结合 `commit/round` 和吞吐判断。`--bench` 在 `MTP_GAMMA=0` 时使用固定的 4 步上限。

| 格式 | Python | 创意写作 | 常识问答 | 加权 TG | 接受率 | 串行 |
|---|---:|---:|---:|---:|---:|---:|
| HGN | 79.6 | 68.2 | 71.3 | 72.7 | 73.1% | 40.5 |
| GGUF | 49.9 | 37.4 | 60.8 | 47.5 | 68.1% | 28.0 |

#### 低接受率提示

使用固定提示（如 `data/qsa-oracle/2048.tokens`）和匹配的模型、词表。单槽贪心分别设置 `QWENOX_SPEC_GREEDY_FLOOR=0` 和 `0.30`。自然生成 ID 与强制参考计时分开比较，缩短验证批次可能改变贪心轨迹。记录验证轮数、`commit/round`、回退次数和总吞吐。被下限排除的提案不计入接受率分母。

采样测试保持下限关闭。使用相同提示，设置 `QWENOX_DRAFT_Q2=1`、`--spec-gen 160 --gamma 7` 和 `QWENOX_SPEC_SAMPLE=1,20,0.95,42,1.0,0.2`，再换种子 43 和 44。末两项分别是存在和频率惩罚。另做两项惩罚均为零的对照，在相同惩罚设置下比较两份二进制。提案分布变化后固定种子也可能生成不同序列，修正计算的 CPU 对照见[图重放测试](MTP.md#解码算子与模型自检)。

### 稠密权重的 BF16 缓存

环境变量 `QWENOX_DENSE_SHADOW=device` 让 HGN 和 GGUF 在加载时将主模型线性注意力、自注意力和共享专家的量化二维投影解量化到同一块 HIP 设备内存。预填充 GEMM 直接读取 BF16 副本，合并的 gate/up、GDN a/b 投影可复用相邻副本。只缓存解量化后不超过 64 MiB 且至少两行的矩阵。原生 BF16、路由专家、HC、词表和草稿模型不占用这块缓存。单 token 解码仍读原权重。

未设置或设为 `0` 时关闭。`1` 选择 HGN v2 的 HT/Q6 锁页主机缓存。两种模式均额外占用内存，日志 `dense shadow:` 报告实际大小。缓存分配失败会打印原因并回退到按需解量化。分配成功时需为后续 KV、视觉塔和并发请求留出余量。比较时同时检查加载时间、短增量延迟、长提示吞吐和峰值内存。

在相同的 `service.conf`、token 文件集和上下文配置下运行两组，按相同的基座深度和追加长度逐行比较。测试 GGUF 时将 `hgn` 换成 `gguf`。

```bash
for mode in 0 device; do
  QWENOX_DENSE_SHADOW="$mode" QWENOX_BENCH_FORMAT=hgn MTP_GAMMA=4 \
  BENCH_INCREMENT_BASE=2048 BENCH_INCREMENT_SIZES=64,128,256,512,1024,2048 \
  BENCH_INCREMENT_REPEATS=2 BENCH_SERIAL=1 \
  python3 tools/power/power_guard.py --abort-on-violation --proc-name qwenox-engine \
    -- build/qwenox-engine --bench || break
done
```

#### 增量吞吐参考（tok/s）

Linux 6.18.20，Ryzen AI MAX+ 395 / Radeon 8060S（`gfx1151`），TheRock 10.1.0，单路、分页 BF16 KV、PLE 开启、`ROUTER_Q8=0`。HGN 使用 Qwen3.8 Flash Next HT43 和 r2 HT4 drafter，GGUF 使用 Dongfangshuo Qwen3.8 Flash Next UD-Q4_K_XL、Q4_K_M MTP、外置 BF16 PLE 和 `GGUF_NATIVE=bf16`。设备缓存分别占 5.47 和 5.42 GiB。

复现时在独立测试目录的 `data/qsa-oracle/` 只放仓库中的 `2048.tokens`、`8192.tokens`，增量语料取后者。上面的命令额外设 `MAX_CONTEXT=16384 PREFILL_CHUNK=16384 BENCH_PREFILL_REPEATS=1 BENCH_DECODE_REPEATS=1 BENCH_DECODE_TOKENS=32`。两轮追加共用一个基座，第二轮从 6080 开始。同一长度的吞吐按两轮 token 总数除以总毫秒数再乘 1000 计算。

| 格式与缓存 | +64 | +128 | +256 | +512 | +1024 | +2048 |
|---|---:|---:|---:|---:|---:|---:|
| HGN 关闭 | 245.6 | 393.5 | 606.4 | 825.1 | 1270.9 | 1525.2 |
| HGN device | 287.9 | 438.3 | 606.2 | 910.2 | 1380.5 | 1600.1 |
| GGUF 关闭 | 223.1 | 355.0 | 531.1 | 801.7 | 1309.0 | 1563.0 |
| GGUF device | 256.4 | 393.5 | 559.9 | 877.5 | 1410.2 | 1633.0 |

### 128K 完整预填充

`gfx1151` 上的 2560 维模型在长批次中使用以下路径。权重、KV 精度和选块预算保持不变。

- GDN 融合门控归一化与全稀疏分区 QSA 的 BF16 门控输出可写到空闲的 QKV 工作区。每行 6144 个有效值，行距 6208 个 BF16 元素，hipBLASLt 仍按 K=6144 累加。该布局要求批次至少 8192 行、直接 BF16 输出、融合 HC 注入且未收集 Hessian。混合稠密与稀疏的 QSA 批次使用紧密布局。环境变量 `QWENOX_OPROJ_PAD=0` 关闭行距填充。
- HC 下投影把 0.25 缩放与 SiLU 合入写回，FP32 累加值在激活后舍入到 BF16。融合注入保存分支部分和后，向量化归一化可复用 FP32 工作区存放 10240 列、行距 10304 的 BF16 残差，两次投影共用这一布局。`QWENOX_OPROJ_PAD=0` 同时关闭这项填充。仅写 BF16 的上投影可在 128 行完整块上省去尾部判断。
- Trellis MoE 上投影以 wave 内异或交换拼接权重，128 行桶对整个 LDS 分块写入中间值，只向全局内存写有效行。Q8 索引器在查询数至少 8192、键块数 4096～32768 时，将分数矩阵按 24 MiB 上限分批，每批最多 1536 行，组最大值另计。

以下 Linux 命令使用同一份 131072-token 输入的三个链接，每次从空状态测量，便于查看每轮速度。先在根目录的 `service.conf` 中将模型、PLE、MTP、tokenizer 等路径设为绝对路径。临时目录只存放链接，退出时清理。GGUF 对照将格式改为 `gguf`，并按下表设置分块与缓存。

```bash
set -euo pipefail
root=$PWD
mkdir -p build/tmp
tmp=$(mktemp -d build/tmp/pp128.XXXXXXXX)
tmp=$root/$tmp
trap 'rm -f -- "$tmp"/data/qsa-oracle/131072_{1,2,3}.tokens "$tmp/service.conf"; rmdir "$tmp/data/qsa-oracle" "$tmp/data" "$tmp"' EXIT
mkdir -p "$tmp/data/qsa-oracle"
ln -s "$root/service.conf" "$tmp/service.conf"
for i in 1 2 3; do
  ln -s "$root/data/qsa-oracle/131072.tokens" "$tmp/data/qsa-oracle/131072_$i.tokens"
done
(
  cd "$tmp"
  QWENOX_INDEXER_BUDGET=2048 MAX_CONTEXT=131072 PREFILL_CHUNK=32768 QWENOX_DENSE_SHADOW=device \
  QWENOX_BENCH_FORMAT=hgn BENCH_PREFILL_REPEATS=1 BENCH_INCREMENT=0 \
  BENCH_DECODE_REPEATS=1 BENCH_DECODE_TOKENS=32 MTP_GAMMA=4 \
  python3 "$root/tools/power/power_guard.py" --track-child --abort-on-violation \
    -- "$root/build/qwenox-engine" --bench
)
```

对照时保持同一模型、分块、缓存、KV 和输入。每档报告全部样本与总 token 数除以总耗时的加权吞吐。以连续三次 `131072_*` 均严格大于 2000 tok/s 判定该配置达标。另用相同的 `--tokens-file` 和 `--ppl` 比较逐位置损失，并用 `--show --gen 32` 检查长输入后的生成结果。

测 4096 档时仅把 `QWENOX_INDEXER_BUDGET` 改为 `4096`，固定输入与分块比较预填充。4096 默认使用逐 query 注意力。检查可选并集路径时分别设置 `QWENOX_QSA_UNION=0` 和 `1`，比较逐位置损失。分组会改变浮点归约顺序，生成 ID 可能不同。上面的吞吐门槛适用于默认 2048 档。

#### 128K 单路实测（tok/s）

Linux 6.18.20、Ryzen AI MAX+ 395 / Radeon 8060S（`gfx1151`）、TheRock 10.1.0。使用上文增量测试的两种模型、MTP 和 PLE 文件，分页 BF16 KV，`PLE_URING=1`、`ROUTER_Q8=0`、`GGUF_NATIVE=bf16`、`GGUF_DENSE_Q6=0`。模型加载与预热不计入预填充时间。下表 QSA 预算为 2048，每行独立启动进程，同一行内连续测试三次。

| 模型 | PREFILL_CHUNK | QWENOX_DENSE_SHADOW | 第一次 | 第二次 | 第三次 | 加权平均 |
|---|---:|---|---:|---:|---:|---:|
| HGN HT43 | 32768 | 0 | 2025.4 | 2029.4 | 2028.1 | 2027.6 |
| HGN HT43 | 32768 | device | 2037.1 | 2036.2 | 2035.5 | 2036.3 |
| GGUF UD-Q4_K_XL | 24576 | 0 | 2025.7 | 2061.5 | 2033.0 | 2040.0 |
| GGUF UD-Q4_K_XL | 16384 | 0 | 1990.7 | 2010.8 | 2009.3 | 2003.5 |

GGUF 的 16K 分块有一次低于目标。24K 分块的 GPU GTT 占用采样约为 33.9 GiB，16K 约为 26.7 GiB。GTT 读数不含全部主机映射权重，不能用来估计整机所需内存。吞吐结果仅适用于上述单路配置。

同一平台、权重与 KV 设置下，使用 `QWENOX_INDEXER_BUDGET=4096` 和 `QWENOX_DENSE_SHADOW=0`。默认逐 query 路径创建两个输入链接，在一个进程内连续测量。可选并集路径设 `QWENOX_QSA_UNION=1`，只保留一个链接，独立启动两次。下表仅统计单路预填充。

| 模型 | PREFILL_CHUNK | QWENOX_QSA_UNION | 第一次 | 第二次 | 加权平均（tok/s） |
|---|---:|---|---:|---:|---:|
| HGN HT43 | 32768 | 未设置 | 1672.9 | 1672.5 | 1672.7 |
| GGUF UD-Q4_K_XL | 24576 | 未设置 | 1643.7 | 1663.3 | 1653.4 |
| HGN HT43 | 32768 | 1 | 1816.7 | 1820.9 | 1818.8 |
| GGUF UD-Q4_K_XL | 24576 | 1 | 1835.1 | 1869.4 | 1852.1 |

HGN HT43 分块 32768，设 `QWENOX_QSA_UNION=1 QWENOX_QSA_ZONE=2`，在同一进程内用两个链接测得 1844.6、1846.5 tok/s，加权平均 1845.5。此设置在前 32K 也对符合条件的批次使用分区。优先保证逐 query 数值一致时应保留默认模式。

数值诊断使用相同权重、分页 BF16 KV、`QWENOX_INDEXER_BUDGET=4096`、`QWENOX_PREFILL_CHUNK=8192`，引擎参数为 `--tokens-file data/qsa-oracle/8192.tokens --maxctx 8256 --ppl`。按逐 query、并集的顺序，HGN PPL 为 26.1389、27.2256，GGUF 为 7.2556、7.2541。8191 个计分位置仅用于数值回归，该输入不能衡量模型综合质量。

HGN 长输入对拍改用 `data/qsa-oracle/65536.tokens`、`--maxctx 65600`、`QWENOX_PREFILL_CHUNK=32768`，共 65535 个计分位置。4096 档逐 query 的 PPL 为 62.9445。设 `QWENOX_QSA_UNION=1` 后，`QWENOX_QSA_ZONE=0/1/2`（仅并集、自动切换、强制分区）分别为 68.3335、76.7060、60.1133。8K 输入强制分区为 24.0292。自动切换和强制分区都可能改变贪心输出 ID，需要复现对照结果时使用逐 query 路径。

### 其他配置

GGUF 基准同时读取 `service.conf` 的 `ROUTER_Q8`、`GGUF_NATIVE` 与 `GGUF_DENSE_Q6` 并传递给引擎；对比稠密层格式时，应保持模型、KV、上下文和并发等其他配置一致。

运行时从当前目录和可执行文件所在目录向上查找 `service.conf` 来定位项目
根目录，因此在项目根目录或 `build` 目录下启动都可以；`service.conf`
里的相对路径都相对于该根目录解析。

例如：

```bash
PREFILL_CHUNK=4096 build/qwenox-engine --bench
```
