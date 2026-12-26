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

### 其他配置

GGUF 基准同时读取 `service.conf` 的 `ROUTER_Q8`、`GGUF_NATIVE` 与 `GGUF_DENSE_Q6` 并传递给引擎；对比稠密层格式时，应保持模型、KV、上下文和并发等其他配置一致。

运行时从当前目录和可执行文件所在目录向上查找 `service.conf` 来定位项目
根目录，因此在项目根目录或 `build` 目录下启动都可以；`service.conf`
里的相对路径都相对于该根目录解析。

例如：

```bash
PREFILL_CHUNK=4096 build/qwenox-engine --bench
```
