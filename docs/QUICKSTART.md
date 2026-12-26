# 快速开始

*English: [QUICKSTART_EN.md](QUICKSTART_EN.md)*

本文介绍如何使用 Release 中的预编译发行包，在 AMD `gfx1151` GPU 上启动 Qwenox。发行包已包含程序运行库，不需要安装 ROCm、TheRock 或开发工具链；模型权重需要单独准备。

## 1. 下载并解压

打开项目的 [GitHub Releases](https://github.com/IIIIIllllIIIIIlllll/gfx1151-tools/releases)，下载与你的系统对应的文件：

| 系统 | Release 文件 |
|---|---|
| Windows x64 | `qwenox-<版本>-win64.zip` |
| Linux x64 | `qwenox-<版本>-linux-x64.tar.gz` |

也可以下载 `SHA256SUMS` 校验文件完整性。

- **Windows**：解压 ZIP，进入解压后的 `qwenox-<版本>-win64` 目录。
- **Linux**：在下载目录执行以下命令，然后进入解压目录：

```bash
tar -xzf qwenox-*-linux-x64.tar.gz
cd qwenox-*-linux-x64
```

## 2. 准备模型

发行包不包含模型权重。默认推荐使用 **hgn v2 / HT4**，将文件放入发行包根目录的 `models/`：

```text
models/
  qwen38-flash-next-v2.hgn          # 主模型（含 v2 / ht43，或 Halogen 0.22+ HT4 如 qwen4-35b-a3b-ht4.hgn），必需
  qwen38-flash-next-ngram.hgn       # PLE n-gram 表（独立的 *-ngram.hgn，或同架构 .gguf 零拷贝借表），必需
  tokenizer/tokenizer.json          # 词表（NGRAM_FILE 或 MTP_FILE 指向含内嵌词表的 .gguf 时可省略）
  qwen38-flash-next-vision.hgn      # 视觉塔（.hgn 或 mmproj-*.gguf），仅视觉服务需要
```

引擎按 `.hgn` 张量形状自动识别模型架构维度，支持 Qwen3.8-Flash-Next（`d=2560`、48 层、512 专家/top-10、256K 原生上下文）与 Qwen4-35B-A3B（`d=2048`、40 层、256 专家/top-8、1M 原生上下文；可通过 `QWENOX_TOPK` 覆盖 top-k），同时原生支持 `hgn v2`（`variant 0x1208/0x1206`）与 Halogen `0.22+` `HT4`（`variant 0x1308/0x1306`，`{0x8d27, 0xb27b}` 哈希码本）的稠密层及 3D 路由专家。主模型已内嵌 MTP 草稿头（`mtp.*`），不需要独立的 `*-mtp.hgn`（也可叠加外部 drafter `.hgn` overlay、通过 `MTP_FILE=mtp-*.gguf` / `QWENOX_GGUF_MTP` 替换为同维度 GGUF MTP sidecar，或用 `QWENOX_NOSPEC=1` / `MTP=0` 关闭 MTP）。当独立 `*-ngram.hgn` 缺失时，可将 `NGRAM_FILE`（或引擎位置 overlay 参数 / `QWENOX_GGUF_PLE=<path.gguf>`）指向同模型的 `.gguf` 文件以零拷贝借用 `per_layer_token_embd.weight`（离线 CLI 亦可传 `--no-ple` 跳过 PLE 表加载）；`VISION_FILE` 同样支持 `.hgn` 与 `mmproj-*.gguf`。纯 `.hgn` 模式加载 Qwen4-35B-A3B（未挂含模板的 `.gguf` 伴随文件）时，引擎通过 `I META` 上报模型标识，API 自动回落至内置的 Qwen4-35B 聊天模板。在网页启动器中，Qwen3.8 与 Qwen4-35B 的 HGN v2 格式均支持按需启用并选择外置 `MTP_FILE`（`.hgn` 或 `mtp-*.gguf`；关闭时自动使用主模型内置草稿头）与 `VISION_FILE`（`.hgn` 或 `mmproj-*.gguf`）。仅运行纯文本服务时，清空视觉塔路径。加载视觉塔时，引擎会从 GGUF `mmproj` 的 `clip.vision.image_mean` / `clip.vision.image_std` 读取并校验三通道 RGB 归一化参数（`.hgn` 视觉文件按模型维度回落：Qwen4-35B-A3B `out_dim=2048` 使用 `0.5/0.5`，Qwen3.8-Flash-Next `out_dim=2560` 使用 ImageNet 常量），经 `I META`（`vision_mean`/`vision_std`）同步给 API 统一用于全部视觉请求，并在 `/health` 的 `vision` 字段中展示当前生效值。

### 使用 GGUF 权重

引擎按 GGUF 元数据（`qwen4exp.*`）自动识别同架构模型维度，支持 Qwen3.8-Flash-Next（`d=2560`、48 层、512 专家/top-10）和 Qwen4-35B-A3B（`d=2048`、40 层、256 专家/top-8，支持合并张量布局、`BF16`/`Q8_0`/`Q5_0`/`IQ4_NL` 内置 PLE 表、内置/外置同维度 MTP 及 `mmproj` 视觉塔），并支持全精度 BF16 以及常见 Q4/Q8 量化的 GGUF 权重（例如 Unsloth 发布的权重）。GGUF 的 BF16 稠密层默认保留原生 BF16，避免重量化精度损失；自动格式转换及显存、读取带宽取舍见下文“GGUF 稠密层格式”设置。少数特殊量化格式可能无法运行，这是符合当前支持范围的预期行为。

选择 GGUF 前需要注意：

- `UD-Q4_K_XL` 对显存要求较高。Windows 的可用显存可能无法满足 256K 上下文，因此不推荐使用这一量化版本。
- 标准 GGUF 路径无法使用本引擎的 4-bit WMMA 加速，性能上限不如 HGN。内嵌 i4r 专家的 Qwenox 专用 GGUF 可以走这条加速路径；制作和兼容性限制见 [GGUF → i4r 专家补丁](GGUF-I4R-PATCH.md)。

GGUF 主模型已包含词表（API、启动脚本与内置 `--bench` 均优先直接读取 `GGUF_FILE` 内嵌的 `tokenizer.ggml.*`，仅在内嵌词表缺失时依次回退到 `TOKENIZER_DIR` 与内置 `data/tokenizer`），不需要准备 `models/tokenizer/`。主模型的所有分片必须放在同一目录。在网页启动器中将权重类型切换为 GGUF（选择 Qwen4-35B-A3B 时自动锁定 GGUF），并填写第一个分片的路径。MTP sidecar 和视觉塔 `mmproj` 按需准备；不使用时，清空对应路径。

聊天、Responses 和 Messages 端点直接执行 GGUF 内嵌的 `tokenizer.chat_template`，包括该权重定义的 system、thinking 和工具消息格式。该字段必须存在且非空；缺失时引擎和 API 日志会指出权重可能异常，这些端点返回 503，原始 `/v1/completions` 仍可运行。未通过 `--model` 显式覆盖时，`/v1/models` 与响应中的 `model` 字段自动使用 GGUF 元数据 `general.name`，其中的空格归一为连字符（如 GGUF 中的 `Qwen4 35B A3B` 显示为 `Qwen4-35B-A3B`）。`/v1/models` 还在基础模型之外，为控制台「采样」页维护的每个采样方案列出一个 `<模型名>-<方案名>` 形式的模型 ID（如 `Qwen4-35B-A3B-A`）：用该 ID 发起的请求只对本请求套用对应方案的覆盖表，不改写服务端全局生效表，响应的 `model` 字段原样返回该 ID，客户端改选模型即可切换整套采样参数。用基础模型 ID 的请求按服务端当前生效的覆盖表处理；后缀不是任何方案名时不视为错误，同样按服务端生效表处理。HGN 权重在通过 `.gguf` 借用 PLE 表且该文件内嵌非空 `tokenizer.chat_template` 时同样自动采用该 GGUF 的内嵌词表、聊天模板与 `general.name`；纯 `.hgn` 启动时则使用 API 内置模板与默认模型名 `qwen3.8-flash-next`。

使用内嵌 i4r 的专用 GGUF 时，直接把它作为 `GGUF_FILE`，同时保持
`GGUF_I4R_PATCH=""`；`GGUF_MTP_FILE` 按需指向独立的外置 MTP sidecar（如
`mtp-*.gguf`，指定后优先于主模型内置 MTP 头），留空时若 `MTP=1` 且主模型内嵌 MTP 头则自动启用内置 MTP，完全关闭 MTP 请设 `MTP=0`。这种文件只能由 Qwenox 的扩展加载器使用，
不能替代通用 GGUF 分发。

网页启动器在 GGUF 模式的“推理设置 → 推理选项”中提供“GGUF 稠密层格式”选择（`service.conf` 的 `GGUF_NATIVE`）：`bf16`（默认）保留 BF16 稠密层，避免重量化精度损失，但增加权重读取量和显存占用；`1` 自动保留 K/IQ4 与全 BF16 模型的原生格式，混合量化模型的 BF16 稠密层转为 `q8g32`；`0` 将非 `Q8_0` 稠密层统一转为 `q8g32`。脚本启动对应 `QWENOX_GGUF_NATIVE`，改动重启后生效。

Agent-Venus-125BA6B-Q4_K_M 的四个分片放在同一目录。`GGUF_FILE` 指向首片，设置 `MTP=1`、`GGUF_MTP_FILE=""`、`GGUF_PLE_FILE=""`、`QSA_INDEXER_BUDGET=0`，使用内置 MTP、Q5_0 PLE 和 2048 token 的索引预算。清空外置专家补丁配置，分片目录不要混放其他 MTP 文件。加载器将 Q4_0 专家展开为 Q8_0，将 Q4_K/Q5_K 混合 gate/up 中的 Q4_K 一侧展开为 Q5_K。默认 q8g32 映射下的 Q4_0 稠密矩阵沿用原块比例。这些转换保留原整数值和比例，不改写 GGUF。加载时需要为展开的专家预留额外内存。Linux 保持注册供推理使用，Windows 复制到设备 arena 后释放暂存区。

“Router Q8 量化”是独立的推理选项，对带 BF16 Router 的 HGN / GGUF 生效。默认 `ROUTER_Q8=0`，保留原始 BF16 Router 权重；设为 `1` 时按行量化为 INT8，减少权重读取量但引入量化误差。脚本启动对应 `QWENOX_ROUTER_Q8`，改动重启后生效。

GGUF 权重可在加载时重压缩稠密层以降低解码带宽占用（不影响词嵌入与 MTP 草稿头）。网页启动器在 GGUF 模式下提供「dense Q6 重压缩」开关（`GGUF_DENSE_Q6`，脚本启动等价于环境变量 `QWENOX_GGUF_DENSE_Q6=1`）：稠密层转为 `q6g64`（约 0.76× 字节），每次启动多花约 10 秒一次性转换；gfx1151 + UD-IQ4_XS-i4r GGUF 实测（32×512 KLD 口径）Mean KLD 0.036、PPL +1.2%、decode 约 +7%。另有仅环境变量的 `QWENOX_GGUF_DENSE_Q4=1` 将稠密层与 `lm_head` 转为 `IQ4_NL`（约 0.53× 字节），`QWENOX_GGUF_DENSE_Q4=2` 仅压缩稠密层、保留 `lm_head` 为 `q8g32`；Q4 的精度代价明显更大（同口径 PPL +19%），未提供启动器开关。对于 4-branch HC 模型（`d=2560`），verify HC fusion（2-launch 融合路径）默认同时支持 `q6g64` 与 GGUF 原生 `q8g32`（`Q8_0`）HC 权重，无需额外环境变量；单槽位小批量验证下 `q8g32`（`P <= 8`）与 `Q6_K`（`P <= 5`）默认走低开销多行 GEMV 路径。

文件名或目录与默认配置不同时，可以直接在网页启动器中修改，也可以编辑 `service.conf`。

### 可选的稠密权重缓存

短增量 prefill 较多、内存充裕时，可在启动引擎前设置环境变量 `QWENOX_DENSE_SHADOW=device`，例如 `QWENOX_DENSE_SHADOW=device bash start_hgn.sh` 或 `QWENOX_DENSE_SHADOW=device bash start_gguf.sh`。它为注意力和共享专家的量化投影额外保存 BF16 副本，可能多占数 GiB。查看启动日志中的 `dense shadow:` 确认大小。默认关闭，取消变量或设为 `0` 并重启即可关闭。详见[基准对照方法](BENCHMARK.md#稠密权重的-bf16-缓存)。

### 128K 单路预填充

在 Linux `gfx1151` 上，Qwen3.8 Flash Next HT43 可用 `PREFILL_CHUNK=32768`，UD-Q4_K_XL 可用 `PREFILL_CHUNK=24576`。分块越大，预填充工作区越大。为视觉或并发留出空间时可减小分块。上述取值仅用于单路调优，启动器默认值及并发分块上限由原配置控制。

在 `service.conf` 中将 `QSA_INDEXER_BUDGET` 设为 `0`（默认 2048 token）或 `4096`，重启引擎生效。每块覆盖 4 个 token。较大预算保留更多上下文，预填充开销也更高。Linux 启动脚本和内置基准优先采用显式的 `QWENOX_INDEXER_BUDGET=2048` 或 `4096`。直接调用引擎也使用该环境变量。以引擎日志的 `qsa: indexer budget` 行为准。未标记预算的 SSD 快照不能命中，首次使用需要重新预填充。Linux 下可用 `bash start_hgn.sh --check` 或 `bash start_gguf.sh --check` 查看实际环境，不启动服务。

4096 档默认使用逐 query 注意力和 FP32 索引评分。启动前设 `QWENOX_QSA_UNION=1` 可启用并集和分区预填充，归约顺序不同可能改变预测结果。2048 档默认开启并集。详见[实测结果](BENCHMARK.md#128k-完整预填充)。

大批次的 GDN、QSA 和 HC 投影自动使用带行间隔的 BF16 工作区。可在引擎启动前设置环境变量 `QWENOX_OPROJ_PAD=0` 单独关闭行距填充，无需改动模型文件。实测条件与复现方法见 [128K 完整预填充](BENCHMARK.md#128k-完整预填充)。

## 3. 启动网页启动器

### Windows

双击发行包根目录的 `start_win.exe`。

若预填充已提交的 GPU 工作连续 120 秒无进展，默认结束引擎。Windows API 对自己
启动且已就绪的引擎自动重试一次，当前请求会中断。请保留故障时的
`logs/engine-api-*.log`，搜索 `[prefill-watch]`。超时设置和适用范围见
[预填充停滞](CRASHDIAG.md#预填充停滞)。

### Linux

在发行包根目录运行：

```bash
./launcher_settings
```

Linux 启动服务需要普通用户的 systemd 用户会话。默认配置要求启动前至少有 **110 GiB 可用内存**，可根据实际部署在网页启动器中调整 `MIN_AVAILABLE_GB` 和 `MEMORY_CAP_GB`。

有图形环境时，启动器会尝试自动打开浏览器；没有图形环境时，手动打开终端显示的地址。两种系统的网页启动器地址均为：

```text
http://127.0.0.1:8729
```

在页面中先选择模型（**Qwen3.8-Flash-Next** 或 **Qwen4-35B-A3B**），再确认权重类型、模型路径和部署参数，点击“保存并启动”，等待页面显示服务就绪。网页启动器按所选模型自动隐藏无效参数并联动校验：

- **Qwen3.8-Flash-Next**：支持 V1 / V2 / GGUF，原生上下文 256K（超过 256K 自动开启 YaRN），`MOE_A4` 在 V2 / GGUF 下显示（对 hgn v2 与 i4r 转换的 GGUF 生效），支持控制向量（`CVEC*`）。
- **Qwen4-35B-A3B**：锁定 GGUF 格式（隐藏 V1 / V2、词表目录、控制向量与 `MOE_A4`），原生支持 1M 上下文（保存时固定 `ROPE_FACTOR=1`、`ROPE_ORIGINAL_CTX=1048576`，不启用 YaRN）。

选择 GGUF 主模型文件时，启动器会读取 GGUF 头部元数据；若文件所属模型与当前所选模型不符，会在路径下方提示并提供一键切换。模型选择通过 `# start_win: model=` 写入 `service.conf`，并随左侧方案一并保存与切换。

启动器内置**显存预估与启动前检查**（`GET /api/config` 与 `POST /api/mem_estimate`）：仅读取权重文件头（不加载权重），按当前配置实时估算权重（排除不进显存的 PLE 表）、KV 缓存、Prefill 工作区、视觉塔与状态杂项的显存占用，并在保存栏与“运行”页启动前检查中展示分项条与余量；当余量不足（尤其启用视觉塔时）会标红提示并给出 `KV_POOL_TOKENS`、`PREFILL_CHUNK`、`KV_TYPE` 的可省显存建议，点击启动时弹出确认提醒。显存总量按平台实测：Linux 读取 `/sys/class/drm/card*/device/mem_info_gtt_total`（GTT 池），Windows 动态加载 `build\amdhip64_7.dll` 通过 HIP 查询（不可用时回退为物理内存的保守估计），并按 devarena 单次分配上限封顶（默认 95 GiB，可用 `ARENA_CAP_GB` 覆盖）。

Windows 需要在 BIOS 中为 GPU 划分 **96 GiB 显存**。如果默认 KV 页池过大，可在启动器中减小 `KV_POOL_TOKENS`。

#### Linux 无图形界面的备用方式

如果不方便通过浏览器访问网页启动器，可以使用发行包中的 TUI 配置工具：

```bash
./qwenox-settings
```

TUI 只用于编辑、检查和保存 `service.conf`，不会启动服务。保存并退出后，使用启动脚本检查并启动：

```bash
bash start_hgn.sh --check
bash start_hgn.sh
```

GGUF 权重将两条命令中的 `start_hgn.sh` 换成 `start_gguf.sh`。

## 4. 验证与停止

服务地址：

- OpenAI 兼容 API：`http://127.0.0.1:8731/v1`
- 网页控制台：`http://127.0.0.1:8731/`（含总览、权重、用量、请求、日志、采样等子页；「总览」子页内置实时性能卡片与「KV 池」卡片：前者通过 `/perf/stream` 展示单路与并发下的聚合解码速率、投机接受率及有效填充速率/进度，后者通过 `/kv` 实时展示共享 KV 页池占用分段及各槽位会话上下文用量，并在存在聊天模板等服务端错误日志时显示告警条；「权重」子页展示当前模型的常驻体积、每 token 活跃读取量、各模块/专家精度分布以及 Dense Q6、i4r、W4A4、MTP 等加速开关状态；「日志」子页展示 `logs/api-events.jsonl` 中持久化的结构化事件/错误日志，支持按分类/级别筛选与清空，可明确区分模型聊天模板报错与推理引擎故障；「采样」子页按当前加载的模型聊天模板自动切换「思考强度」可选项与说明：Flash-Next 内部模板为 `low` / `medium` / `xhigh`，Qwen4-35B-A3B 模板为 `off` / `low` / `high`（默认）/ `xhigh`，并在 35B 模板下校验与协调「思考开关」与「思考强度」的冲突）
- 健康检查：`http://127.0.0.1:8731/health`（附带当前内存态实时推理速率 `perf`、当前聊天模板来源 `chat_template` 与事件日志摘要 `events`）
- 事件日志：`http://127.0.0.1:8731/logs`（读取 `logs/api-events.jsonl`，可通过 `--event-log` 或 `QWENOX_EVENTLOG_PATH` 指定路径；`POST /admin/logs/clear` 清空）
- 实时推理性能：`http://127.0.0.1:8731/perf`（单次内存快照）与 `http://127.0.0.1:8731/perf/stream`（SSE 实时推送，由引擎 `SUB PERF` 长连接事件驱动；按并发槽位聚合活跃解码吞吐、有效预填充速率与活跃槽数 `prefill_slots`/`decode_slots`，空闲时归零）
- 权重与加速状态：`http://127.0.0.1:8731/weights`
- KV 页池与槽位实时占用：`http://127.0.0.1:8731/kv`（活跃会话、空闲热槽、RAM 检查点钉住页数及逐槽实时上下文长度）

使用支持 OpenAI 接口的客户端连接上述 API，发送一条对话请求，确认服务可以正常生成回复。健康检查可用于确认 API 是否在线，但不能代替实际推理验证。从其他机器访问时，将 `127.0.0.1` 替换为服务器 IP。

默认 `API_HOST="0.0.0.0"` 会监听所有网卡；只允许本机访问时，在 `service.conf` 中改为 `API_HOST="127.0.0.1"`。

通过网页启动器启动的服务，在 8729 端口页面点击“停止服务”；通过脚本启动时，在启动终端按 **Ctrl+C**，同时停止本次启动的 API 和引擎。启动失败时，根据页面或终端提示检查缺失文件和配置，并查看发行包 `logs/` 目录中的日志。

## 5. 采样参数与 `llama.cpp` 语义

引擎采用与 `llama.cpp` 默认链一致的固定采样顺序：`logit_bias → penalties → top_k → top_p → min_p → temperature → dist`。其中 `top_p` 与 `min_p` 作用在未缩放（`T=1.0`）的 logits 上，最后再应用 `temperature`。

| 参数 | 本引擎默认值 | `llama.cpp` 默认值 | 禁用值 / 语义 |
|---|---:|---:|---|
| `temperature` | `1.0` | `0.8` | 范围 `0..2`；`0` = 贪心（贪心模式不支持 `logprobs`） |
| `top_k` | `20` | `40` | 范围 `0..INT_MAX`；`0` 或 `>= vocab` = 不限（全词表） |
| `top_p` | `0.95` | `0.95` | 范围 `0..1`；`1.0` = 禁用，`0.0` = 仅保留最高概率候选 |
| `min_p` | `0.0` | `0.05` | 范围 `0..1`；`0.0` = 禁用，`1.0` = 仅保留最大 logit 候选 |
| `repeat_last_n` | `64` | `64` | 范围 `-1..INT_MAX`；`0` = 禁用整组 penalties，`-1` = 本请求全历史（prompt + 已生成 token 共享窗口） |
| `repeat_penalty` | `1.0` | `1.0` | 必须 `> 0`（兼容 `repetition_penalty` 别名）；`1.0` = 禁用 |
| `presence_penalty` | `0.0` | `0.0` | 范围 `-2..2`；`0.0` = 禁用，与 `repeat_penalty` 共用 `repeat_last_n` 窗口 |
| `frequency_penalty` | `0.0` | `0.0` | 范围 `-2..2`；`0.0` = 禁用，与 `repeat_penalty` 共用 `repeat_last_n` 窗口 |
| `logit_bias` | 空 | 空 | `{token_id: bias}`（`-100..100`）；贪心与采样模式均生效 |
| `seed` | 随机 | 随机 | 初始化引擎 `splitmix64` 随机流（跨引擎不保证逐 token 一致） |

每个生成请求实际生效的采样参数（默认值补齐与服务端 overrides 改写之后、发往引擎的值）记录在 API 日志（stderr）的 `REQ <id> start ...` 行：

    REQ 42 start chatcmpl-abc prompt=128 max=1024 sampled temp=1 top_k=20 top_p=0.95 min_p=0 seed=18273645(random)

`seed` 后的 `(pinned)` 表示请求显式指定了种子（结果可复现），`(random)` 表示由 API 随机抽取；`penalty=`、`repeat=`、`bias=`、`logprobs` 仅在对应功能生效时追加。贪心请求（`temperature: 0`）显示 `greedy` 及仍然生效的 `repeat=` / `bias=`。

未实现的 `llama.cpp` 采样字段（`typical_p`/`typ_p`、`mirostat`、`dry_multiplier`、`dynatemp_range`、`xtc_probability`、`top_n_sigma`、`adaptive_target`、`min_keep` 以及自定义重排的 `samplers`）：传入生效值时 API 返回 `400`，传入禁用默认值时正常放行。
