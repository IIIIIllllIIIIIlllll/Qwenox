# 编译与验证

*English: [BUILD_EN.md](BUILD_EN.md)*

## 环境

Linux 版的 GPU 目标为 `gfx1151`（AMD Strix Halo）。当前 CI 和 Release 构建固定使用 **TheRock 10.1.0（gfx1151）**中的 `hipcc` / AMD clang；部分加速路径依赖 10.1，不要与旧版 ROCm 或 TheRock 混用。`build.yml` 是发布构建工具链的基准。

引擎需要 TheRock 中的 HIP、rocBLAS、hipBLASLt、rocPRIM 开发文件和 Linux C++ 标准库。API 还需要 g++、libpng、libjpeg、libwebp 开发包；nlohmann/json 已随仓库放在 `third_party/nlohmann/json.hpp`，不需要系统安装。构建脚本使用 `flock`，回归测试还需要 Python 3。

Ubuntu 可安装主机侧依赖：

```bash
sudo apt install build-essential libpng-dev libjpeg-dev libwebp-dev python3 util-linux curl
```

Linux TheRock 可按 CI 的方式准备：

```bash
TR="$HOME/therock"
mkdir -p "$TR"
curl -fL -o /tmp/therock.tar.gz \
  https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.1.0.tar.gz
tar -xzf /tmp/therock.tar.gz -C "$TR"
rm /tmp/therock.tar.gz
export HIPCC="$TR/bin/hipcc"
export LD_LIBRARY_PATH="$TR/lib:$TR/lib/rocm_sysdeps/lib:$TR/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

不要把 GPU 架构参数直接套用到其他显卡。

## `build.sh`（Linux 统一入口）

```bash
bash build.sh                 # 默认 all：引擎、API、TUI 设置工具、网页启动器并行编译
bash build.sh --bundle        # all + 收集分发所需运行库
bash build.sh engine [名字]   # 只编引擎 → build/<名字>（默认 qwenox-engine）
bash build.sh bench           # engine 的别名；benchmark 已内置在引擎中
bash build.sh api             # 只编 API 服务器和 CLI 工具
bash build.sh api-tests       # 只编译 API / 协议组件测试，不运行它们
bash build.sh settings        # 终端设置工具 → ./qwenox-settings
bash build.sh launcher        # 网页启动器 → ./launcher_settings
bash build.sh test            # 编译并运行回归测试与 kernel 单测
```

主要产物：

| 文件 | 内容 |
|---|---|
| `build/qwenox-engine` | GPU 引擎；内置 `--bench` 性能测试，见 [BENCHMARK.md](BENCHMARK.md) |
| `build/qwenox-api` | OpenAI 兼容 API 服务器 |
| `build/tok_cli`、`build/tpl_cli`、`build/eng_cli` | tokenizer、模板、引擎协议 CLI |
| `qwenox-settings` | 编辑和静态检查 `service.conf` 的 TUI，不启动服务 |
| `launcher_settings` | 8729 端口的网页配置与启动器 |
| `build/http_selftest` | 手动 HTTP 测试服务器，不是自动退出的测试程序 |
| `build/toolparse_test`、`build/snap_cuts_test`、`build/inject_test` | API 模板、工具解析与注入防护测试 |
| `build/vision_test`、`build/engine_host_test` | 图片处理、引擎监听地址测试 |
| `build/ktest` | 引擎 kernel 单测 |
| `build/lib/` | `--bundle` 收集的运行库和对应 GPU 架构的 kernel db |

行为要点：

- 编译默认在 8 GiB 内存限额和超时保护下进行：引擎/ktest 600 秒，API 各目标 120 秒。`QWENOX_TIMEOUT_SCALE` 可按正整数倍放宽超时，例如慢速构建机可使用 `QWENOX_TIMEOUT_SCALE=6`。
- 二进制先写入临时文件，成功后原子替换；编译失败保留上次成功的对应二进制，并返回非零状态。
- 引擎或 API 正在运行，或者另一个编译/启动任务持有锁时，脚本会拒绝编译。先停止服务再编译。
- 常用环境变量：`HIPCC`（默认取 PATH 中的 `hipcc`，其次 `/opt/rocm/bin/hipcc`）、`GPU_ARCH`（默认 `gfx1151`）、`CXX`（默认 `g++`）、`ROCM_PATH`（无法从 `HIPCC` 推断 TheRock/ROCm 根目录时使用）。按上方环境准备示例设置后，可直接运行 `bash build.sh`。

```bash
HIPCC="$HOME/therock/bin/hipcc" GPU_ARCH=gfx1151 bash build.sh
QWENOX_TIMEOUT_SCALE=6 bash build.sh engine
```

默认构建使用当前工具链和系统图像运行库，不保留 `build/lib/`。分发时加 `--bundle`，脚本会根据 ELF 的实际依赖收集 TheRock/ROCm 用户态运行库、libpng/libjpeg/libwebp 依赖闭包，以及 `GPU_ARCH` 对应的 rocBLAS/hipBLASLt kernel db。二进制使用 `$ORIGIN/lib` RPATH，启动脚本也会显式使用这套私有库。部署时复制整个 `build/`；glibc、libstdc++ 等基础系统库仍由目标系统提供。

## 编译选项（供参考）

引擎使用 `-O3 -Werror --offload-arch=gfx1151`，链接 rocBLAS 和 hipBLASLt。默认拆分多个 GPU translation unit 并行编译，并单独编译、链接主机侧的 `tokenizer` / `chat_template` / Jinja 模板对象（供内置 `--bench` 使用）；`QWENOX_SPLIT_TU=0` 可退回单 TU。不要自行添加 `-ffast-math`，它会改变数值行为。

API 使用 C++17、`-O2 -Wall -Wextra -Wpedantic -Werror`，链接 `-lpng -ljpeg -lwebp -lpthread`。GGUF 模板由 `third_party/llama/` 中的 llama.cpp Jinja 引擎执行，其 MIT 许可证随源码和发行包提供。`tools/pipeline/build_api.sh` 只是 `build.sh api` 的兼容包装。

只有 `--bundle` 构建会添加 `$ORIGIN/lib` RPATH 并收集运行库。

## 回归测试与小组件测试

### 一键回归：`build.sh test`

```bash
bash build.sh test
```

该目标不只运行 kernel 单测，它会：

1. 编译 `build/ktest` 和 `api-tests` 目标中的组件测试程序。
2. 运行服务进程识别、CVEC 启动配置、GGUF i4r 嵌入/加载、KV 准入和 KV 页记账回归。
3. 编译并运行 `tools/pipeline/ktest.cu` 中的 GPU kernel 单测，预期末尾为 `== ALL PASS ==`。

`dense_shadow_selection` 检查 64 MiB 边界、矩阵维度、权重类型及 HC 原地缩放路径的排除条件。`dense_shadow_q8g32_g4_exact` 逐位比较重排后 Q8 缓存与普通 Q8 解量化的 BF16 输出。完整模型按 [BF16 缓存对照方法](BENCHMARK.md#稠密权重的-bf16-缓存) 测试，并以相同 token、分段和 KV 配置比较两组 `--ppl` 的逐行 `ppl_token`。

长 prefill 回归覆盖以下边界。运行 `QWENOX_GEMVMR_MAXP=48 bash build.sh test` 可同时覆盖 48 行的多行 GEMV 测试。整模速度与输出对拍见 [128K 验证](BENCHMARK.md#128k-完整预填充)。

- `gdn_gn_padded_cut_exact` 对比 131 行连续扫描与第 64 行切分的带填充扫描。要求递归状态、有效 BF16 输出逐位一致，行尾哨兵保持不变。
- `index_q8_top1024_exact` 将 Top-1024 升序块号与 CPU 排序逐项比较，包含同分情况。Q8 WMMA 的 FP32 评分须与参考值完全一致。两档预算都覆盖四路并集掩码，以及连续和分页 KV 的分区注意力。注意力对 CPU 参考使用测试打印的误差界。
- `zone_pad_flat_exact` 和 `zone_pad_paged_exact` 比较 QSA 分区末趟门控的连续布局与填充布局，覆盖空末区、非空末区和平铺或重排的 KV 页。
- `spec_greedy_floor` 覆盖禁用、严格阈值边界、首个候选排除、尾部截断及与成本门控的组合。Q2 紧凑词表修正的索引和图重放另见 [MTP 采样算子测试](MTP.md#解码算子与模型自检)。
- `gguf_q40_widen_exact` 检查 Q4_0 有符号码、零比例、负比例、行与块重排和专家暂存。 `gguf_q4k_q5k_widen_exact` 比较连续块反量化后的 FP32 字节，`gguf_widen_short_rejected` 要求复制前拒绝截断输入。实模型按[快速开始](QUICKSTART.md)配置 Agent Venus，运行 `QWENOX_BENCH_FORMAT=gguf build/qwenox-engine --bench`，确认预算 2048、主干 48 层、内置 MTP、Q5_0 PLE，且预填充与解码均正常完成。
- `router_group_e512_exact` 检查 512 专家、top-10 的 GGUF 去重分组布局。覆盖 2、4、5、8 行以及全部共享、部分共享、互不共享的输入，逐项核对专家编号、成员数、槽位顺序、计数器复位和边界哨兵。
- `ht_wmma_pair_partial_exact` 对 dtype 16 双投影逐一检查 1 至 16 行批次，两个不同输出行距下的有效行均须与 17 行带边界检查的路径逐位相同，紧邻输出的哨兵行须保持全零。`ht4r_moe_g2_h_p7_m*_relrms` 检查多趟路由专家计算，覆盖 3-bit 和 4-bit 双缓冲读取，相对均方根误差上限为 0.005。
- `draft_q2_rescore_*` 将 HT4（2048 维）和 HT（2560 维）的 1 行、4 行重算结果与完整输出头 GEMV 对照。分数绝对误差上限 0.05，置信度绝对误差上限 0.0001，候选 argmax 必须相同。`draft_q2_q8_tail_n8_exact` 只在最后 512 维给出非零输入，检查 8 行选块与 Q8 分数。`moe_q4k_q51_verify_exact` 将 2、5、8 行输出与 12 行批次对应行逐位对照。
- `hc_scatter_padded_exact` 检查 10304 行距、填充哨兵与注入部分和。`hc_down_silu_bf16_exact` 和 `hc_up_full_bf16_exact` 对比 HC 融合路径与分步执行的 BF16 输出，分别覆盖 129 行尾块和完整 128 行块。Trellis 专家用 `ht4r_wmma_p117_*` 检查不满 128 行的分桶与两个 64 行桶逐位一致。
- `index_q8_wmma32_tmax` 在 8192 和 32768 个键块下分别检查 1536 行和 384 行的查询批次。CPU 用整数点积和 FP32 分头缩放、求和独立计算参考值，以双精度保存最后两个 FP32 因子的精确乘积。VG 路径直接舍入至 FP32，`gfx1151` WMMA 路径直接舍入至 FP16。两种精度的分数各自要求零差异，选出的 512 个块须与 FP16 参考分数的选择结果完全一致。先舍入至 FP32 再转 FP16 可能改变临界分数的并列关系。

这些测试不加载模型权重；CVEC、KV 等主机侧测试不需要 GPU，但 `ktest` 需要可用的 `gfx1151` GPU。router Q8 用例覆盖 256/512 专家形状以及 `P=2`、`P=16` 的量化与 GEMM 数值校验；GDN verify 回放用例覆盖 `hv=32/48/64` 动态行宽（`gdn_row_f`）下的 `rowsave`/`bf16_verify_pre_b`/`commit`（含 FP32/BF16 与越界哨兵校验）；原生 BF16 GGUF 用例覆盖 BF16 词嵌入查表（FP32 与 4-branch HC BF16）、BF16 多行/单行单块 GEMV（含 `kSilu` 融合与行不变性）、BF16 融合 HC up+combine、合并访存 BF16 MoE GEMV（`P=1` 精度与 `P=12` 去重位级一致）以及 `gguf_map::add_q8` 零拷贝/行列重排 BF16 直通；prefill 融合回归覆盖 GDN 融合块扫描与门控 RMSNorm（`k_gdn_fused<uint16_t, true>`，`amdgpu_waves_per_eu(16, 16)` 96 VGPR 双 WG/WGP 驻留，`QWENOX_GDN_FUSED_GN=0` 可关）、GDN 门控投影合并（支持量化与原生 BF16 权重，`QWENOX_GDN_AB_MERGE=0` 可退回 `in_proj_a`/`in_proj_b` 双 GEMM）、`N=8192, K=2048` BF16 输出 hipBLASLt 分半（`QWENOX_LT_SPLITN=0` 可退回单次调用）、GDN 滑窗卷积 L2Norm（`k_gdn_conv_l2n_b_strip`）、QSA 并集 WMMA（`k_qsa_wmma_u<..., 2>` 192 VGPR 双 WG/CU 驻留与门控融合尾声，`QWENOX_QSA_GATE_FUSE=0` 可关）以及 QSA 双 query 分区并集与末趟门控融合（`k_qsa_wmma_zone_u2`、`qsa_wmma_zone_gate`、`qsa_wmma_zone_u2_gate`，`QWENOX_QSA_ZONE_U2=0` 可退回单 query 分区核）。kernel 单测不能代替完整模型的数值和性能回归，完整回归见 [NGRAM.md](NGRAM.md) 的“复现”一节。

### 单独编译和运行组件测试

```bash
bash build.sh api-tests
```

`api-tests` **只编译，不运行**。以下命令可按需执行：

```bash
build/toolparse_test                         # 工具调用解析，无需词表或模型
build/engine_host_test                       # 监听地址解析与实际 bind/connect
clang++ -std=c++17 -O2 tools/repeat_penalty_test.cpp -o build/repeat_penalty_test && build/repeat_penalty_test  # llama.cpp 风格惩罚滑窗与分块草稿行计划（无需 GPU 或模型；末尾输出 TOTAL: PASS）
clang++ -std=c++17 -O2 tools/sampler_test.cpp -o build/sampler_test && build/sampler_test  # HostSampler 采样链、top_p/min_p/top_k 边界、稠密/稀疏等价、贪心 logit_bias 与残差采样（无需 GPU 或模型；末尾输出 sampler_test: ALL PASS；产物位于 build/sampler_test）
python3 tools/api/api_sampling_test.py --api build/qwenox-api  # HTTP API 采样校验回归：验证贪心 logit_bias、presence_penalty 统一 REPEAT 窗口、top_p=0 透传、未实现 llama.cpp 采样字段的 400/放行判定、stderr `REQ <id> start` 行记录的生效采样参数，以及采样方案的 `<基础模型>-<方案名>` 模型 ID（/v1/models 列出全部方案、按请求套用方案覆盖表且响应回显该 ID、裸模型名跟随全局生效表、未知后缀不报错）（需先构建 API 与 Python 3 标准库，无需 GPU/模型；Windows 换用 --api build/qwenox-win.exe；末尾输出 RESULT PASS，自动停止假引擎并清理临时目录）
python3 tools/gguf/gguf_i4r_embed_test.py --cxx g++  # 专用 GGUF 嵌入/加载往返
build/vision_test --decode-only              # PNG/JPEG/WebP 解码、Qwen4(0.5/0.5) 与 Qwen3.8(ImageNet) 归一化、2x2 merge patch 序、缩放边界及多图预处理，无需模型或词表
build/inject_test ./models/tokenizer 100     # 注入防护；需要真实 tokenizer.json
build/snap_cuts_test ./models/tokenizer 100  # SNAPS 切点；需要真实 tokenizer.json
```

`inject_test` 和 `snap_cuts_test` 的最后一个参数是随机用例轮数，可按需要增大。它们只使用词表，不加载模型权重。

`build/http_selftest` 默认在 `127.0.0.1:8799` 提供 `/v1/models`、`/echo`、`/sse` 等手动测试路由，会持续运行直到按 **Ctrl+C**，不要把它当作自动返回测试结果的程序。

### 预填充停滞回归

修改预填充事件、[停滞检测](CRASHDIAG.md#预填充停滞)或 Windows 引擎监管时运行。
使用 Python 3 和 C++17 编译器，无需 HIP、GPU、模型或词表。Windows 在 Git Bash
中运行，需要 Windows SDK 和可用的本机回环临时端口。

```bash
# Windows
python tools/pipeline/prefill_watch_test.py --cxx "${THEROCK:-/c/therock-dist-windows-gfx1151-10.1.0}/lib/llvm/bin/clang++.exe"
# Linux
python3 tools/pipeline/prefill_watch_test.py --cxx g++
```

工具提取实际进度和等待代码，用模拟 HIP 事件验证完成层折算、分块边界、计时重置、
取消时安全读回、查询错误、查询阻塞和读回阻塞。Windows 另用模拟引擎验证 API
仅自动拉起一次和打包期间主动停止。约 40 秒，退出码 0 且末行
`PREFILL WATCH TEST: PASS` 为成功。测试子进程、模拟日志与崩溃报告位于
`build/watch-*/`，结束时自动清理。真实 GPU 停滞和驱动行为需另行验证。

### GGUF 聊天模板回归

模板路由测试验证 HGN 内部模板、GGUF 内嵌模板（含 Qwen4-35B-A3B 的 `off`/`low`/`high`/`xhigh` 思考等级、`/admin/overrides` 校验与强制/默认冲突协调以及控制台静态资源同步）、模板渲染异常归因（HTTP 400 `chat_template_error`、`/health` `events` 摘要、`logs/api-events.jsonl` 持久化、`/logs` 查询与 `/admin/logs/clear` 清空）、缺模板时聊天端点返回 503 以及原始 completions 不受影响。先运行 `bash build.sh api`（Windows 为 `bash build_win.sh api`），再执行：

```bash
python3 tools/api/api_chat_template_test.py --api build/qwenox-api
```

该测试只需要 Python 3 标准库，在临时目录创建合成词表并启动本地假引擎和 API，不需要 GPU 或模型权重。成功时末尾输出 `RESULT PASS`；测试自动停止子进程并清理临时目录。

真实权重对拍验证 `tpl_cli` 与 Jinja2 对 GGUF 内嵌模板的渲染一致性，覆盖 thinking/effort、system/developer、工具调用和结果排序、图像内容、注入文本及错误路径。依赖 `bash build.sh api` 生成的 `build/tpl_cli`、Python 3 和 Jinja2 3.1.6，以及 GGUF 第一个分片；不需要 GPU：

```bash
python3 tools/api/chat_template_ab_test.py --tpl-cli build/tpl_cli \
  --gguf /path/to/model-00001-of-00002.gguf \
  --gguf /path/to/another-model.gguf
```

每个权重的每个用例必须输出一致的成功/失败状态，成功时正文逐字节一致；末尾输出 `PASS: <数量> comparisons, 0 failures`。`--gguf` 可重复。该测试只读取 GGUF 元数据，不生成文件。

### API 断连回归

测试在临时目录创建合成词表，启动本地假引擎和 API，覆盖 chat、completions、responses 三个生成端点的流式/非流式断连、排队、协议收尾及后续请求，不需要 GPU 或模型权重。

Linux 先运行 `bash build.sh api`，然后执行：

```bash
python3 tools/api/api_disconnect_test.py --api build/qwenox-api
python3 tools/api/api_disconnect_test.py --api build/qwenox-api --slots 2
```

Windows 先运行 `bash build_win.sh api`，将 `--api` 改为 `build/qwenox-win.exe`；测试脚本会自动添加 `--console`：

```bash
python tools/api/api_disconnect_test.py --api build/qwenox-win.exe --slots 2
```

成功时末尾输出 `RESULT PASS`。

### API 协议与流式用量回归

`tools/api/api_regression_test.py` 与 `tools/api/api_think_guard_test.py` 配合确定性假引擎 `tools/api/api_fake_engine.py` 验证 OpenAI Chat Completions、Completions、Responses 与 Anthropic Messages 协议行为，覆盖参数校验、工具调用、WebP/图像输入、并发排队、思考护栏续写（含不覆盖首轮缓存计数）以及流式 Token/缓存命中上报（引擎预填充完成后下发 `C <req> <n_prompt> <n_cached>`，Anthropic `/v1/messages` 流式在 `message_start` 即返回准确的 `input_tokens` 与 `cache_read_input_tokens`；长预填充排队期间先发 SSE `: keep-alive` 注释；强制 `tool_choice`、命中 `stop_sequences` 与无 `C` 行的旧引擎回退均被覆盖）。

前置依赖为编译好的 API 二进制（`bash build.sh api` 或 Windows `bash build_win.sh api`）、Python 3 标准库与 `data/tokenizer`，不需要 GPU 或模型权重。`api_think_guard_test.py` 会自动拉起并停止假引擎与 API，结束时清理临时目录：

```bash
python3 tools/api/api_think_guard_test.py --api build/qwenox-api
```

运行 `api_regression_test.py` 时先分别启动本地假引擎与测试 API，结束后停止两个进程（Windows 将 `--api` 替换为 `build/qwenox-win.exe --console`）：

```bash
python3 tools/api/api_fake_engine.py --port 18730 --slots 1
build/qwenox-api --engine 127.0.0.1:18730 --port 18731 --tokenizer data/tokenizer --overrides ""
python3 tools/api/api_regression_test.py --base http://127.0.0.1:18731 --engine 127.0.0.1:18730 --slots 1
```

两项测试成功时均以退出码 `0` 并在末尾输出 `RESULT PASS`；不保留持久产物。

### API 服务端覆盖验证

`tools/api/api_override_verify.sh` 验证 `/admin/overrides` 服务端参数覆盖（控制台「采样」子页）的功能、持久化与鉴权。覆盖校验（非法字段/模式/取值返回 400）、强制/默认值/上限语义、贪心与思考字段改写、`seed` 覆盖（固定种子的改写与注入、`-1` 剥掉客户端固定种子恢复每次请求随机）、`X-Qwenox-Overrides` 响应头、重启后覆盖表从文件恢复以及 `QWENOX_API_ADMIN_KEY` 管理密钥鉴权。

脚本在 Linux 下用生产环境变量（`start_hgn.sh --check`）于 `:8732` 起真实引擎、`:8733` 起测试 API，需要 `gfx1151` GPU 与已配置的模型；覆盖表写入临时文件，不影响 `data/api-overrides.json`。先运行 `bash build.sh api`（可用 `SKIP_BUILD=1` 跳过构建），再执行：

```bash
bash tools/api/api_override_verify.sh
```

成功时最后一行输出 `API OVERRIDE VERIFY: PASS`；脚本自动停止本次启动的引擎与 API 并删除临时目录，运行日志保留在 `logs/apiovr-*.log`。

## 启动服务

构建完成后的模型准备、网页启动器、无图形环境备用方式和停止方法统一见 [QUICKSTART.md](QUICKSTART.md)，本文不再重复启动步骤。

## Windows（TheRock）

Windows 使用独立的 `build_win.sh`，在 Git Bash 中运行：

```bash
bash build_win.sh              # 引擎、API、网页启动器、GUI/TUI 设置工具
bash build_win.sh engine       # 只编引擎
bash build_win.sh bench        # engine 的别名；使用 qwenox-engine-win.exe --bench
bash build_win.sh api          # API 前端 → build/qwenox-win.exe
bash build_win.sh launcher     # ./start_win.exe + ./launcher_settings.exe
bash build_win.sh settings     # GUI 设置工具 → ./settings_win.exe
bash build_win.sh settings-tui # TUI 设置工具 → ./qwenox-settings.exe
bash build_win.sh test         # 配置/KV 主机侧回归 + 编译并运行 ktest-win
bash build_win.sh vision-test  # 编译 vision-test-win 并运行 --decode-only
```

`build_win.sh test` 先运行 CVEC 配置和 KV 主机侧回归，再编译、运行 `build/ktest-win.exe`；后者需要 GPU，但不需要模型权重。`vision-test` 生成 `build/vision-test-win.exe` 并运行 `--decode-only`（覆盖图片解码、Qwen4/Qwen3.8 归一化、2×2 merge patch 序、缩放与 32 像素舍入边界及多图预处理），不加载模型或词表。

构建候选 API 到单独路径：

```bash
QWENOX_API_OUT=build/qwenox-webp-candidate.exe bash build_win.sh api
```

### Windows 编译依赖与产物

编译入口必须在 Git for Windows 的 Git Bash 中运行，也可以双击 `build_win.bat`。不要用 WSL 的 `System32\bash.exe`。Git 只是编译期依赖，运行期不需要。

编译依赖：

- TheRock，默认路径为 `C:\therock-dist-windows-gfx1151-10.1.0`，可用 `THEROCK=` 覆盖。
- Git Bash、CMake、Ninja 和 Windows SDK；`CMAKE` / `NINJA` 可覆盖工具路径。
- GPU 架构默认为 `gfx1151`，可用 `GPU_ARCH=` 覆盖。

`build_win.sh` 会下载官方 [libwebp-1.6.0.tar.gz](https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz)，并校验固定 SHA-256：

```text
e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
```

WebP 以 Release x64、`/MT` 静态链接 decoder-only `webpdecoder`，源码与缓存位于 `build/deps/`，许可证位于 `build/third-party-licenses/libwebp/`。

首次引擎构建会把 TheRock DLL、MSVC 运行库和 `gfx1151` 对应的 rocBLAS/hipBLASLt kernel db 复制到 `build/`。这些运行产物自包含，复制到同架构 Windows 机器后不需要安装 ROCm/TheRock，也不需要设置 `HIP_PATH` 或 `ROCM_PATH`。

Windows 需要在 BIOS 中为 GPU 划分 96 GiB 显存。模型路径、KV 页池、并发、上下文和端口等都在根目录 `service.conf` 中配置，也可通过网页启动器或设置工具修改。

## 可选工具与常见编译问题

CPU 参考实现和权重检查器不参与 `build.sh`，可按需手动编译：

```bash
g++ -O3 -Werror -std=c++17 -o build/ref src/ref.cpp
g++ -O3 -Werror -std=c++17 -o build/hgn_dump src/hgn_dump.cpp
```

- 找不到 `hipcc`：检查 TheRock 10.1.0 是否按上方步骤解压，或通过 `HIPCC` 指定实际路径。
- 找不到 `rocprim/...`、`hipblaslt/...` 或 `-lhipblaslt`：检查同一套 TheRock 的开发头文件和库是否完整，避免与其他 ROCm/TheRock 版本混用。
- 找不到 `nlohmann/json.hpp`：确认仓库中的 `third_party/nlohmann/json.hpp` 存在。
- 找不到 `png.h`、`jpeglib.h`、`webp/decode.h`：安装上方图像开发包。
- 出现 `no kernel image` 或架构错误：核对显卡与 `--offload-arch`，不要只删除参数掩盖问题。
- `-Werror` 失败：保留诊断并修正对应兼容性问题，不建议直接关闭。

## 开发者实验开关（不对外暴露）

GGUF MoE 小批次（`P <= 48`，主干层）提供一组仅限开发者通过环境变量手动开启的冷门专家裁剪开关，默认关闭（零开销、不进入 `service.conf` / 启动器 / API）：

- `QWENOX_MOE_MIN_K`（默认 `2`）、`QWENOX_MOE_MAX_K`、`QWENOX_MOE_DROP_RATIO`、`QWENOX_MOE_DROP_MASS`、`QWENOX_MOE_SING_RATIO`、`QWENOX_MOE_MAX_UNIQ`、`QWENOX_MOE_PROTECT_ENDS`。
- 开启裁剪属于有损近似，会显著增大 KLD/PPL，仅用于内部速度与精度边界实验。
