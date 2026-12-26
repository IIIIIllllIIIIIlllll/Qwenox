# MTP 投机解码

*English: [MTP_EN.md](MTP_EN.md)*

引擎用 MTP（Multi-Token Prediction）投机解码加速文本生成：每轮先用轻量草稿头提出若干个候选 token，主模型一次前向验证全部候选。贪心模式按 token 精确匹配验收，采样模式按 p/q 精确拒绝采样，因此**输出分布与串行解码完全一致**，MTP 只影响速度、不影响质量。

## 开关与权重

`service.conf` 中的相关条目：

| 条目 | 默认 | 说明 |
|---|---|---|
| `MTP` | 1 | 总开关。设为 0 时启动器导出 `QWENOX_NOSPEC=1`，引擎完全不加载也不运行 MTP（无论外置 sidecar 还是主模型内置 MTP 头），退回纯串行解码。这是唯一"不做 MTP"的方式（v2 与含内置 MTP 头的 GGUF 置空 `MTP_FILE`/`GGUF_MTP_FILE` 并不会关闭 MTP） |
| `MTP_FILE` | `./models/qwen38-flash-next-mtp.hgn` | HGN（v1 与 v2）可选的外置 MTP 草稿头（`.hgn` 或同维度 `mtp-*.gguf`）。设 `MTP_FILE=""` 使用主模型内置草稿头（v1 为 4-bit，v2 已内嵌 8-bit 草稿头）；指定路径时覆盖内置草稿头（例如为 v2 挂载带 `mtp.spec_cost.*` 校准张量的 `drafter-r2` / `drafter-r2-ht4` 等外部草稿头）。网页启动器在 v1 与 v2 下均提供启用开关与文件选择 |
| `GGUF_MTP_FILE` | `./models/mtp-...-Q8_0.gguf` | GGUF 部署（`start_gguf.sh`）的外置 MTP sidecar。`MTP=1` 且指定了该文件时优先使用外置 sidecar、忽略主模型内置 MTP 头；置空时若主模型内嵌 MTP 头（如 `blk.<layers>.nextn.*` + BF16/量化专家）则自动启用内置 MTP 头，否则不做 MTP；完全关闭 MTP 请设 `MTP=0` |
| `NGRAM` | 0 | n-gram 草稿轮开关。0（默认）时启动器导出 `QWENOX_DRAFTER=mtp`，只跑纯 MTP；1 时 drafter 为 chain（ngram 轮优先、MTP 轮兜底）。n-gram 轮只在高度重复的内容（日志、样板代码）上偶有收益，多数场景下接受率低、反而拖慢，故默认关闭 |

drafter 也可以用 `QWENOX_DRAFTER` 环境变量直接指定（启动器不覆盖已 export 的值）：`mtp`（纯 MTP）、`chain`（ngram 优先 + MTP 兜底，采样时 ngram 轮按 llama.cpp 语义从目标分布重采样、按 token id 比对接受，MTP 轮维持精确拒绝采样，输出分布仍与串行采样一致）、`ngram`（纯 n-gram）、`serial`（串行基线，不投机）。

### 草稿头高频子词表（QDV1）

GGUF 读取内嵌词表，HGN 在 `QWENOX_TOKENIZER_DIR`、权重目录下的 `tokenizer/` 或权重同目录中查找 `tokenizer.json`。自动子表包含前 98,304 个 token、CJK 汉字及特殊和附加 token，按 128 行对齐，典型大小为 248,320 词中的 151,424 词。贪心与采样草稿图使用子表，主模型始终用完整词表验证。

| 输出头 | 默认草稿表 | Q2 粗筛表 |
|---|---|---|
| HT4R / HT4（dtype 26/27），d=2048 | Q2 | 576 B/行，83 MiB |
| HT（dtype 16），d=2560 | Q4CP | 704 B/行，102 MiB |
| 平面 Q8_0（q8g32），d=2560 | IQ4_NL | 704 B/行，102 MiB |

容量按 151,424 行计算。Q2 要求子表有 2,048–262,144 行且完整输出头行数为 128 的倍数。DFlash2 使用实体子表。HT 在输入旋转域粗筛，Q8 在原始输入域粗筛。每行最多选出 16 个互异的原词表块，每块 128 行，使用原输出头重算。块内可以包含子表以外的 token。紧凑的 2,048 个分数用于贪心选择、置信度计算和采样提案。更换提案可能改变接受率、验证批大小和固定种子的输出序列，分数接近时贪心序列也可能分叉。复测见 [MTP 解码基准](BENCHMARK.md#mtp-解码)。

单行 Q2 采样图在每次重放时把全局 token ID 映射到当轮选中的 16 个词块。取 top-k 前先加 logit 偏置，再按已提交的历史施加重复、存在和频率惩罚。未入选的词在提案中的概率为零，尚未验收的草稿不计入草稿惩罚历史。主模型仍在完整词表上应用全部修正，并使用实际提案概率进行拒绝采样。存在修正时，固定种子也可能产生不同序列。未启用 Q2 的普通 QDV1 子表草稿图不应用全局 ID 修正。

- `QWENOX_DRAFT_VOCAB_FILE=<path>`：使用自定义 QDV1 文件（可由 `tools/mtp/make_draft_vocab.py` 生成）。
- `QWENOX_DRAFT_VOCAB_FILE=0`（或 `off` / `none`）：显式关闭子词表，草稿头回退完整词表。
- `QWENOX_DRAFT_VOCAB_PREFIX=<N>`：指定自动构建子词表时的前缀高频区行数（默认 `98304`）。
- `QWENOX_TOKENIZER_DIR=<dir>`：HGN 自动构建子词表时显式指定包含 `tokenizer.json` 的目录。
- `QWENOX_DRAFT_Q2=1` 为表中的 2560 维输出头启用 Q2。启动命令为 `QWENOX_DRAFT_Q2=1 bash start_gguf.sh` 或 `QWENOX_DRAFT_Q2=1 bash start_hgn.sh`。设为 `0` 时，HT 使用 Q4CP，HT4R / HT4 和 Q8 使用 IQ4_NL。显式保留 Q8 的设置优先。
- `QWENOX_DRAFT_LM_Q8=1`：当 `lm_head` 为 `q8g32` 时保留草稿子表的 `q8g32` 编码，不做 `IQ4_NL` 量化。

### 验证阶段小批量优化

- **HT 稠密投影**（dtype 16，`P=1..16`）在 WMMA 的空行位置读取最后一个有效输入行，仅向输出或 split-K 暂存区写入有效行。适用于 GDN 的 QKV/Z 融合投影、输出投影及共享专家，保持权重布局和归约顺序。
- **跨 token 专家权重复用**仅限同一层、同一验证批次。`P=2..8` 时，支持融合的路由器（256 专家取前 8 或 512 专家取前 10）在 LDS 中生成活跃专家位图，各槽位并行计算专家编号的排序位置和同组内按 token 排列的位置。每个槽位保留自己的路由权重。HT43 分组路径每趟最多处理 5 行，块内同步后复用权重分块空间进行 gate/up 变换。GGUF 的 Q4_K gate/up 和 Q5_1 down 每趟最多处理 4 行，单行直接计算，Q4_K gate/up 每个工作组使用两个 wave。不同轮次之间不复用专家输出。
- **GGUF 分组数据**在启用去重时由融合路由器直接写出。若剪枝改变路由、关闭融合（`QWENOX_ROUTER_FUSE_V=0`）或批次超过 8 行，则走独立分组核。`QWENOX_GG_UQ=0` 关闭 GGUF 专家去重。权重遍历趟数是逻辑读取次数，无法直接换算为 DRAM 流量。
- **小批量免线程内联 PLE 聚集（`QWENOX_PLE_INLINE`）**：验证与合批验证等小批量（Windows IOCP `16*P <= 512`，Linux `io_uring` `16*P <= 256` 或 `madvise` 回退 `P <= 16`）默认在当前宿主线程直接计算行地址并异步投递读取，在第 0 层入队后再回收完成事件，避免逐轮创建/销毁工作线程（设 `QWENOX_PLE_INLINE=0` 可退回线程池路径）。
- **串行与冷却回退采样统一图（`QWENOX_SMS_GRAPH`）**：Windows 与 Linux 默认捕获包含词表惩罚修正与双遍基数 `top-k` 尾链的采样统一解码图（`samp=1`），在纯串行采样解码及 MTP 自适应冷却回退期间将前向计算、稀疏候选收集与宿主协议发送重叠在单次 HIP Graph 发射内（设 `QWENOX_SMS_GRAPH=0` 可退回图外采样）。
- **单段验证图重放（`QWENOX_VGRAPH`）**：Windows 与 Linux 默认按验证批大小 `P` 分别在稠密窗口（`base + P <= g_index_first`）与稀疏窗口（`base >= g_index_first`）捕获单段 HIP Graph（每档 `P` 首轮热身、次轮捕获，跨窗口交界轮与并发借用回退 eager），将整轮主干与跨流共享专家（`se_st_`）收敛为单次 `hipGraphLaunch`，避免 Linux ROCm 逐算子发射与跨流事件轮询拉高宿主 CPU 功耗及温度（设 `QWENOX_VGRAPH=0` 可退回 eager 验证）。
- **并行共享专家流（`QWENOX_SE_PAR_V`）**：验证批次 `P = 2..48` 在 HGN v2 与 GGUF 路径下均默认使用独立流与私有缓冲区并行执行共享专家与路由专家（设 `QWENOX_SE_PAR_V=0` 可退回串行）。
- **`q8g32_g4` 4 行交错布局与 FP16 WMMA（`QWENOX_Q8_G4`）**：加载 `q8g32` 稠密投影权重（`rows % 4 == 0 && cols % 128 == 0`，排除路由专家、词表嵌入、`lm_head` 与 HC 权重）时，默认在 GPU 权重池内原地重排为 4 行交错 split-scale 布局（`dtype 25`，零额外常驻显存），以 512B 连续访存消除 2 的幂行跨度 bank 冲突；`P = 1` 走无 WMMA 的 FP32 标量路径，`P = 2..8` 走单遍权重流 FP16 WMMA（支持 QKV/Z/A/B、Q/K/V 与共享专家 gate+up 单 launch 融合；`rows <= 2048 && cols >= 2048` 启用单 launch 块内 4-way split-K），长批次 prefill 通过 `k_dequant_q8g32_g4_bf16` 反量化（设 `QWENOX_Q8_G4=0` 可退回平面 `q8g32`）。
- **`q8g32` 小批量投影（`QWENOX_BROW_F32`）**：平面 `q8g32` 的验证批次 `P = 2..8` 多行 GEMV（`k_q8g32_gemv_mlpr`、`k_q8g32_gemv_fused4`）启用下一组权重软件预取；FP32 输入的长行矩阵（`cols >= 4096` 且 `rows <= 4096`，如 QSA `o_proj`）默认走 `k_q8g32_gemv_brow`（设 `QWENOX_BROW_F32=0` 可关闭）。
- **4-branch `d=2048, gr=256` 单发射与混精两段验证 HC 融合（`QWENOX_VHC_Q8_FUSED` / `QWENOX_HC_FUSE`）**：对于纯 `q8g32` 权重的 `d=2048, gr=256` 4-branch HC 模型，`P = 1..8` 在设备可同时驻留 40 个 256 线程 block 时默认启用 40-block 单发射网格同步融合算子 `k_vhc_q8_d2048_fused`（合并 `scatter_norm_inj`、`hc_down + silu` 与 `hc_up + sigmoid combine`；设 `QWENOX_VHC_Q8_FUSED=0` 可退回 3-launch 路径）；对于 `q8g32` 与原生 `BF16` 混合的 HC 权重（如 `UD-Q8_K_XL` 中 `down` 为 `Q8_0`、`up` 为原生 `BF16`），`P = 1..8` 默认走两段式融合路径（`q8g32_gemv_brow_silu_st`/`bf16_gemv_brow_silu_st` + `bf16_hc_up_combine_st`/`q8g32_hc_up_combine_st`，设 `QWENOX_HC_FUSE=0` 或 `QWENOX_Q8_FUSE=0` 关闭）。
- **4-branch `d=2560, gr=320` 与 `d=2048, gr=256` 无死锁双发射验证 HC 融合（`QWENOX_VHC_2K`）**：对于 `q6g64`（如 HGN v2）或 `q8g32`（如 GGUF `UD-Q4_K_XL` / `i4r`）权重的 `d=2560, gr=320` 4-branch HC 模型，以及 `q8g64` 权重的 `d=2048, gr=256` 4-branch HC 模型（如 35B HGN），`P = 1..8` 在未启用 `QWENOX_VHC_FUSED` 时默认走 2-kernel 融合路径 `launch_k_vhc_q6_d2560_2k` / `launch_k_vhc_q8_d2560_2k` / `launch_k_vhc_q8g64_d2048_2k`（down kernel 使 4 路 split-K 与 4 个分支一一对应，在片内完成单分支 `scatter_norm_inj` 并直接喂给 WMMA `hc_down + silu`；up kernel 执行 2-tile WMMA `hc_up + sigmoid combine` 并就地写回各自不相交通道的残差 `R`；无网格自旋栅栏，设 `QWENOX_VHC_2K=0` 可退回 3-launch 路径）。`q8g64` 权重的 MTP `P = 1` 草稿阶段同步复用 `launch_k_hcf_down_c8k_q8g64` / `launch_k_hcf_upc_128_q8g64`（及 `d=2560` 对应版本），常规 `q8g64` 单行与多行投影（`k_q8g64_gemv` / `k_q8g64_gemv_mr`）按每组 4 lane 合并 16B/4B 访存。
- **HT4 验证 MoE `g2`、融合投影与路由、小批量 HT4 门控及 BF16 QSA Split-K**：Halogen v2 / 0.22+ 3-bit/4-bit HT4 路由专家在验证阶段默认启用 FP16 激活与 `v_dot2acc_f32_f16` (`fdot2`) 的单趟 `TM=5` `g2` 融合内核（`k_ht43_moe_gu_mid_g2_h` / `k_ht4r_moe_dn_g2_h`，`gu` 使用 256 线程合并 `uint4 → LDS` 与下一 tile 寄存器预取，`P <= 5` 单趟读权不重读；`down` 的 3-bit 与 dtype 16 的 4-bit 权重通过连续 `uint4` 读取和 LDS 双缓冲加载，分别为 6 和 8 KiB/块，dtype 26 和 dtype 27 的 4-bit 权重直接读入寄存器；设 `QWENOX_HT4R_G2_F16=0` 可退回 FP32 `g2`）；`P = 2..8` 且路由权重为 BF16（`E=256/K=8` 或 `E=512/K=10`，`cols % 128 == 0`）时，默认通过单发射融合内核 `launch_k_router_topk_group_b` 合并路由 GEMV（BF16 路径采用 2 行/块 × 4 wave/行与 `k_bf16_gemv_brow` 逐位一致；亦支持 `QWENOX_ROUTER_Q8=1`）、softmax Top-K、MoE 专家分组及 HT4 输入旋转（设 `QWENOX_ROUTER_FUSE_V=0` 关闭）；单路 `ht4r`/`ht4`（`dtype 26/27`）稠密投影在 `P < QWENOX_HT_WMMA_MINP`（默认 `3`，多槽并发会合固定 `1`）时走 FP16 `fdot2` 的 `k_ht_gemv` / 多矩阵融合 `k_ht_gemv_multi_p`（合并 GDN `in_proj_qkv + in_proj_z` 与 QSA `q + k + v`），`P >= 3` 走 `ht_wmma` / `ht_wmma_pair`（合并 GDN `in_proj_qkv + in_proj_z` 与 QSA `k + v`，设 `QWENOX_HT_PROJ_FUSE=0` 关闭投影合并），同时为 `ht4r`/`ht4` 模型的少行 BF16 投影（`in_proj_a/b`、`shared_expert_gate`）启用按行并行 `bf16_gemv_row_mp_st`；BF16 KV 的单路稀疏验证（`nsparse <= 2048`）启用 Split-K `qsa_wmma_split_st` + `k_qsa_flash_combine_v2`（设 `QWENOX_QSA_VFY_SPLIT=0` 关闭）。
- **35B Q4C-P / BF16 GDN 验证前端融合**：`nqkv=8192, hv=32, cols=2048` 且 `in_proj_a/b` 为 `q4cp` 的 GDN 层在单路验证 `P = 1..8` 下通过 `launch_k_gdnf_q4cp_verify_pre_b` 单次融合完成 `conv1d + silu + l2norm + a/b 投影 + 卷积/行状态快照`；`in_proj_a/b` 为 `BF16` 时在单路 `P = 1..8`（`launch_k_gdnf_bf16_verify_pre_b`）与多段会合验证 `R <= 64`（`launch_k_gdnf_bf16_vseg_pre`）下均通过单发射融合完成同组状态与投影计算。

## 草稿长度 γ

`service.conf` 的 `MTP_GAMMA`（默认 0）控制每轮最多起草多少个 token：

- **0 = auto（推荐）**：greedy（temperature=0）规划上限为 4 步，起草过程中每步检查草稿头 top-1 置信度（θ = 0.9），一旦低于阈值即提前结束本轮起草（设 `QWENOX_CONF_EARLY_STOP=0` 可退回起草完再截断，用于逐位对拍）；采样由置信门动态规划（第二个草稿需第一次抽中的概率 ≥ 0.95，第三个起各需前一次 ≥ 0.98），上限 7 步。
- **1–8**：固定规划上限。置信门、并发调度、剩余生成长度和联合起草都可能让实际长度短于上限。

```bash
MTP_GAMMA=2 bash start_hgn.sh    # GGUF 权重用 start_gguf.sh
```

### 贪心草稿置信度下限

`QWENOX_SPEC_GREEDY_FLOOR` 默认 `0`（关闭），接受 [0,1] 内的有限概率。无效值会输出警告并关闭下限。单槽贪心 MTP（含 chain 中的 MTP 轮）遇到 top-1 概率严格低于下限的草稿时，将它和后续草稿排除在验证批次之外。若第一步即触发，主模型本轮只处理当前 token。第一步写入的草稿 KV 行仍属于已提交前缀。置信度在实际参与打分的范围内计算，Q2 路径为 2,048 个重算候选。此开关不作用于提示查找、n-gram 提案、采样或多槽部署。

低接受率提示可从 `QWENOX_SPEC_GREEDY_FLOOR=0.30` 开始实验，同时检查固定输出吞吐和自然贪心输出。缩短批次可能改变浮点舍入，也可能舍弃有效候选。要求复现输出时建议保持关闭。仅凭接受率上升无法判断是否提速。

### 成本与部署设置

**修改 γ 只需重启引擎，不需要重新编译。** 启动器在 `MTP_GAMMA > 0` 时把它导出为 `QWENOX_SPEC_GAMMA`；手动启动引擎时也可以直接设 `QWENOX_SPEC_GAMMA=2`。当外置 V2 草稿头携带全部 5 张 `mtp.spec_cost.*`（`cal_g` / `abar_g` / `cal_s` / `abar_s` / `t`）f32 校准张量时，这些小张量留宿主机不占 GPU 权重池，并**默认启用校准边际成本门控**（离线 `--gamma 0` 贪心上限为 7；以稳态每 token 耗时 `T` 结合几何验证耗时表 `v_ms[1..8]` 与草稿步耗时 `H` 逐 step 判定保留/丢弃尾 token 及是否继续起草，`ctx >= 16384` 自动叠加线性注意力行成本；可用 `QWENOX_SPEC_COST=0` 退回固定置信门 θ = 0.9 / 0.95 / 0.98，或用 `QWENOX_SPEC_COST_T=Tg[,Ts]` 显式覆盖 `T`）。

单路 Qwen3.8 Flash Next 可用[解码基准](BENCHMARK.md#mtp-解码)评估 7 步上限。服务端未设置 `QWENOX_SPEC_GAMMA` 时贪心默认上限为 4。显式设置 7 允许高置信轮继续起草，成本门或置信门仍可提前收链。`QWENOX_SPEC_COST_T=16,13.36` 仅对带校准张量的草稿头生效，分别给出贪心和采样每 token 的毫秒预算。使用前应核对所用草稿头日志中的校准值。改变上限或预算后，近并列的贪心输出以及固定种子的采样序列可能变化。

```bash
QWENOX_DRAFT_Q2=1 MTP_GAMMA=7 QWENOX_SPEC_COST_T=16,13.36 bash start_hgn.sh
QWENOX_DRAFT_Q2=1 MTP_GAMMA=7 bash start_gguf.sh
```

- **成本门控无损 Prompt Lookup（`QWENOX_PLD_SAMPLED` / `QWENOX_PLD_GREEDY`）**：单路 MTP 轮在调用草稿头前默认尝试在最近 16K 历史中做 `>= 4`-gram 后缀匹配与全接受续拷指针（0 ms 草稿开销，最多 7 个 token），按请求级在线逐位伯努利 EWMA 接受率与成本净收益 `E(m)·T - v_ms[m+1] - c_ov > 0` 决定长度 `m*`（净收益不大于 0 时自动让回 MTP 头并温和回拉先验）。采样模式下对 1-hot 提案执行严格无损拒绝采样与残差重采样，输出分布与串行采样一致；设 `QWENOX_PLD_SAMPLED=0` 或 `QWENOX_PLD_GREEDY=0` 可分别关闭。

γ 是全局设置，不支持逐请求修改：请求 JSON 里加 `gamma` 字段无效。

## 请求侧注意事项

- 未填写 temperature 时，API 默认 `temperature=1.0, top_k=20, top_p=0.95, min_p=0`，即采样模式；`temperature=0` 为贪心。
- HTTP API **不接受 `drafter` 字段**（会被静默忽略），drafter 只能由上述环境变量选择。
- 没有独立的 `draft_temperature`，也没有可调接受阈值。
- 采样模式下输出分布与串行采样一致，但具体 token 序列不保证相同；不同 γ 之间即使固定 seed 也不保证逐 token 一致。

## 看日志

```bash
grep -E 'spec(-sample)?:|depth acc:|spec(-sample)? time:' logs/*/engine.log | tail -30
```

典型输出：

```
spec: 215 tokens in 2.99 s = 71.8 tok/s | rounds=62 commit/round=3.47 rollbacks=17
spec depth acc: 1:0.887 2:0.886 3:0.895 4:0.879
spec time: draft=688ms verify=2250ms rollback+reprefill=1ms ingest=3ms
```

- `spec:` 是 greedy 轮、`spec-sample:` 是采样轮的汇总行；重点看 tok/s、commit/round（每轮平均提交的 token 数，越大越好）和 draft/verify/rollback 耗时。
- depth acc 的 `1:x 2:y 3:z` 是"接受前 1/2/3 个草稿"的**累计**比例，不是各层独立命中率。
- 日志的总体接受率是"接受草稿数 / 提出草稿数"，仅统计投机轮次（不含采样自适应冷却与回退期间产生的纯串行 token，`commit/round` 同理）。缩短 γ 常让这个百分比好看，却不一定更快：γ=3 时 30% 接受率 ≈ 平均接受 0.9 个草稿，加上每轮验证产生的 1 个 token，约 1.9 token/轮。

调 γ 的经验：如果第 1 个草稿接受率高、后面几项快速下降，优先试 γ=1/2；如果第 1 项也很低，缩短 γ 主要减少浪费，还应比较 `QWENOX_DRAFTER=serial` 是否更快。最终按稳定的实际生成 tok/s 和输出质量选择，不要只看接受率。

## 对照测试方法

手动比较 γ 时每次只改 `MTP_GAMMA` 并重启，在同一 prompt 上固定其余字段：

```json
{
  "temperature": 0,
  "presence_penalty": 0,
  "frequency_penalty": 0,
  "max_tokens": 512
}
```

temperature=0 是贪心对照，但不保证提高接受率。之后用你日常的采样参数重复比较；每组跑 3 次并剔除首次预热。注意：修改 temperature/top_k/top_p/min_p 或惩罚项会改变输出分布，接受率差异不能直接当作无损加速收益。采样时固定 seed 可辅助比较。

## 离线复现与自检

### 检查草稿层 K/V 写入

`--mtp-test` 用真实模型检查草稿层是否写入了每一行 K/V。准备一个支持 MTP 的 GGUF、配套草稿和文本提示的 token ID 文件（每行一个 ID）。提示至少含 2 个 token，长度不超过预填充分块大小。将 `MODEL`、`DRAFT`、`IDS` 分别设为这三个文件的路径，在仓库根目录运行以下命令。

```bash
QWENOX_GGUF_MTP="$DRAFT" QWENOX_INDEX_Q8=1 QWENOX_KV_PAGED=1 \
  QWENOX_PREFILL_CHUNK=4096 python3 tools/power/power_guard.py --abort-on-violation -- \
  build/qwenox-engine "$MODEL" --tokens-file "$IDS" --maxctx 8192 --mtp-test 8
```

测试先用标记字节覆盖草稿缓存，再重放提示。长度为 P 的提示应打印 `K/V writes PASS`，行数为 P−1。若整行保留标记，程序报告缺失的 K 或 V 及行号并以非零状态退出。后续的 top-1 接受率仅供参考。测试不写出权重或缓存文件。

默认只补录索引和 K/V。要覆盖完整注意力路径，设置 `QWENOX_MTP_INGEST_FULL=1`，用 2113 个 token 的提示分别测试 `QWENOX_INDEX_Q8=1` 和 `0`。回到默认路径前请取消设置 `QWENOX_MTP_INGEST_FULL`。

### 解码对照

离线复现 API 的 decode 路径（`tools/pp_prod.sh <tok> LABEL SPEC=256 ...`，`GAMMA=0` 为 auto）：

- `QWENOX_SPEC_CHAIN=1`：chain drafter；不设为纯 MTP。
- `QWENOX_SPEC_SAMPLE=temp,top_k,top_p,seed[,presence,frequency]`：拒绝采样模式；不设为 greedy。

γ 上限对照工具：

- `tools/mtp/gamma_force_check.sh`：让 greedy spec 对照参考序列验收，所有 γ 配置生成完全相同的 token，成对比较只剩计时噪声（约 ±1%）。直接比较不同 γ 时 greedy 轨迹会在近并列处分叉，单 prompt 可差 ±15–27%，不适合当对照。
- `tools/mtp/gamma_sample_check.sh`：采样模式多起点 × 多 seed 汇总（采样轨迹无法固定）。

### 解码算子与模型自检

修改草稿打分、采样或验证时，在 Linux gfx1151 运行以下检查。独立算子测试需要 TheRock 10.1.0 的 `hipcc`、Python 3 和 Bash。它提取引擎中的算子，按单翻译单元方式编译，对照 CPU 检查并列、词表尾部最大值、全负无穷行的 argmax、含候选溢出回退的基数 top-k，以及惩罚修正的逐位一致性。预期输出 `PASS` 且退出码为零，临时目录退出时清理。测试还用同一份 HIP 图重放不同的词块选择，覆盖缺失 ID、偏置与历史重叠、空修正列表，要求完整词表和紧凑词表的结果都与 CPU 参考逐位一致。

```bash
(
  set -euo pipefail
  mkdir -p build/tmp
  t=$(mktemp -d build/tmp/tg.XXXXXXXX)
  trap 'rm -f "$t/tg_kernels.inc" "$t/tgtest"; rmdir "$t"' EXIT
  sed -n '/\[tgk-begin\]/,/\[tgk-end\]/p' src/engine/parts/21_kernels_ple.inc > "$t/tg_kernels.inc"
  hipcc --offload-arch=gfx1151 -O3 -I"$t" tools/mtp/tg_kernels_test.cu -o "$t/tgtest"
  python3 tools/power/power_guard.py --track-child --abort-on-violation -- "$t/tgtest"
)
```

完整冒烟还需要 `bash build.sh` 的引擎与 API 产物、`service.conf` 配置的 HGN 主模型和草稿头，以及 `data/ppbench/tok8192.txt`（缺失时可用 `data/qsa-oracle/8192.tokens`）。脚本运行算子测试、8K 提示的贪心 MTP 和 chain，以及三个种子的 chain 采样。可设 `BASE=build/qwenox.base` 要求贪心 MTP 的 ID 序列一致。除温度检查外，还要确认 `logs/tg_verify.out` 末行为 `PASS`。结束后只清理该次生成的 `logs/tgv_*` 文件与汇总文件。测试自动退出，不留常驻服务。

```bash
HIPCC="$(command -v hipcc)" python3 tools/power/power_guard.py \
  --proc-name qwenox-engine --abort-on-violation -- bash tools/mtp/tg_verify.sh
test "$(tail -1 logs/tg_verify.out)" = PASS
```

## DFlash2 草稿头

引擎除内置/外置 MTP 外，也支持 DFlash2 块扩散草稿头（通过 `QWENOX_DFLASH2=<path>` 指定权重，服务模式配合 `QWENOX_DRAFTER=dflash2`，离线 `--spec-gen` 配合 `QWENOX_SPEC_DF2=1`）：

- **权重格式**：同时支持 GGUF sidecar（`BF16` / `Q8_0` / `F16` / `F32`）与原始 `.safetensors`（自动按文件魔数识别并映射张量名），加载时草稿投影固定以 BF16 存储，不做有损重编码。
- **支持的模型几何**（按权重张量维度自动推断，并与主模型 `hidden_size` 校验）：
  - `Qwen3.8-Flash-Next`：`H=2560`、`32q/8kv`、`FF=7680`、`rope_theta=10000`、非因果块注意力、目标特征为已完成层 `[5,15,25,35,45]` 的 4 流均值（`stream_mean`）。
  - `Qwen4-35B-A3B`：`H=2048`、`16q/2kv`、`FF=6144`、`rope_theta=10000000`、块内因果注意力（`dflash.attention.causal=true`）、目标特征为第 `[20,24,28,32,36]` 层注意力入口的 HC 混合读（`hc_mixed`）。
- **常用开关**：
  - `QWENOX_DF2_CONF`（默认 `0.5`）：按选择器累积概率截断送入验证的前缀长度（`0` 表示始终验证满块 `gamma=7`）。
  - `QWENOX_DF2_DV=0`：禁用 DFlash2 草稿 `lm_head` 的高频子词表（默认在已构建 QDV1 子词表时复用 `w_dv`；设为 `0` 回退完整词表）。
  - `QWENOX_DF2_PROF=1`：输出每轮草稿各阶段耗时（`inject` / `blocks` / `lm_head+topk` / `select` / `verify`）。
- **显存布局**：草稿上下文 KV Ring 以 FP16 存储（2048 窗口，5 层）。
- **当前限制**：仅用于单槽（`nslots=1`）、无前缀续算/检查点恢复的请求；不满足条件时自动回退。
