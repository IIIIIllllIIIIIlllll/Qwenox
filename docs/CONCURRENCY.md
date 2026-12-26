# 并发请求（PARALLEL）

面向轻负载的并发：几条请求同时进来时不必排队等前一条生成完。行为分两种：

- **decode（吞吐聚合）**：多条序列的 MTP 投机轮在"会合"（rendezvous）处合批——
  各自起完草稿后交出 GPU 等待，最后到的那个人（或等待窗口超时的人）执行**一次**
  跨槽位的合批 draft / verify。所以并发 decode 的总吞吐随路数上涨。
- **prefill（吞吐平分）**：长 prompt 按分段做，GPU 只在分段边界和层间让出点
  轮转，任意时刻只有一条 prompt 在上卡。k 条 prompt 同时 prefill 时每条大约
  分到 1/k 的吞吐（见下文 SRPT 规则）。

并发对拍使用 greedy 或带 seed 的采样请求（API 显式传 `seed`，引擎协议
`SEEDED`）。无 seed 的采样请求不保证复现。GGUF 并发生成的限制见[确定性](#确定性)。

## 配置

`service.conf`（同名环境变量优先）：

| 项 | 默认 | 说明 |
|---|---|---|
| `PARALLEL` | 4 | 同时运行的请求数（序列槽数），1–8。1 = 旧的单路行为 |
| `KV_PAGED` | 1 | `PARALLEL>1` 必须；启动器拒绝 `KV_PAGED=0` + `PARALLEL>1`（引擎侧会降级为 1 槽并告警） |
| `KV_POOL_TOKENS` | 1048576 | 全部槽位共享的 KV 页池大小（token）。取 `max(KV_POOL_TOKENS, MAX_CONTEXT)`；0 = 正好一条 `MAX_CONTEXT` 序列 |
| `MAX_CONTEXT` | 262144 | 单条请求的输入+输出上限，同时是池的默认大小 |
| `KV_TYPE` | q8 | 主模型本体 KV 数据类型（bf16 每 token 约 37.5 KiB，q8 约减半，nvfp4 再减约 41%；1M 池 12 层本体 q8 约 12.7 GiB、nvfp4 约 7.5 GiB，10 层 35B 更低） |
| `MTP_KV_TYPE` | bf16 | MTP 草稿头独立 KV 数据类型（默认 `bf16`，可选 `fp16` / `q8`；仅 1 层，1M 池 `bf16`/`fp16` 约 2.0 GiB、`q8` 约 1.0 GiB；与本体解耦，关闭 MTP 时不生效） |
| `RCKPT_MAX` | 8 | RAM 检查点（GDN 状态）个数上限，单个约 118 MB |
| `QSA_INDEXER_BUDGET` | 0 | 全槽共享。2048（配置值 0）与 4096 的检索结果影响 KV 和递归状态，SSD 快照按预算隔离指纹。4096 档还区分逐 query 与并集模式。两档都不复用未标记预算的快照。 |
| `KVSNAP_MAX_GB` | 0 | SSD KV 快照容量上限，0 = 关闭 |

注意：`PARALLEL` / `KV_POOL_TOKENS` 缺省缺省值（旧版 service.conf 没有这两项时）
在启动脚本里是 1 / 0；随包的 service.conf 显式写的是 4 / 1048576（= 4 × 256K）。

引擎读 `QWENOX_PARALLEL`（启动器导出；超出 1–8 会被夹到该范围），API 启动时从
引擎 `INFO` 的 `kv_slots` 字段得知路数，开同样多的 GEN 连接加一个控制连接
（`PING/INFO/MEM/VIZ` 走控制连接，不占槽）。每个连接一个读线程，每个 `GEN` 一个
工作线程；同一连接同时只允许一个 `GEN`（重复 `GEN` 被拒）。第 N+1 个请求在
API（槽位守卫队列）和引擎（FIFO 准入队列）里排队，直到有槽位空出；排队中可以
取消（`X`），客户端断连自动取消。

每多一路约多占 0.27 GiB 显存（Windows 实测：512K 页池下 2 路 → 8 路多 1.6 GiB）。
构成：每槽一份 GDN 状态 `d_S`（113 MB）+ verify 回滚检查点 `d_ckpt`（约 118 MB）
+ conv/ring/indexer raw + MTP 流状态（`d_mR` 池的一行）+ 页表；另外会合 verify
的共享行窗口按槽备份一份（9 行 ≈ 50 MB，`QWENOX_VR_RESTORE`，见确定性一节）。
MTP 层的 KV（独立 1 层按 `QWENOX_MTP_KV_TYPE` 分配）与 indexer keys（pool layer nqsa）
共用同一份分页表，和主干 KV 一样按页取用，不按 `MAX_CONTEXT` 每路预分配。
逐槽补录与跨槽合批补录都要按各槽的页表写入对应的草稿 K/V 行，完成后才能继续起草。

## decode：会合合批（聚合）

只对 MTP 投机解码（默认 drafter）生效；n-gram 轮和纯串行 decode 不参与合批。

- **会合 verify（VerifyPool，D2-S2a）**：各序列起完一轮草稿后提交自己的 verify
  段并交出 GPU，最后提交的人（或首个提交后等满窗口的人）成为 executor，跑**一次**
  多段合批 verify（`verify_segments`）。窗口 = `QWENOX_VR_WAIT_MS`（默认 50 ms，
  1–5000）。合批行预算 = `kVSnapRows` = 48 行（并发时；单路 9 行；HGN v2 verify 的
  专家分组去重 `moe_gg`/`moe_gdx`、HT4 trellis `BN=16` 分桶 FP16 WMMA MoE（多槽默认
  `P=2..48`，`QWENOX_HT4R_WMMA_VSEG=0` 或 `QWENOX_HT4R_WMMA_MINP` 可调）、2-kernel
  `q8g64` verify HC 融合（`d=2048` 覆盖单遍多 tile `PB=1..48`，`QWENOX_VHC_MP=0` 退回 14 行分块；`d=2560` 8 行分块）、
  BF16 多行单遍 GEMV（`P=9..48`，与 `P<=8` 逐位一致，`QWENOX_BF16_MP=0` 退回 8 行分块）、
  多段合批 BF16 GDN 前端融合（`k_gdnf_bf16_vseg_pre`）、多段合批 QSA 预处理与注意力（`qsa_prep_idx_vseg` / `qsa_attn_vseg`，支持 `bf16`、`q8` 与 `nvfp4` 分页 KV，`QWENOX_VSEG_QSA_PREP=0` / `QWENOX_VSEG_ATTN_BATCH=0` 可退回逐段）、合批 PLE 投影与归一化（`prefill_chunk_vseg` 整批投影后仅逐段执行 conv/ring）、
  并行共享专家流 `se_pv` 与 Q8 路由均覆盖至 48 行 / 512 槽）——某段装不下就退回该
  worker 的串行 verify（记 `fallbacks`）。判分/发射/回滚仍由各 worker
  重新拿到 GPU 后自己完成，取消与中断语义不变。`QWENOX_NO_VR=1` 退回旧的
  单段串行 verify。
- **会合 draft（DraftPool，D2-S3c）**：同样的会合形状，executor 跑**一次**跨槽
  合批 MTP draft（`mtp_draft_batch`，与逐槽串行 burst 逐位一致）：支持 `kpt=8/10`
  分组 MoE、整批提升 `index_qk_proj`、合批 `DraftQ2Head` 贪心与紧凑 `[B][2048]` 采样词表头，以及轮首延迟合批的验证后 MTP ingest（`mtp_ingest_vseg`，`QWENOX_MTP_INGEST_BATCH=0` 可退回逐槽即时 ingest）。窗口 =
  `QWENOX_DR_WAIT_MS`（默认 25 ms）。`QWENOX_NO_DR=1` 关闭。
- 成员计数：整个 decode 循环算成员（任何退出路径都减计数，否则会合永远等
  超时）；采样 chain 在 `occ.eff_b > 1` 时跳过独立串行 `ngram` 轮，避免退池占卡打断
  同批并发槽位（联合 `jx_ngram` 扩展仍随合批 MTP 轮工作）；贪心 chain 的独立 `ngram`
  轮每轮自行退出。只有一路在跑时回合直接走串行路径（`active <= 1` 不提交；单路时还会
  用每槽 verify hipGraph）。
- **占用 γ（OccGamma）**：合批时一轮成本随路数 B 增大，γ（草稿长度）按会合
  人数动态选（`E(γ)/T(B,γ)` 最大，带逐深度接受率估计、滞回和每 8 轮一次
  的深度探测）；行预算先按 `48/B - 1` 夹住。γ = 0 仍跑第 1 步 MTP draft（写入
  MTP KV）但 verify 只送 cur 一行，等于一次合批 AR。greedy 用实时人数（输出
  与 γ 无关）；带 seed 的采样请求固定按 B = nslots 选（可复现，代价是单用户
  也按满并发选 γ，实测慢约 11%）。默认成本常数按模型几何区分（`d=2048` 35B 默认
  `A=26, SEQ=1.2, ROW=1.55, DRAFT=2.0`；`d=2560` 80B 默认 `A=40, SEQ=2, ROW=5, DRAFT=3`）。
  `QWENOX_OCC_SAMPLE=auto|fixed|live|off`，`QWENOX_OCC=0` 退回旧的行预算截断，
  `QWENOX_OCC_FORCE=G` 把 γ 钉在 G（校准 / 对拍用），成本常数
  `QWENOX_OCC_A/_SEQ/_ROW/_DRAFT/_DRAFT1/_HYST`。

## prefill：分段轮转（平分）

各槽独立复用层进度事件，每个分块只查询本槽当前分块已记录的事件。层间让出和
排队不计入[预填充停滞计时](CRASHDIAG.md#预填充停滞)。客户端取消后，
在途分块等待末层和结果读回完成再回收槽位。超时退出会中断所有槽位，不能自动重放请求。

- **分段**：`PARALLEL>1` 时 prompt 分段 = `min(CONC_PREFILL_CHUNK, 单路分段)`，
  只缩不放（默认 8192；引擎变量 `QWENOX_CONC_PREFILL_CHUNK`，启动时一次定死，
  只有一个请求也按它分段；0 = 用单路分段）。`PREFILL_CHUNK` 管工作区显存和
  单条 PP（0 = 启动器默认：Linux 16384 / Windows 8192；引擎裸跑 Linux 默认
  32768）。分段越小，长 prompt prefill 期间别的会话卡得越短（32K prompt 实测
  最长卡顿 16384 时 830 ms、8192 时 624 ms），代价是该 prompt 首 token 约晚 8%。
- **让出点**：spec 轮开头、prefill 分段边界、串行 decode 每个 token。GPU 由
  FIFO 票据锁（Turnstile）持有，有人在排队就在让出点交出。
- **层间借出（D1b）**：长 prompt 分段逐层入队期间，若有 decode 小轮次（light，
  下一轮 GPU 工作 ≤ 48 行）在等，层间每累计 ≥ 300 ms GPU-busy 出让一次，借给
  它们各一轮（borrower 跑在独立的小工作区上，借出期间同时隔离跨层流水状态如
  HC inject 部分和、BF16 延迟写回标志 `yb_bf16_` 与融合写回标记，互不干扰）。量子 =
  `QWENOX_CONC_PREFILL_QUANTUM_MS`（默认 300），借用行上限 =
  `QWENOX_CONC_RMAX`（默认 48），`QWENOX_CONC_PREFILL=0` 整体关闭。
- **多条长 prompt（SRPT）**：默认只在两种情况下把 GPU 让给别的 prompt：
  - 有 decode/verify 小轮次在等（上面的层间借出）；
  - 有另一条**剩余更少**的 prompt 在等（分段边界让出，`QWENOX_PREFILL_SRPT`）。
    剩余一样多时先来的先跑完——两条同长的 64K prompt 是一条跑完再跑另一条：
    总耗时约等于两条单跑之和，先到的那条首 token 约提前一半。短 prompt 插进
    长 prompt 时最多等一个分段。
  - 回退开关：`QWENOX_CONC_LEND_LIGHT_ONLY=0` 恢复"有人排队就层间出让"，
    `QWENOX_PREFILL_SRPT=0` 恢复逐段轮流。
  - 这也是"prefill 吞吐平分"的准确含义：不是同一时刻各算一半，而是各自满速、
    分时轮转，k 条同时在跑时每条的平均吞吐约为单路的 1/k。

## KV：页池、保存与复用

### 共享页池

所有槽位从同一个 KV 页池（256 token 一页）按需取页，类似 llama.cpp 的 unified
KV。池大小 = `max(KV_POOL_TOKENS, MAX_CONTEXT)`（向上取整到页），例如 1M 池
可以是 4 条 256K，也可以是 1 条 512K 加 3 条短的。每条序列的逻辑页表
`kv_lpages = ceil(MAX_CONTEXT / 256)`，未映射的逻辑页指向 guard 页。写一条仍被
检查点钉住的页时先复制（kv_cow）。MTP 层的 KV 也是池里的一层（B0）。

### 槽位分配与 KV 复用

请求认领槽位时（`pick_slot`，均为空闲槽位中）按优先级选：

1. `hist` 是本 prompt **严格前缀**的槽（最长者优先）→ 直接续跑，免 prefill；
2. 空槽；
3. 连接已断开的槽（owner = 0），最久未用优先；
4. 与 prompt 公共前缀 ≥ 256 token 且覆盖其 live token ≥ 75% 的槽（同一对话
   尾部分叉的旧槽，比如删掉 think 段或重渲染 tool call——复用自己的旧槽而不是
   挤掉别人的会话）；
5. 最久未用的槽。

KV 复用的语义：`hist` 记录该槽实际 ingest 过的 token，只有它是新 prompt 的严格
前缀（且后面还有新 token）才续跑；其它情况走 RAM 检查点、再 SSD 快照、最后全量
重算。`pick_slot` 在比较 `hist` 时同时校验共享图像的网格与单图 patch hash，使同
分辨率不同图片能命中各自对应的槽位而不互相错选。M-RoPE 前缀复用按前缀内包含的
前 `k` 张图（网格与累积 patch hash）校验，覆盖 live 槽、`rckpt` 与 `kvsnap` 三
级：后续轮次保留既有图片并追加新图时仍可复用前序图像的 KV 并跳过对应 ViT 前向；
纯文本前缀仍是文本 KV、文本与视觉请求共享。

### 缓存三级：live 槽 → rckpt（RAM）→ kvsnap（SSD）

- **live 槽**：上面的严格前缀续跑，零成本。
- **rckpt（RAM 检查点，Radix 树）**：在全对话的消息边界与末尾切点（API 的
  `SNAPS`，包含图像之后的消息边界及最后一个 `<|vision_end|>` 之后的位置）、
  prompt 末尾、回合结束、以及 decode 中的 `CKPT` 暂停 token（`<tool_call>` /
  `</think>`，用于下一轮 token 缓存 splice）处保存。Radix 树边键对图像/视频占位
  段附加网格与单图 patch hash 的 62 位标识，同分辨率不同图片会自动分叉到独立子树
  而互不覆盖，检查点仅绑定该前缀内前 `k` 张图的视觉元数据。内容：GDN 循环状态
  `d_S` + conv + PLE ring + indexer raw 的主机 pinned 副本（约 118 MB/个），并
  **钉住**其前缀的 KV 页（refcount，分页模式）。在 MTP lockstep 时保存的
  checkpoint 还含 MTP 流状态（`d_R`/`d_miraw`/`mtp_pos`），恢复后投机继续可用。
  个数上限 `RCKPT_MAX`（`QWENOX_RCKPT_MAX`，conf 默认 8；未设时默认 16，并按
  `min(64, max(16, max(槽数, 池容纳条数)×8))` 自动放大）；最短保存长度 512
  （`QWENOX_RCKPT_MIN`）。GDN 状态池满时按优先级淘汰：先冗余链中中间态，再
  冷叶子/非分支节点，最后保护级（分支节点、system prompt/fork 保护点、命中 ≥ 2
  次的节点）。KV 页池压力时从最叶子端的可恢复节点按 LRU 淘汰（保护共享分支
  祖先）。
- **kvsnap（SSD 快照，默认关）**：内容寻址的页（页 key = 全前缀哈希链，视觉请
  求按前缀内图像数量 `k=0..K` 分别计算种子，共享前 `k` 张图的对话共享页与检查
  点）+ checkpoint（存 GDN 状态、尾页 token 等）。两级 LRU（probation / hot），
  容量 `KVSNAP_MAX_GB`，最短 4096 token。SSD checkpoint 比 RAM checkpoint 长很多
  时按"恢复耗时 vs 补 prefill 耗时"自动选 SSD（`prefer_over_ram`，
  `QWENOX_KVSNAP_OVER_RAM=0` 则 RAM 恒优先）。
- **fork checkpoint**（`QWENOX_FORK_CKPT`，默认开）：纯文本与视觉 prompt 均适用；
  当 prompt 与更早序列共享前缀但在该处没有 checkpoint 时，本次 prefill 在分叉点
  （对齐到 64，距起点 ≥ 512 token 才值得）多存一个检查点，之后在同一处 fork 的序
  列都能从那里续跑。分叉切点不会落进图像占位段内部：整图命中时吸附到
  `<|vision_end|>` 之后，部分重叠时回退到 `<|vision_start|>` 之前。
- **独立视觉编码与预处理缓存（跨前缀/跨槽共享，主机 RAM，0 显存占用）**：
  - **引擎 ViT embedding LRU 缓存**（`QWENOX_VIT_CACHE_MB`，默认 256 MiB，`0` 关闭）：
    按 `(grid, 128 位 patch 摘要, float 数)` 索引已投影的 BF16 图像 embedding，在所有槽位
    间共享。即使图片前的文本或 system prompt 变化导致 LLM KV 前缀未命中，同一张图仍直接
    从主机内存 H2D 拷贝 embedding，跳过 ViT 前向且输出与重算逐位一致。
  - **API 图像预处理 LRU 缓存**（`QWENOX_API_IMG_CACHE_MB`，默认 256 MiB，`0` 关闭）：
    在 `prepare_messages` 中按 `(图片 URL 128 位摘要, 长度, 归一化配置位模式)` 缓存解码、
    缩放与 patchify 后的帧，避免多轮或重复图片请求反复执行 CPU 图像解码与双三次缩放。

### 池不够时

准入阶段先按"prompt + min(max_tokens, `QWENOX_KV_RESERVE_DECODE`（默认 4096）)"
向上取整到页做**预留**，与其它运行中请求的预留比对，放不下就直接拒
（`rejected at admission`，API 400——此时还没出 token）。

运行中池干涸时按顺序：

1. 淘汰 rckpt 检查点（最叶子端、LRU）释放它钉住的页；
2. 丢空闲槽位的 KV（最久未用优先，日志 `[kvpage] pool dry: dropped idle slot`）；
3. **中断比申请者更晚来的请求**（在其下一次拿 GPU 时失败，日志
   `aborting the later request`）；如果申请者自己就是最后来的，它自己失败
   （KvOverflow）。先来的请求永远不会为后来的请求牺牲。

API 表现：被中断的请求如果已经流出 token → 503（"the engine aborted this
request: concurrent requests filled the shared context..."）；还没出 token → 400
（并发时提示 shared context 可能正好满，可稍后重试）。池恢复后同样的请求单独
重试即可成功。

### 视觉请求的准入

带图片的请求在认领槽位前，按最大图片 patch 数、累计图像 embedding、共享 ViT
和候选槽位已有的高水位计算新增分配峰值，并保留 512 MiB 安全余量。余量不足且
还有其他活动请求时，请求保留 FIFO 位置但释放 GPU turn，等余量恢复后自动继续；
排队中可取消。已无其他活动请求仍不足时，只拒绝当前图片请求。ViT 或图像
embedding 分配中途失败也会清理部分分配、返回请求级错误，不再终止整个引擎。
注意 ViT 工作区和每槽位 embedding 都是高水位常驻，排队不会把它们缩回去；
持续不足仍需降低 KV 池、上下文或图片规格。

## 确定性

- **对拍范围**：合批 draft/verify 与逐槽串行路径的自测检查逐位一致。整模生成还需
  在固定输入下交换请求到达顺序，分别对比单路和并发的输出 token。
- **会合 verify 的行窗口备份**（`QWENOX_VR_RESTORE`，默认开）：多条序列的 MTP
  verify 合成一批跑完后 GPU 会先交出去，各序列再依次回来提交/回滚，期间别的
  请求（prefill、ngram verify、单段 verify）可能已经改写了共享缓冲里它们那几行。
  引擎在交出后采用懒保存/懒恢复：稳态并发 decode 下若共享行窗口未被其他请求
  覆盖，成员回来时直接复用（0 次 D2D 拷贝）；仅在有 prefill、下一批 verify 或
  层间借用切换即将覆写共享缓冲前才对尚未消费的槽位做按槽备份，并在该成员回来时
  拷回（每槽预留 9 行 ≈ 50 MB）。`=0` 关掉后并发输出会与单跑分叉。槽位切换默认
  依赖单流 `g_str` 顺序保证串行可见性（`QWENOX_BIND_SYNC=1` 可恢复每槽
  `hipDeviceSynchronize()` 供诊断）。
- **投机验证的行不变性**（`QWENOX_SPEC_ROW_INVARIANT`，默认开）：投机验证与拒绝
  后的前缀重放固定使用逐行等价的 `q8_128`（`QWENOX_INDEX_Q8=0` 时为 FP32）indexer 评分，并禁用该路径上的提前 BF16
  gate、MoE LUT 和 QSA union，减少动态 γ 或并发调度对 greedy / fixed-seed 输出的影响。
  `=0` 恢复快速路径和更高吞吐，但近似平局处可能重新出现输出分叉；普通 prefill
  不受此开关影响。
- **MoE down 投影去原子化**：Q4CP 单 token decode 与小批量 verify 使用
  `k_q4cp_gemv_gd_topk_h16<10>`，在寄存器中按专家顺序归约部分和。
  `QWENOX_MOE_DOWN_ATOMIC=1` 使用受 wave 调度顺序影响的原子累加。
- **GGUF 的限制**：`QWENOX_OCC_FORCE=4` 固定投机步数，不能保证并发 greedy 输出
  逐位一致。在 Linux 6.18.20、TheRock 10.1.0、`gfx1151`、Qwen3.8 Flash Next
  UD-Q4_K_XL、BF16 PLE、分页 BF16 KV、4 槽、MTP 下，交换 1024 和 320 token
  请求的到达顺序，320 token 请求可能生成不同序列。关闭或启用
  [稠密权重缓存](BENCHMARK.md#稠密权重的-bf16-缓存)均需检查此边界。
  诊断时可在固定 γ 的同时设置 `QWENOX_NO_VR=1 QWENOX_NO_DR=1 QWENOX_CONC_PREFILL=0`，
  隔离跨槽合批和层间借出。该组合会改变调度和吞吐，仅用于对拍。

日志关键字：`[kvpage] pool dry: dropped idle slot`、`aborting the later
request`、`serve: req N failed:`、`[radix] hit:` / `[radix] evict_state` /
`[kvpage] radix evicted leaf`、`[conc] prefill lends GPU`、`fork:`、`[vr] batches=`
（会合统计：multi/solo/timeouts/fallbacks 与每批段数直方图）。

## 观测：每条请求的并发数

API 的请求统计（reqstat，`data/reqstat.bin`，格式见 `src/api/reqstat.h` 头注释）
为每条生成请求记录三个并发数：`conc_start` / `conc_peak` / `conc_end` —— 该请求
生成开始、生成期间峰值、记录时刻的在途生成数，均含请求自身。`1/1/1` 表示全程单路；
`conc_peak > 1` 表示生成期间与其他请求并发。排队等槽的时间不在统计窗口内，与
prefill/decode/TTFT 的计时口径一致。字段写入前产生的旧记录没有并发数据
（JSON 中为 `null`）。

查看入口：

- 控制台「请求」页与 dashboard 最近请求表的「并发」列（三者相同只显示一个数，
  不同则显示 `开始→峰值→结束`）。
- `/reqstat/tail` 与 `/reqstat/page` 的 JSON 字段 `conc_start` / `conc_peak` /
  `conc_end`。
- `tools/reqstat_dump.py`（纯标准库，直接读统计文件，无需服务在线）：
  `python3 tools/reqstat_dump.py tail 20 [--dir data]` 逐条显示 `conc=开始/峰值/结束`；
  `python3 tools/reqstat_dump.py summary [--from YYYY-MM-DD] [--to YYYY-MM-DD]`
  汇总峰值并发 >1 的请求占比与最高并发路数。
- API  stderr 的 `REQ <id> end ...` 行带 `conc=<峰值>`。

## 观测：KV 页池与槽位实时占用

引擎维护一份独立的轻量 KV 页池快照（`src/kvstat.h`），在页表分配、写时复制、检查点钉住/释放、槽位准入/离开时同步更新，并随 prefill/decode 50 ms 节拍刷新活跃槽位实时上下文 token 数；查询只读该快照，不抢 GPU 锁、不阻塞推理。

- **引擎控制命令**：`KVSTAT`（走控制连接，返回 `KV <json>`）。
- **API 端点**：`GET /kv`（`Cache-Control: no-store`），返回全局与逐槽 JSON 快照：
  - 全局：`paged`、`page_tokens`（256）、`pool_pages`/`pool_tokens`、`used_pages`/`used_tokens`、`free_pages`/`free_tokens`、`shared_pages`（`ref > 1` 共享页数）、`reserved_pages`（活跃槽位准入预留总页数）、`cow_count`、`kv_type`、`mtp_kv_type`、`rckpt`（`enabled`/`states`/`cap`/`nodes`/`pinned_pages`）。
  - 互斥物理页拆解（满足 `active_pages + idle_slot_pages + rckpt_only_pages == used_pages`）：
    - `active_pages`：至少被 1 个活跃槽位映射的物理页；
    - `idle_slot_pages`：未被活跃槽位映射、但仍被空闲热槽缓存的物理页；
    - `rckpt_only_pages`：未被任何槽位映射、仅被 RAM 检查点钉住的物理页。
  - 逐槽 `slots[]`：`slot`、`busy`、`stage`（`prefill`/`decode`/`busy`/`cached`/`empty`）、`req`、`tokens`（实时上下文长度）、`prompt_tokens`、`mapped_pages`/`mapped_tokens`、`shared_pages`/`exclusive_pages`、`reserved_pages`、`max_tokens`、`mtp_live`。
- **控制台界面**：网页控制台「总览」页内置「KV 池」卡片，每 2 秒轮询 `/kv`，以分段进度条展示活跃会话、空闲热槽、仅检查点与空闲容量，并按槽位列出每路上下文长度、池占用、共享/独占页数与预留状态。

## 验证

吞吐行为用 `tools/bench/conc_bench.py`（OpenAI 接口，1/2/4/8 并发档，报聚合 tok/s、
服务端 decode tok/s、接受率、TTFT；注意 8 并发需要引擎以 `PARALLEL=8` 启动）：

    python tools/bench/conc_bench.py --levels 1,2,4 --rpw 2

KV 准入、KV 池快照统计与视觉显存恢复测试不需要主模型：`python tools/kv/kv_admission_test.py`
覆盖分配前排队、恢复、取消、持续不足以及分页物理页归属拆解与 JSON 序列化；`python tools/vision_oom_test.py --engine
build/qwenox-engine-win.exe` 用真实视觉塔逐一注入 ViT 分配失败，检查正常基线
与请求级错误。测试注入变量 `QWENOX_VISION_OOM_AT=1..16`（工作区第 N 次分配）和
`QWENOX_VISION_EMBED_OOM=1`（图像 embedding）默认关闭，且每进程最多触发一次；
`QWENOX_VISION_TEST_LOW_ONCE=1` 只让第一次 admission 显存检查失败，用于验证排队
后按真实余量自动恢复。
