# KV 缓存精度

引擎在启动时分别选定**主模型本体**与 **MTP 草稿头**的 K/V 缓存存储精度，两者相互独立：

- **主模型本体（`KV_TYPE` / `QWENOX_KV_TYPE`）**：`bf16`（引擎默认）、`fp16`、`q8` 或 `nvfp4`（4-bit E2M1，实验性）。
  - 在 `service.conf` 里设 `KV_TYPE=<精度>`，或在网页启动器、Windows 设置面板、终端设置里选择，然后重启引擎。
  - 直接运行引擎时设 `QWENOX_KV_TYPE=bf16|fp16|q8|nvfp4`（也接受 `f16`/`fp32`/`q8_0`/`fp4` 写法）。
- **MTP 草稿头（`MTP_KV_TYPE` / `QWENOX_MTP_KV_TYPE`）**：默认 `bf16`，不随本体 `KV_TYPE` 变化。
  - 仅 1 层 QSA（不分配转置 V 孪生；1M 页池下 `bf16`/`fp16` 约 `2.00 GiB`、`q8` 约 `1.01 GiB`），便于在本体使用 `nvfp4`/`q8` 省显存时保持 MTP 草稿质量。
  - 在 `service.conf` 里设 `MTP_KV_TYPE=bf16|fp16|q8`，或在网页启动器「推理选项」的 MTP 开关旁及终端设置中选择（关闭 MTP 时不生效）。
  - 直接运行引擎时设 `QWENOX_MTP_KV_TYPE`（同样接受 `bf16`/`fp16`/`f16`/`fp32`/`f32`/`q8`/`q8_0`/`nvfp4`/`fp4`）。

## 通用语义

- MTP 批量补录提示或已接受的前缀时，索引选择完成后仍需按草稿层的精度写入 K 和 V。仅补录缓存时可跳过查询和注意力输出。验证方法见 [MTP 离线自检](MTP.md#离线复现与自检)。
- K、V 行在写入时从 FP32 按 round-to-nearest-even 直接舍入；decode 在
  split attention 内核里把它们展开回 FP32。
- 分页、乱序物理页、共享前缀写时复制、动态图基址、独立 MTP 层与 SSD 快照
  载荷都保留各自原始编码字节（主模型与 MTP 共享同一份物理页表 `ptab`，但各自按独立格式分配存储）。
  快照格式标签与 schema 指纹隔离各编码（BF16 标签 2、FP32 标签 4、Q8 标签 8、FP16 标签 16、NVFP4 标签 32）：
  行大小相同不构成复用授权，不同编码的主干快照不能互相恢复；检查点头另记录 `mtp_kvb`（旧快照为 0 时等同主干 `kvb`），
  主干格式一致而仅 MTP KV 格式变化时，主干前缀仍可完整命中恢复、仅跳过旧 MTP 层缓存。
- 稀疏 indexer 与 GDN 状态保持各自的存储精度，与 KV 选择无关。indexer 默认采用
  `q8_128` 8-bit 量化（按 128 维块对称 INT8 + 每块 1 个 FP32 scale，`132 B/block`）：
  decode 使用 8-lane `uint4` + `sudot4` 评分，长序列可按 16 块组最大值（`tmax16`）精确剪枝。
  单路大批次 prefill 用 `iu8` WMMA 分块评分。预算 2048 使用 FP16 分数和 `k_index_select_tmax` 选择 512 块。
  预算 4096 保留 FP32 分数，按有效块数使用基数选择或两趟选择取 1024 块，同分优先小块号。
  两档都保留未满 4 个 token 的尾部，首个稀疏位置分别为 2051 和 4099（从零起算）。
  verify 与小批量回退使用 `k_index_scores_vg_q8`。SSD 快照按检索预算隔离，并通过
  `has_ik=2` 字段与 FP32/FP16 indexer 快照（`has_ik=1`）严格隔离，不可互读。
  设 `QWENOX_INDEX_Q8=0` 可回退至 FP32/FP16 indexer（其 FP16 WMMA 与快速选择阶段
  仍可分别由 `QWENOX_INDEX_F16=0`、`QWENOX_INDEX_FAST=0` 关闭）。
- BF16 与 FP16 分配全上下文的转置 V 缓存（BTV），默认开启 WMMA 稀疏 prefill。
  4096 档默认逐 query 计算，设 `QWENOX_QSA_UNION=1` 允许改变浮点归约顺序并使用以下并集和分区规则。2048 档默认使用这些规则。
  开启并集后，`QWENOX_QSA_ZONE=0` 在各长度保留并集路径，`2` 对符合条件的批次强制走分区路径（至少 64 个稀疏 query、两个 KV 头、每个 KV 头对应 8 或 12 个 query 头、工作区可用且非验证快照）。SSD 快照指纹不区分分区宽度与阈值，使用快照时应固定该设置。
  单层 KV 在单个 32 MiB MALL 分区以内（默认 `<= 32K` token）时走 query 块并集
  （默认 4-query 并集，预算 2048 且 `hq/hkv == 8` 可由 `QWENOX_QSA_UNION8` 控制 8-query
  并集）；超过 32K 上下文（`nb_max > 8192` 块）时默认走
  `QWENOX_QSA_ZONE`（默认 `b_zone = 4096` 块 = 16 MiB/KV 头，为 Q 与输出留出一半 MALL 空间）按 KV 分区逐趟归并并在 FP32 输出缓冲区上按 online softmax 原地合成；其中预算 4096 走单 query 分区，预算 2048 且 `hq/hkv == 8` 默认启用每块双 query 分区并集核 `k_qsa_wmma_zone_u2`（约 9 KiB LDS，填满 16 行 WMMA 并在片上合并两路有序块表，设 `QWENOX_QSA_ZONE_U2=0` 可回退至单 query `k_qsa_wmma_zone`）
  （保持各趟 KV 分区常驻 MALL；`QWENOX_QSA_WMMA=0`、`QWENOX_QSA_UNION=0`、`QWENOX_QSA_UNION8=0`、
  `QWENOX_QSA_ZONE=0` 可分别关闭对应路径，`QWENOX_QSA_ZONE>=512` 指定分区块宽）。
  在 `q_proj` 输出为 BF16 时，非分区与分区（末趟）路径均将输出 sigmoid 门控与 BF16 转换直接融合进 WMMA 注意力尾声（`QWENOX_QSA_GATE_FUSE=0` 可关闭并回退到独立门控核）。
  Q8 与 NVFP4 均不常驻全上下文转置孪生，普通大块 prefill 按单层工作区展开为 BF16 K 与转置 V 并复用同一路径。
- 262144 池化 token、12 个主干层加 MTP（不含 guard 页与 indexer）的
  缓存数组体积：BF16 或 FP16 + 转置 V ≈ 9.50 GiB；纯行主序 ≈ 6.50 GiB；
  Q8 行主序 ≈ 3.45 GiB；NVFP4 行主序 ≈ 2.03 GiB（Q8 / NVFP4 另需单层展开工作区约 0.50 GiB）。
  （10 层主干 + 1 层 MTP 的 Qwen4-35B-A3B 在 262144 池化 token 下：Q8 ≈ 2.97 GiB，NVFP4 ≈ 1.75 GiB。）
  这些是缓存体积，不是引擎总内存或性能的估计。

## BF16（默认）

每个 512 元素的 K 或 V 行占 1024 字节。默认的稀疏 prefill 与 verify
路径对 QK 和 PV 使用原生 BF16 WMMA，FP32 累加与 softmax；转置 V 孪生
（BTV）供给 WMMA 的 V gather。WMMA 稀疏路径常开；标量回退
`QWENOX_QSA_LOOP` 与 `QWENOX_QSA_DENSE` 仍可用。

## FP16

K、V 按 IEEE binary16 存储。FP16 比 BF16 尾数更细、范围更窄（最大有限
值 65504），不是任意 FP32 值的无损编码。行大小 1024 字节，与 BF16 相同。

稠密与稀疏 prefill/verify 对 QK 和 PV 使用原生 FP16 WMMA，FP32 累加与
softmax。Q 与 softmax 概率为 WMMA 舍入到 FP16。没有 WMMA 时，attention
对展开后的 FP16 值按 FP32 运算。标量回退 `QWENOX_QSA_LOOP` 也支持 FP16。

## Q8（实验性）

K、V 按 32 个连续维度一组的对称 INT8 存储，每组一个独立 FP16 scale。
一组占 34 字节；一个 512 元素行占 544 字节而非 1024。scale 不跨 token
共享，因此追加和投机回滚不会对已接受的历史重新量化。

普通大块 prefill（默认 `P >= 256`，`QWENOX_Q8_PREFILL_MIN` 可调）按层将历史
K/V 展开至单层 BF16 K 与转置 V 工作区执行 WMMA 与块并集注意力；小块与
verify 在行主序 WMMA attention 内部把片段展开到 BF16；decode 在 split
attention 内核里把值展开到 FP32。

## NVFP4（实验性）

K、V 按 16 个连续维度一组存储为标准 E2M1 非均匀浮点码本
`{0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}`（严格 IEEE ties-to-even 舍入），
每组带一个独立 FP16 block scale（`amax / 6.0`，夹在 `[0x1p-24, 65504]`）。
每组占 10 字节（2B scale + 8B 打包半字节）；一个 512 元素行占 320 字节（64B 对齐），
不跨 token 共享 scale，追加与投机回滚不重算历史。

普通大块 prefill（默认 `P >= 256`，共享 `QWENOX_Q8_PREFILL_MIN`）经
`k_nvfp4_prefill_expand` 按层展开至单层 BF16 K 与转置 V 工作区复用 WMMA、
块并集与 `QWENOX_QSA_ZONE` 分区路径；小块与 verify 在行主序 WMMA attention 内通过
`qw_ld16(KvNvfp4View)` 无 LUT 解码展开至 BF16（`16` 维恰好为 1 个完整 `KvNvfp4Block`）；
decode 通过 `k_qsa_prep_p1<4>` 融合写入并在 split attention 内核中零 LUT 解码至 FP32。
SSD 快照标签为 `32`（320 B/行）并带独立 schema 指纹，与 BF16/FP16/Q8/FP32 快照严格隔离。

## 测试

`bash build_win.sh test`（Linux 上 `bash build.sh test`）包含按精度
的回归：IEEE 编码与 RNE ties-to-even、CPU 量化参照、标量/批量一致性、
未触碰行、反转页与页缝、captured-store 重放、对显式展开 FP32 缓存的
稠密/稀疏 decode、原生 WMMA 对 CPU attention 参照、分页/连续一致性、
verify 未来行掩码（含投毒 NaN）。这些检查实现正确性，不检查模型质量。

Linux 主机快照测试检查两种 16 位格式的保存、重启索引与恢复，并验证两档 QSA 预算和 4096 档的两种注意力模式之间指纹不同。需要 Bash、g++、ASan 和 UBSan，无需模型或 GPU。目录参数必须是专用临时路径，脚本会清空该目录和同名 `.index` 目录。两条命令都应退出 0 并打印 `KVSNAP HOST TEST: PASS`。结束后清理本次产生的测试目录、对应 `.index` 及 `/tmp/kvsnap-host-build` 内的本次编译与日志文件。

```bash
bash tools/kv/kvsnap_host/run.sh . /tmp/kvsnap-bf16-test bf16
bash tools/kv/kvsnap_host/run.sh . /tmp/kvsnap-fp16-test fp16
```

## 验证状态

FP16/BF16 在目标机 gfx1151，2026-11-18：完整内核套件通过（13 项 FP16 +
14 项 Q8 检查），真实模型 HGN v2 + ngram + MTP 的快照保存/重启/恢复在
两种精度下均通过 2051/8192/32768 token，跨精度快照拒绝与标签防御行为
正确（驱动：`tools/kv/kv16_e2e.py` 与 `tools/mtp/kv16_mtp_guard.py`）。

同日的 Q8 功能验证通过了引擎/API 构建、内核套件（全部十项 Q8 检查）、
跨第一个稀疏边界的真实模型生成（连续与乱序分页 KV）、带回滚的 MTP
捕获 verify 图、双并发请求，以及 SSD 保存/重启/恢复且延续 token 一致
（含 MTP 状态与部分页 COW）。

这些检查确立了所测配置下的实现与快照正确性，不要求各精度生成相同的
token。KLD/困惑度、32K 以上上下文、更广并发与性能调优是在更改 BF16
默认值之前需要另行评估的项目；Q8 尤其是功能实现完成、质量评估待做的
状态。模型权重不受影响。

`q8_128` 稀疏 indexer 在目标机 gfx1151（TheRock 10.1 / HIP 7.16，Qwen4-35B-A3B HGN ht4 + ngram + MTP Q8_0），2026-12-08：

- 内核回归：`index_q8_quant_gather` 与 4 组 `index_q8_wmma32_tmax`（含 `nb=16384` 与全平局用例）全部通过（`qbad=0`、`kbad=0`、`p1bad=0`、`selbad=0`、`exact=1`）。
- 精度与确定性：8K 稀疏 KLD（`kld-ctx 8192`，4 chunk，16,380 稀疏位，相对 FP32 indexer 参照）`mean_kld=0.048827`、`p999_kld=5.3903`、`ppl_q=7.1421`（FP16 indexer 对照 `mean_kld=0.047638`、`p999_kld=6.2868`、`ppl_q=7.1895`）；40K（`QWENOX_KV_PAGED=1`、`QWENOX_QSA_ZONE=1`）3 组不同偏移下 AR 与 MTP-4 greedy 输出逐 token 一致；5120-token SSD `kvsnap` 保存/冷重启/恢复（含 MTP）与 RAM 续写 24/24 token 逐位一致，且 `QWENOX_INDEX_Q8=0` 正确拒绝 `has_ik=2` 快照。
- 长上下文性能与功耗（`tools/power/power_guard.py --abort-on-violation`）：131K MTP-4（分页 BF16 KV）decode `71.1 tok/s`（FP16 indexer 对照 `66.3 tok/s`，+7.2%），PPT `avg=107.5 W / max=112.1 W`（仅作诊断），indexer 显存 `0.046 GiB`；262K AR（分页 Q8 KV）decode `68.6 tok/s`（FP16 indexer 对照 `62.3 tok/s`，+10.1%），PPT `max=115.1 W`（仅作诊断），indexer 显存 `0.090 GiB`。

`nvfp4` KV 在目标机 gfx1151（TheRock 10.1 / HIP 7.16，Qwen4-35B-A3B HGN ht4 + ngram + MTP Q8_0），2026-12-08：

- 内核回归：`tools/kv/kv_nvfp4_test.inc` 全部 16 项回归（E2M1 RNE 编解码中点、分页 CPU 对拍、batch vs step、`k_qsa_prep_p1<4>` vs `k_store_kv_nvfp4`、`k_nvfp4_prefill_expand` + union/ragged 参照、稠密/稀疏 decode 与 WMMA、NaN scale 未来行掩码）全部通过（误差 `0` 或 `3.7e-9`）。
- 精度、确定性与快照：8K 稀疏 KLD（`kld-ctx 8192`，4 chunk = 16,380 稀疏位，相对 BF16 KV 参照）`mean_kld=0.0962`、`median_kld=0.0053`、`same_top=91.70%`、`ppl_q=7.2049`（BF16 参照 `7.1178`，Q8 对照 `mean_kld=0.0501`、`ppl_q=7.1516`）；8K `AR(pg=1) == AR(pg=2 乱序) == MTP-4(pg=2)` 及 40K（`QWENOX_QSA_ZONE=1`）`AR == MTP-4` 均 32/32 token 逐位一致；5120-token SSD `kvsnap`（`kvb=32`，含 MTP，落盘 `99 MB`）冷重启 `0.03 s` 恢复与 RAM 续写 24/24 token 一致，且 `q8` 模式正确拒绝 `kvb=32` 快照。
- 长上下文性能与功耗（`tools/power/power_guard.py --abort-on-violation`，`QWENOX_KV_PAGED=1`、`QWENOX_QSA_ZONE=1`）：131K MTP-4 K+V 显存 `0.888 GiB`（+`0.258 GiB` 展开区，Q8 为 `1.509 GiB`），prefill `3183.4 → 3012.2 tok/s`，decode `68.8 tok/s`（BF16 `70.5` / Q8 `70.4 tok/s`），PPT `avg=109.8 W / max=116.0 W`（仅作诊断）；262K MTP-4 K+V 显存 `1.747 GiB`（+`0.508 GiB` 展开区），chunk 8 prefill `2793.2 tok/s`，decode `67.6 tok/s`，PPT `max=116.0 W`（仅作诊断）。
