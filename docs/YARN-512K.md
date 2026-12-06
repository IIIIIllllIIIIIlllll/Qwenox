# YaRN 512K

本文档描述 Qwen3.8-Flash-Next 的可配置 YaRN RoPE，目标是把原生
262144 token 上下文扩展到 524288 token。

## 实机验证报告（2026-09-30）

实机报告见 `YARN-512K-RESULTS.md`（Radeon 8060S / gfx1151，122 GB
UMA，HIP 7.14.60850）。引擎/API 构建与内核测试通过。在 524288 token
配置、BF16 分页 KV + WMMA + BTV、单序列下：

- 34794 到 500191 token 的六档 prompt 完成了 prefill 与 decode。
- 331K、441K、500K 的 needle 探针各自 3/3 命中全部 codeword。
- 最长请求墙钟 418.8 s（含 decode），不是纯 prefill 计时。
- 报告峰值 device 显存 45.8 GiB、进程 RSS 76.6 GB，无 arena 回退、
  OOM 或非法访问。这些 UMA 测量值不能当作独立分配相加。
- 同配置 SSD 恢复命中 500184/500191 个 prompt token；factor 1 正确地
  未命中这些快照。
- 2048 token 回归样本 factor-1 的 mean KLD 舍入为零、p999 KLD
  0.000049、same-top 100%。这支持该样本上的数值一致性，不构成
  logits 逐位相等的证明。
- factor 2 改变了短上下文分布（mean KLD 0.023384，same-top
  93.529%）；原生 factor 1 仍是默认值。

补充测试还覆盖了 524288 的精确上下文边界：满额与超限请求被干净拒绝，
524287 token 的 prompt 被精确裁剪到可用输出预算。352K token 的 PPL
探针相对浅位对照仅有 +0.4% 的尾部 PPL 退化，无 NaN/Inf、无尖峰。
进一步的 PARALLEL=2 测试（关快照）覆盖了两条约 24K 的 prompt，以及
两条约 311K prompt 的池超订。加入准入门禁后，超订的后发请求在 0.3 s
内被拒，而不是白跑约 404 s 的 prefill；先发请求 241 s 完成，此前为
444 s。并发小 prompt 的输出文本保持一致，needle 3/3。这并不证明两条
完整的 512K 序列能同时放进默认共享池。Windows 与 YaRN M-RoPE 一致性
仍是单独的部署模式检查项。报告的 `/cache` 超时是 CSTAT 协议的既有
问题，与本次改动无关。

早期硬件结果早于下文所述的准入门禁同步/记账修复。报告的 §15 覆盖了
修复版：Linux 引擎/API 重编、内核测试、g++ 主机回归与主机
ThreadSanitizer 全部通过。五组硬件复测也在 BF16 分页 KV + WMMA +
BTV 下通过，包括 PARALLEL=2 满池边界、非前缀槽位复用、RAM 检查点
COW/淘汰、SSD 恢复和 decode 溢出/取消套件。验收结论适用于所测的
Linux 配置，不代表所有平台或内核组合。

## 与 main 的集成（2026-09-30）

合并把特性提交 `cb4950f` 与 main 的 `f64bdb4` 合在一起，保留了 API
断连取消（`f9cae14`）、可配置的回环默认引擎绑定（`52e0aad`）和
Windows PLE 预取（`f64bdb4`）。四个重叠的头文件/启动/配置段落按
叠加方式解决，没有整段替换任何一方。

合并后的检查在 Windows 主机上通过：KV 准入回归、PLE 预取主机回归、
引擎地址/socket 与启动器 dry-run 回归、API 重编加单/双槽断连套件、
YaRN 公式 factor 1/2，以及原生/YaRN 的 API 健康元数据与假引擎 INFO
匹配。假引擎的默认 INFO 广播 256K；API 正确地把引擎 INFO 当作权威，
而不是盲信 --context。

本机没有 HIP 工具链，合并后的 GPU 引擎未在此重编或运行。§15 的硬件
结果覆盖的是合并前的特性实现。部署合并提交前，请在 gfx1151 主机上
重编并跑一轮原生和 factor-2 的短烟测。

## 推荐配置

Linux HGN 服务上用 YaRN factor 2 跑 512K：

```bash
MAX_CONTEXT=524288 \
ROPE_FACTOR=2 \
ROPE_ORIGINAL_CTX=262144 \
ROPE_BETA_FAST=32 \
ROPE_BETA_SLOW=1 \
PARALLEL=1 \
KV_POOL_TOKENS=0 \
bash start_hgn.sh --check
```

配置检查通过后去掉 `--check`。Windows 启动器使用同一组环境变量。
Windows 上整个配置必须装进 95 GiB 的 device arena：v2 权重下，2 槽的
YaRN 512K 占 93.3 GiB，2–8 槽的原生 512K 池占 92.2–93.8 GiB
（2026-10-13 实测，启动占用加一条 8K 请求；512K 未填满）。w4b 放不下
512K。

默认 `ROPE_FACTOR=1` 保持原生 RoPE。短上下文的服务流量不要静态开启
YaRN。

RoPE 设置对引擎实例全局生效，不能按请求选择。在原生与 YaRN 负载之间
切换时，使用不同实例或用对应配置重启。

## 共享 KV 池与准入

`MAX_CONTEXT` 限制单条序列；`KV_POOL_TOKENS` 控制聚合共享池。
`KV_POOL_TOKENS=0` 且 `MAX_CONTEXT=524288` 时，所有并发槽位共享一个
524288 token 的池，而不是每槽各分一份 512K。扩大池子需要单独的内存
核算。

并行分页模式下，准入为整条序列目标做预留：

```text
target = ceil(min(MAX_CONTEXT, prompt_tokens + capped_decode) / 256)
need = target（reset 时）；max(target, mapped_pages)（live 续跑时）
available = pool_pages - sum(max(target, mapped_pages)（其它活动槽）)
```

`QWENOX_KV_RESERVE_DECODE` 默认把 decode 预留封顶在 4096 token；它
不限制实际生成。接受 0 到 INT_MAX 的整数；非法值使引擎 serve 启动
失败。超出封顶的 decode 在后续准入时按实际映射页数计入，池干涸时仍走
既有的淘汰/中断兜底。PARALLEL=1 绕过此门禁。

`src/engine/parts/51_host_cfg.inc` 的同步/记账修复：

- 在读映射页数或认领槽位前先取得 GPU turn。等待 `g_turn` 前先放
  `g_sm`，然后在 `g_sm` 下复核取消与槽位选择。准入成功时把持有的
  GPU turn 直接交给生成。
- 移除空闲 deque 读取和旧的 `pages0` 基线。每个槽记录自己的总目标
  页数；reset 不会把复用槽已释放的页重复计为未完成需求。
- 移除固定 `+2` 页余量，预留按 MAX_CONTEXT 裁剪，并行模式下单个
  活动满池请求不会被误拒。
- 每条活动序列独立计数，对前缀共享/COW 取保守口径。空闲槽与仅检查点
  占用的页由既有压力处理器回收，不计为活动需求；已中止的槽排除在外。

准入现在等待 GPU 安全的调度边界后才做决定。历史上 0.3 s 的拒绝耗时
不是该修复的延迟保证。保守计数可能拒绝一条物理上其实放得下的共享
前缀请求；封顶的 decode 预留也不是无限生成不会 OOM 的承诺。

主机回归在 Windows LLVM Clang 22.1.8 下通过：页数算术、非前缀
reset、GPU 持有者同步、拒绝/取消清理、续跑与映射变化、并行满池边界、
单槽绕过，以及四线程准入/reset 搅动（400 个请求）。报告 §15 确认了
g++ 与主机 ThreadSanitizer 回归通过，以及这些准入修复的硬件覆盖。
超订请求在 GPU 调度边界处 5.3 s 被拒，先发请求 242.1 s 完成。90 页
reset 加 1800 页的对等请求在 2048 页池中都完成，并行单活动的
budget-1/25 请求精确生成了各自剩余的上下文预算。

## 实现范围

- 主注意力、decode、prefill、MTP 和 M-RoPE 共享 YaRN 逆频率表。
- 默认 YaRN 注意力因子为 `1 + 0.1 * ln(factor)`；施加在主注意力的
  Q/K 上，不施加在 indexer 的部分 RoPE 上。
- 支持 `QWENOX_ROPE_*` 环境变量与 `--rope-*` 引擎选项。启动器把同样
  的设置传给引擎和 API。
- KV 快照指纹包含全部 RoPE 参数，切换 YaRN 后不能复用另一种位置
  编码创建的 SSD KV 页。
- GGUF 权重按文件内 `context_length` 元数据认定原生上下文：未显式设置
  `ROPE_ORIGINAL_CTX` 或 `--rope-original-ctx` 时，引擎采用该值作为
  rope original（例如 Qwen4-35B-A3B 为 1048576），启动脚本的 YaRN 校验
  也按该值计算，无需手动设置。
- `QWENOX_QSA_UNION` 使用 32 位块号（`uint32_t`），在 256K 及 512K+ 上下文下
  保持默认启用，并在 `> 32K` 上下文下默认配合 `QWENOX_QSA_ZONE`（默认每 KV 头 4096 块 =
  16 MiB 分区，为 Q 与输出留出一半 MALL 空间）保持 KV 分区常驻 MALL（`QWENOX_QSA_ZONE=0` 回退至 `QWENOX_QSA_UNION8` /
  `QWENOX_QSA_UNION` 并集路径）。

## 内存预期

512K 默认 BF16 KV。12 个主干 QSA 层加 MTP 层，行主序 BF16 K/V 数组
约 13 GiB，与 256K 的 FP32 K/V 相当。所测 BTV 配置额外存约 6 GiB 的
转置 V；indexer keys、guard 页、权重与工作区另计。1M 时仅行主序
BF16 K/V 就翻倍到约 26 GiB（BTV 再加约 12 GiB），所以 13/26 GiB 这些
数字不能当作总显存预算。BF16 分页有 WMMA 约束；生产配置默认保持
WMMA 稀疏路径、转置 V 孪生与 `QWENOX_QSA_UNION` 开启。

256K 离线 prefill 基准：原生 RoPE 1374.4 tok/s，YaRN factor 2
1370.3 tok/s，差约 0.3%，噪声级；两次运行生成的 token 相同。

## 验证

公式检查不需要 GPU；上文章节已给出算式供复算。

修复后的准入路径有主机侧回归：用假模型编译真正的生产准入代码，不需要
HIP 或权重：

```bash
python tools/kv/kv_admission_test.py --cxx clang++
# Linux 上可选（需要 ThreadSanitizer 支持）：
python tools/kv/kv_admission_test.py --cxx clang++ --tsan
```

`build.sh test` 与 `build_win.sh test` 都在内核测试之前运行该回归。
按报告 §15，测试机上 Linux g++ 主机 ThreadSanitizer 与完整 GPU 构建
均通过。ThreadSanitizer 覆盖的是抽取出来的准入代码加假模型，不是整个
HIP 引擎。

所测配置下的 Linux 单序列 YaRN 验收检查与修复后并行准入回归已完成。
可选的后续覆盖包括更多长上下文 PPL/检索样本、Windows，以及需要这些
部署模式时的 YaRN M-RoPE 一致性。

既有内核套件已通过，但它不显式选择 factor 2。在端到端 factor-2 测试
成功之外，补一个专门的 factor-2 内核回归仍有价值。
