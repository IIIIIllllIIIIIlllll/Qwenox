# tools/vision — 视觉塔对拍验证工具

G3.2 视觉塔验证 harness（源自旧仓库 gfx1151-engine，2026-12 恢复）。用途：证明
**hgn 视觉塔**与 **mmproj GGUF 视觉塔**（经 `gguf_map::build_vision` 转换，见
`src/engine/gguf_map.h`）在数值上完全一致——两种权重来源可互换、结果位级相同。

## 文件

- `g3_vision_check.cpp` — CPU 张量对照。用 `gguf_map::build_vision` 从 mmproj
  GGUF 构建 `visual.*` 张量，与 hgn 视觉文件逐张量比对：dtype/dims 一致、
  bf16 数据逐位相同、无缺失无多余。结尾输出 PASS / FAIL。
- `g3_vision_verify.sh` — 一键脚本，两步：
  1. 编译并运行上面的 CPU 张量对照；
  2. GPU 端到端：固定种子随机 patches 分别经 hgn / GGUF 视觉塔跑一次引擎
     离线模式 `--vision-test`，diff 比对两份 `.layers/` dump 目录的全部
     33 个 npy 文件是否逐字节相同。

## 何时需要跑

对拍是"变更的入场券"，只在以下变化发生时需要：

- 修改视觉塔 kernel 或数值路径（`src/engine/parts/31_vision.inc`：WMMA
  flash attention、split-fp16 GEMM、GELU/LN/RoPE 精度）；
- 修改 `gguf_map::build_vision` 或新增视觉权重来源；
- ROCm/TheRock 工具链升级、GPU 架构变更（新旧引擎 dump 互相对比即可）；
- 视觉塔模型版本升级（层数/维度变化，需重新生成参考）。

日常开发、纯文本路径变更不需要跑。

## 用法

```bash
# 一键两步验证（默认 models/ 下的 hgn 视觉文件 + GGUF_DIR 下的 mmproj）
bash tools/vision/g3_vision_verify.sh

# 参数覆盖
VISION_HGN=models/qwen38-flash-next-vision.hgn \
MMPROJ=/path/to/mmproj-BF16.gguf \
BIN=build/qwenox-engine \
bash tools/vision/g3_vision_verify.sh

# 只跑 CPU 张量对照
g++ -O2 -std=c++17 -pthread -Isrc -Isrc/engine \
    tools/vision/g3_vision_check.cpp -o build/g3_vision_check
build/g3_vision_check --mmproj /path/to/mmproj-BF16.gguf --hgn models/qwen38-flash-next-vision.hgn
```

## 依赖

- GPU 半程依赖引擎的离线对拍模式 `--vision-test`（`src/engine/parts/52_main.inc`，
  dump 机制在 `src/engine/parts/31_vision.inc` 的 `VisionTower::forward`）。
  该模式曾短期移除（aae3583）后随本工具一并恢复（dddd2f5）。
- 需要 python3（脚本内嵌生成固定种子 patches.npy）。
- `BIN` 默认 `build/qwenox-engine`；Windows 构建产物为
  `build/qwenox-engine-win.exe`，需显式 `BIN=` 指定。

## 判定标准

- CPU 对照：333 个 `visual.*` 张量全部 bit-exact、无 shape/missing/extra → PASS。
- GPU 对照：两份 dump 目录逐字节相同。非 bit-exact 的 kernel 改动（如换
  WMMA 变体）预期会产生微小漂移，此时应改用逐层 cos 相似度判定
  （目标 ≥ 0.99999），而非字节比对。
