#!/usr/bin/env bash
# GGUF 权重启动器（Linux）：models/ 下 Unsloth 的 Qwen3.8-Flash-Next UD-Q4_K_XL（与 llama.cpp 同一份文件，
# 不需要任何 .hgn）。hgn 权重请用 start_hgn.sh。
# 前台运行，Ctrl+C 同时停止本次启动的 API 和引擎；--check 只检查配置、不启动。
# 路径与部署参数见 service.conf（"GGUF 权重"一段），同名环境变量优先。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
LAUNCHER=start_gguf.sh
source "$ROOT/tools/pipeline/serve_common.sh"
serve_init "$@"

GGUF_NATIVE="${GGUF_NATIVE:-bf16}"
[[ "$GGUF_NATIVE" == 0 || "$GGUF_NATIVE" == 1 || "$GGUF_NATIVE" == 2 || \
   "$GGUF_NATIVE" == bf16 || "$GGUF_NATIVE" == BF16 ]] || \
  fail 'GGUF_NATIVE 只允许 0、1、2 或 bf16'
export QWENOX_GGUF_NATIVE="$GGUF_NATIVE"

[[ -n "$GGUF_FILE" ]] || fail 'GGUF_FILE 不能为空'
for f in "$GGUF_FILE" "$GGUF_MTP_FILE" "$GGUF_VISION_FILE"; do
  [[ -z "$f" || "$f" == *.gguf ]] || fail "$LAUNCHER 只接受 .gguf 权重：$f（hgn 请用 bash start_hgn.sh）"
done
# 可选的独立 PLE n-gram 表 GGUF（BF16 engram 拆出文件）；空 = 内置 IQ4_NL 表。
GGUF_PLE_FILE="${GGUF_PLE_FILE:-}"
[[ -z "$GGUF_PLE_FILE" ]] || need 'PLE n-gram 表' "$GGUF_PLE_FILE" '用内置表可设 GGUF_PLE_FILE=""'
# 可选的 i4r 专家补丁是 .hgn overlay，不是主权重。
[[ -z "$GGUF_I4R_PATCH" || "$GGUF_I4R_PATCH" == *.hgn ]] || \
  fail "GGUF_I4R_PATCH 必须是 .hgn：$GGUF_I4R_PATCH"
[[ -z "$GGUF_I4R_PATCH" ]] || \
  need 'i4r 专家补丁' "$GGUF_I4R_PATCH" '不加速可设 GGUF_I4R_PATCH=""'
# 多分片：GGUF_FILE 是第 1 个分片 *-00001-of-0000N.gguf，其余分片必须在同一目录。
if [[ "$GGUF_FILE" =~ ^(.*-)00001-of-([0-9]{5})\.gguf$ ]]; then
  prefix=${BASH_REMATCH[1]}
  count=${BASH_REMATCH[2]}
  for ((i = 1; i <= 10#$count; i++)); do
    need "分片 $i/$((10#$count))" "$(printf '%s%05d-of-%s.gguf' "$prefix" "$i" "$count")"
  done
else
  need 主模型 "$GGUF_FILE"
fi
[[ -z "$GGUF_MTP_FILE" ]] || need 'MTP 草稿 sidecar' "$GGUF_MTP_FILE" '不用 MTP 投机可设 GGUF_MTP_FILE=""'
[[ -z "$GGUF_VISION_FILE" ]] || need '视觉塔 mmproj' "$GGUF_VISION_FILE" '纯文本可设 GGUF_VISION_FILE=""'
MISSING_HINT='GGUF 权重下载 Unsloth 的 Qwen3.8-Flash-Next UD-Q4_K_XL（全部分片 + mtp-*.gguf + mmproj），放进 models/；可选 GGUF_I4R_PATCH 指向 tools/gguf/gguf_i4r_patch.py 生成的 .hgn；手上是 .hgn 请用 bash start_hgn.sh。'

# 引擎看到 *.gguf 基座即为纯 GGUF 启动（自动 QWENOX_GGUF + QWENOX_GGUF_DENSE=1）；
# MTP sidecar 总是显式传入（空串 = 不扫外置 sidecar，若 MTP=1 且主模型含内置 MTP 头则自动启用）。
export QWENOX_GGUF_MTP="$GGUF_MTP_FILE"
[[ -z "$GGUF_PLE_FILE" ]] || { export QWENOX_GGUF_PLE="$GGUF_PLE_FILE"; echo "PLE n-gram 表：$GGUF_PLE_FILE（外部 GGUF）"; }
FORMAT=GGUF
MAIN_MODEL=$GGUF_FILE
if [[ -n "$GGUF_I4R_PATCH" ]]; then
  # 补丁作为第二个位置参数（overlay）；专家不再从 GGUF 读，dense 仍从 GGUF 读。
  MODEL_ARGS=("$GGUF_FILE" "$GGUF_I4R_PATCH")
  export QWENOX_GGUF_EXPERTS=0
  [[ "${MOE_A4:-0}" == 0 ]] && \
    echo "警告：GGUF_I4R_PATCH 已启用但 MOE_A4=0；只换 i4r 不量化激活，短 prompt 可能变慢" >&2
  (( MEMORY_CAP_GB >= 100 )) || \
    echo "警告：i4r 补丁专家约 58 GiB，MEMORY_CAP_GB=$MEMORY_CAP_GB 可能不足（建议 >=100）" >&2
  echo "i4r 专家补丁：$GGUF_I4R_PATCH（QWENOX_GGUF_EXPERTS=0，MOE_A4=${MOE_A4:-0}）"
else
  MODEL_ARGS=("$GGUF_FILE")
  unset QWENOX_GGUF_EXPERTS
fi
VISION=$GGUF_VISION_FILE
serve_run
