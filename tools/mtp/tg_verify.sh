#!/usr/bin/env bash
# tg_verify.sh — 一键验证 TG/MTP decode 改动（09-28）：
#   D'  draft lm_head 用 4-bit q4cp 副本 / B2 两段 argmax（k_argmax_p1/p2）/
#   A   采样准备搬到 GPU（修正 + radix top-k）——三者现为唯一路径：回退开关
#   （QWENOX_DRAFT_LM_Q4 / QWENOX_ARGMAX_OLD / QWENOX_SMS_GPU）已随门控默认化
#   退役（2026-12），新旧 A/B 不再可能，本脚本只做正向验证。
# 步骤：
#   1. 单测 tools/mtp/tg_kernels_test.cu（kernel 从当前 21_kernels_ple.inc 现抽）：
#      argmax / top-k / corr_apply 对 CPU 参考，含词表尾部最大值、并列、全 -inf、溢出回退
#   2. greedy 逐 token：8K prompt，--spec-gen 256 γ=3，MTP 与 chain 两种 drafter 冒烟；
#      BASE=旧二进制 时再和它比对 ids 一致性
#   3. 采样冒烟：chain drafter（API 默认），temp 1.0 / top_k 20 / top_p 0.95，3 个 seed
# 用法: bash tools/mtp/tg_verify.sh       （约 3 分钟，结尾输出 PASS / FAIL）
#   BIN=build/qwenox-engine（默认）  BASE=build/qwenox.base（可选，旧代码二进制）
# 日志: logs/tgv_*.log，汇总 logs/tg_verify.out
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
BIN="${BIN:-build/qwenox-engine}"
BASE="${BASE:-}"
HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
OUT=logs/tg_verify.out
mkdir -p logs
exec > >(tee "$OUT") 2>&1
fail=0
bad() { echo "  FAIL: $*"; fail=1; }
ok() { echo "  OK: $*"; }
SAMPLE="1.0,20,0.95"

[[ -x "$BIN" ]] || { echo "缺二进制: $BIN（先 bash build.sh）"; echo FAIL; exit 1; }
[[ -z "$BASE" || -x "$BASE" ]] || { echo "缺二进制: $BASE"; echo FAIL; exit 1; }
echo "== tg_verify  $(date '+%F %T')  BIN=$BIN ${BASE:+BASE=$BASE}"

# run LABEL BIN [K=V...]  -> logs/LABEL.log
run() {
  local L=$1 B=$2; shift 2
  BIN=$B SPEC=256 GAMMA=3 bash tools/pp_prod.sh 8k "$L" "$@" > "logs/$L.stdout" 2>&1
  local rc=$?
  if (( rc )) || ! grep -q '^ids:' "logs/$L.log"; then
    echo "  $L: 运行失败 rc=$rc"; grep -h 'rror\|abort\|exception' "logs/$L.log" | head -3
    return 1
  fi
}
ids() { grep '^ids:' "logs/$1.log"; }
specline() { grep -h 'spec: \|spec-sample: \|chain-sample: \| chain: ' "logs/$1.log" | tail -1; }

echo "-- 1. kernel 单测"
T=$(mktemp -d)
sed -n '/\[tgk-begin\]/,/\[tgk-end\]/p' src/engine/parts/21_kernels_ple.inc > "$T/tg_kernels.inc"
if "$HIPCC" --offload-arch=gfx1151 -O3 -I"$T" tools/mtp/tg_kernels_test.cu -o "$T/t" > "$T/cc.log" 2>&1; then
  "$T/t" | tee "$T/run.log" | sed 's/^/  /'
  [[ "$(tail -1 "$T/run.log")" == PASS ]] && ok "kernel 单测" || bad "kernel 单测"
else
  cat "$T/cc.log" | head -20; bad "单测编译失败"
fi
rm -rf "$T"

echo "-- 2. greedy 逐 token（冒烟）"
for c in 0 1; do
  if run tgv_g_c$c "$BIN" QWENOX_SPEC_CHAIN=$c; then
    echo "  chain=$c: $(specline tgv_g_c$c | sed 's/.*tokens in/in/' | cut -c1-80)"
    ok "chain=$c greedy"
  else
    bad "chain=$c greedy 运行失败"
  fi
done
if [[ -n "$BASE" ]]; then
  if run tgv_g_base "$BASE"; then
    echo "  base  : $(specline tgv_g_base | sed 's/.*tokens in/in/' | cut -c1-80)"
    [[ "$(ids tgv_g_c0)" == "$(ids tgv_g_base)" ]] && ok "与 BASE ids 一致" || bad "与 BASE ids 不一致"
  else
    bad "BASE 运行失败"
  fi
fi

echo "-- 3. 采样冒烟（chain drafter，3 个 seed）"
for s in 7 11 23; do
  if run tgv_s_$s "$BIN" QWENOX_SPEC_CHAIN=1 QWENOX_SPEC_SAMPLE=$SAMPLE,$s; then
    echo "  seed $s: $(specline tgv_s_$s | sed -E 's/.*= ([0-9.]+ tok\/s).*/\1/')"
    ok "seed $s 采样"
  else
    bad "seed $s 采样运行失败"
  fi
done

echo
(( fail )) && echo FAIL || echo PASS
