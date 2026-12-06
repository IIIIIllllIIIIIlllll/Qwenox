#!/usr/bin/env bash
# Unified build entry point: build the engine (hipcc) and API (g++) into build/, in parallel by default.
#
# Usage:
#   bash build.sh                 # all: engine (including --bench) + API (server + CLI tools), in parallel
#   bash build.sh --bundle        # Same as above, plus all runtime libraries needed for distribution
#   bash build.sh engine [name]   # Build only the engine -> build/<name> (default: qwenox-engine)
#   bash build.sh bench           # bench is integrated into the engine: qwenox-engine --bench (alias for engine)
#   bash build.sh api             # Build only the API server + CLI tools
#   bash build.sh settings        # Build only the cross-platform TUI settings tool -> ./qwenox-settings
#   bash build.sh launcher        # Build only the web launcher -> ./launcher_settings
#   bash build.sh test            # Build and run ktest
#
# Outputs:
#   build/qwenox-engine    Engine (src/engine/qwenox.cpp; built-in --bench performance tests)
#   build/qwenox-api      API 服务器(src/api/*.cpp)
#   build/{tok_cli,tpl_cli,eng_cli}
#   build/{ktest,http_selftest,engine_host_test,toolparse_test,vision_test,snap_cuts_test,inject_test}（仅 test / api-tests 目标）
#   build/lib/          --bundle 时生成的运行库与 gfx1151 kernel db
#
# NPU 卸载（XDNA2，已废弃保留）：检测到 XRT（XRT_DIR，默认 /opt/xilinx/xrt）
# 与 NPU 资产（NPUASSETS，默认 tools/npu，即 gufo 的 xclbin+insts 目录）时给
# engine/test 编入 -DQWENOX_NPU=1（QWENOX_BUILD_NPU=0 强制不编入）。
# 运行时 QWENOX_NPU=1 才启用，默认关；启用还要求 amdxdna 驱动绑定（需内核开
# IOMMU）、FCLK 锁定、NPU 非 turbo。废弃原因见 src/engine/parts/29_npu.inc 头部
# 注释与 attic/npu-offload/README.md。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

usage() { sed -n '2,15p' "$0"; }
BUNDLE_RUNTIME=0
POSITIONAL=()
for arg in "$@"; do
  case "$arg" in
    --bundle) BUNDLE_RUNTIME=1 ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "Unknown option: $arg" >&2; usage >&2; exit 2 ;;
    *) POSITIONAL+=("$arg") ;;
  esac
done
set -- "${POSITIONAL[@]}"
[[ $# -le 2 ]] || { usage >&2; exit 2; }
TARGET="${1:-all}"
ENGINE_NAME="${2:-qwenox-engine}"
case "$TARGET" in
  all|engine|api|api-tests|bench|settings|launcher|test) ;;
  *) usage >&2; exit 2 ;;
esac
# CI/容器：4 核 runner 上引擎的 Full LTO 远超本机 600 秒，按倍数放宽
# 超时（默认 1 倍，行为不变）。QWENOX_TIMEOUT_SCALE=6 即引擎 3600 秒。
TIMEOUT_SCALE="${QWENOX_TIMEOUT_SCALE:-1}"
[[ "$TIMEOUT_SCALE" =~ ^[1-9][0-9]*$ ]] || { echo 'QWENOX_TIMEOUT_SCALE must be a positive integer' >&2; exit 2; }
command -v flock >/dev/null || { echo 'flock not found; install util-linux' >&2; exit 1; }
source "$ROOT/tools/pipeline/service_processes.sh"
if processes="$(running_service_processes)"; then
  echo "An engine or API service is already running; stop it in its original terminal first: $processes" >&2
  exit 1
fi
mkdir -p build
exec 9>build/.build.lock
flock -n 9 || { echo 'Another build is already running in this directory' >&2; exit 1; }
# 会话锁默认放 /run/user/$UID；CI/容器里该目录可能不存在或不可写，退回 build/。
RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$UID}"
if [[ ! -d "$RUNTIME_DIR" || ! -w "$RUNTIME_DIR" ]]; then
  RUNTIME_DIR="$ROOT/build"
fi
exec 8>"$RUNTIME_DIR/hgn-work.lock"
flock -n 8 || { echo 'Another Qwenox build or launch task is already running' >&2; exit 1; }

GPU_ARCH="${GPU_ARCH:-gfx1151}"
if [[ "$TARGET" != api && "$TARGET" != settings && "$TARGET" != launcher ]]; then
  if [[ -z "${HIPCC:-}" ]]; then
    HIPCC="$(command -v hipcc || true)"
    HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
  fi
  command -v "$HIPCC" >/dev/null || { echo 'hipcc not found; install ROCm or set HIPCC' >&2; exit 1; }
fi
CXX="${CXX:-g++}"
# 版本号：唯一来源是根目录 VERSION（见 src/version.h），宏值不带引号由头文件字符串化
QWENOX_VER="$(tr -d ' \r\n' < VERSION 2>/dev/null || true)"
[[ "$QWENOX_VER" =~ ^[0-9A-Za-z.-]+$ ]] || { echo 'VERSION file is missing or invalid (expected a value like 0.0.8)' >&2; exit 1; }
QWENOX_GITREV="$(git rev-parse --short=7 HEAD 2>/dev/null || echo nogit)"
VER_FLAGS=(-DQWENOX_VERSION_RAW="$QWENOX_VER" -DQWENOX_GIT_RAW="$QWENOX_GITREV")
echo "[Version] $QWENOX_VER ($QWENOX_GITREV)"
BUNDLE_RPATH=()
if (( BUNDLE_RUNTIME )); then
  # 旧式 DT_RPATH 让 $ORIGIN/lib 同时覆盖 ROCm 库的间接依赖。
  BUNDLE_RPATH=(-Wl,-rpath,'$ORIGIN/lib' -Wl,--disable-new-dtags)
fi
BUNDLE_SCAN_DIR="build/.runtime-scan.$$"
cleanup_build() { rm -rf -- "$BUNDLE_SCAN_DIR"; }
trap cleanup_build EXIT

# run <内存cap GB> <超时秒> <cmd...>:内存限额 + 超时保护下执行编译命令
run() {
  local cap="$1" secs="$2"; shift 2
  secs=$((secs * TIMEOUT_SCALE))
  # 8>&- 9>&-: 编译子进程(含 systemd scope 包装)不得继承锁 fd,否则它们
  # 比父进程晚退出时,紧跟的下一个 build.sh 调用会误判"已有编译任务"
  bash tools/pipeline/run_capped.sh "$cap" -- timeout -k 3 "$secs" "$@" 8>&- 9>&-
}
# compile <输出> <cap> <超时> <cmd...>:先编到临时文件,成功后原子替换
compile() {
  local output="$1" cap="$2" secs="$3"; shift 3
  local tmp="${output}.tmp.$$"
  echo "[Compiling] $output"
  if run "$cap" "$secs" "$@" -o "$tmp"; then
    mv -f -- "$tmp" "$output"
  else
    rm -f -- "$tmp"
    return 1
  fi
}

# ---- NPU 卸载（QWENOX_NPU，XDNA2，已废弃保留）--------------------------------
# 与 build_win.sh 同构：检测到 XRT 与资产就编入（xclbin+insts 内嵌进二进制，
# ~900KB 源文本，增量生成），运行时 QWENOX_NPU=1 才启用，默认关。
# 废弃原因见 src/engine/parts/29_npu.inc 头部注释；不影响默认构建。
NPU_FLAGS=()
NPU_LINK=()
gen_npu_bins() {  # $1=资产目录（含 xclbin 与 insts）
  local XCLBIN="$1/final_4096x2560x1024_128x64x128.xclbin"
  local INSTS="$1/insts_4096x2560x1024_128x64x128.txt"
  local INC=build/npu_bins.inc
  [[ -f "$INC" && ! "$XCLBIN" -nt "$INC" && ! "$INSTS" -nt "$INC" ]] && return 0
  echo "[Generating] $INC (embedding xclbin+insts)"
  {
    echo "// generated by build.sh -- embedded NPU device binaries"
    echo "static const unsigned char kXclbin[] = {"
    od -An -v -tx1 "$XCLBIN" | awk '{for(i=1;i<=NF;i++)printf "0x%s,",$i}'
    echo "};"
    echo "static const unsigned int kXclbinLen = sizeof kXclbin;"
    echo "static const unsigned char kInsts[] = {"
    od -An -v -tx1 "$INSTS" | awk '{for(i=1;i<=NF;i++)printf "0x%s,",$i}'
    echo "};"
    echo "static const unsigned int kInstsLen = sizeof kInsts;"
  } > "$INC"
}
if [[ "$TARGET" != api && "$TARGET" != api-tests && "$TARGET" != settings && "${QWENOX_BUILD_NPU:-1}" != 0 ]]; then
  XRT_DIR="${XRT_DIR:-/opt/xilinx/xrt}"
  NA="${NPUASSETS:-$ROOT/tools/npu}"
  if [[ -f "$XRT_DIR/include/xrt/xrt_bo.h" &&
        -e "$XRT_DIR/lib/libxrt_coreutil.so.2" &&
        -f "$NA/final_4096x2560x1024_128x64x128.xclbin" &&
        -f "$NA/insts_4096x2560x1024_128x64x128.txt" ]] && gen_npu_bins "$NA"; then
    NPU_FLAGS=(-DQWENOX_NPU=1 -I"$XRT_DIR/include" -I"$ROOT/build")
    NPU_LINK=(-L"$XRT_DIR/lib" -l:libxrt_coreutil.so.2 -l:libxrt_core.so.2
              -Wl,-rpath,"$XRT_DIR/lib")
    echo "[NPU] Enabling NPU in engine/bench/test (set QWENOX_NPU=1 at runtime; set QWENOX_BUILD_NPU=0 to exclude it)"
  fi
fi

# glibc、libstdc++ 与编译器 ABI 仍由目标 Linux 提供；其余实际动态依赖
# （ROCm 闭包、libdrm/libelf 等依赖，以及 API 图像库闭包）复制到 build/lib。
is_base_system_lib() {
  case "$1" in
    libc.so.*|libm.so.*|libpthread.so.*|libdl.so.*|librt.so.*|\
    libresolv.so.*|libutil.so.*|libgcc_s.so.*|libstdc++.so.*) return 0 ;;
    *) return 1 ;;
  esac
}

bundle_binary_libs() {
  local binary="$1" scan ldd_output line soname arrow resolved rest tmp
  [[ -x "$binary" ]] || { echo "ELF not found for bundling: $binary" >&2; return 1; }
  command -v ldd >/dev/null || { echo 'ldd not found; cannot collect Linux runtime libraries' >&2; return 1; }
  mkdir -p build/lib "$BUNDLE_SCAN_DIR"

  # 在无 lib/ 邻居的临时目录解析，避免上次打包的 $ORIGIN/lib 干扰本次 ldd。
  scan="$BUNDLE_SCAN_DIR/$(basename "$binary")"
  cp -f -- "$binary" "$scan"
  if ! ldd_output="$(LC_ALL=C ldd "$scan")"; then
    echo "Failed to resolve runtime libraries for $binary" >&2
    return 1
  fi
  while IFS= read -r line; do
    read -r soname arrow resolved rest <<<"$line"
    [[ "$arrow" == '=>' ]] || continue
    if [[ "$resolved" == 'not' ]]; then
      echo "$binary is missing runtime library: $soname" >&2
      return 1
    fi
    [[ "$resolved" == /* ]] || continue
    is_base_system_lib "$soname" && continue
    tmp="build/lib/${soname}.tmp.$$"
    cp -Lf --preserve=mode,timestamps -- "$resolved" "$tmp"
    mv -f -- "$tmp" "build/lib/$soname"
    echo "[Runtime library] $soname"
  done <<<"$ldd_output"
}

resolve_rocm_root() {
  local hipcc_path candidate
  if [[ -n "${ROCM_PATH:-}" ]]; then
    readlink -f -- "$ROCM_PATH"
    return
  fi
  hipcc_path="$(readlink -f -- "$(command -v "$HIPCC")")"
  candidate="$(dirname -- "$(dirname -- "$hipcc_path")")"
  if [[ -d "$candidate/lib/rocblas/library" ||
        -d "$candidate/lib64/rocblas/library" ]]; then
    printf '%s\n' "$candidate"
    return
  fi
  [[ -d /opt/rocm ]] && { readlink -f /opt/rocm; return; }
  echo 'Unable to infer ROCm root from HIPCC; set ROCM_PATH' >&2
  return 1
}

find_kernel_db() {
  local rocm_root="$1" component="$2" candidate
  for candidate in \
    "$rocm_root/lib/$component/library" \
    "$rocm_root/lib64/$component/library"; do
    [[ -d "$candidate" ]] && { printf '%s\n' "$candidate"; return; }
  done
  candidate="$(find -L "$rocm_root" -maxdepth 5 -type d \
    -path "*/$component/library" -print -quit 2>/dev/null || true)"
  [[ -n "$candidate" ]] && { printf '%s\n' "$candidate"; return; }
  echo "$component kernel db not found (ROCm: $rocm_root)" >&2
  return 1
}

bundle_kernel_db() {
  local rocm_root="$1" component="$2" src dst stage item base copied=0
  local -a matches
  src="$(find_kernel_db "$rocm_root" "$component")" || return 1
  dst="build/lib/$component/library"
  stage="build/lib/$component/.library.tmp.$$"
  rm -rf -- "$stage"
  mkdir -p "$stage"

  # 新版 ROCm 按 gfx 架构分目录；旧版使用顶层带架构名的分片，两种都收集。
  if [[ -d "$src/$GPU_ARCH" ]]; then
    cp -aL -- "$src/$GPU_ARCH" "$stage/"
    copied=1
  fi
  matches=("$src/"*"$GPU_ARCH"*)
  for item in "${matches[@]}"; do
    [[ -e "$item" || -L "$item" ]] || continue
    base="$(basename -- "$item")"
    [[ "$base" == "$GPU_ARCH" ]] && continue
    cp -aL -- "$item" "$stage/"
    copied=1
  done
  (( copied )) || {
    rm -rf -- "$stage"
    echo "$GPU_ARCH not found in $component kernel db: $src" >&2
    return 1
  }
  rm -rf -- "$dst"
  mv -- "$stage" "$dst"
  echo "[kernel db] $dst"
}

bundle_gpu_runtime() {
  local binary="$1" rocm_root
  bundle_binary_libs "$binary"
  require_bundled_lib 'libamdhip64.so.*'
  require_bundled_lib 'librocblas.so.*'
  require_bundled_lib 'libhipblaslt.so.*'
  rocm_root="$(resolve_rocm_root)"
  bundle_kernel_db "$rocm_root" rocblas
  bundle_kernel_db "$rocm_root" hipblaslt
}

require_bundled_lib() {
  local pattern="$1"
  compgen -G "build/lib/$pattern" >/dev/null || {
    echo "Runtime library not bundled: $pattern" >&2
    return 1
  }
}

bundle_api_runtime() {
  bundle_binary_libs "$1"
  require_bundled_lib 'libpng16.so.*'
  require_bundled_lib 'libjpeg.so.*'
  require_bundled_lib 'libwebp.so.*'
}

# 主机代码行号表（-g1，只作用于主机编译，GPU kernel 与代码生成不变）：崩溃报告里的
# "文件+偏移" 在打诊断包时由 addr2line 还原成函数与源码行。QWENOX_HOST_DEBUG=0 关闭。
HOST_DEBUG=()
[[ "${QWENOX_HOST_DEBUG:-1}" == 0 ]] || HOST_DEBUG=(-Xarch_host -g1)

CPU_COUNT="$(nproc 2>/dev/null || echo 16)"
[[ "$CPU_COUNT" =~ ^[1-9][0-9]*$ ]] || CPU_COUNT=16
DEFAULT_LTO_PARTITIONS=$((CPU_COUNT < 16 ? CPU_COUNT : 16))
LTO_PARTITIONS="${QWENOX_LTO_PARTITIONS:-$DEFAULT_LTO_PARTITIONS}"
[[ "$LTO_PARTITIONS" =~ ^[1-9][0-9]*$ ]] || {
  echo "QWENOX_LTO_PARTITIONS must be a positive integer (1 for serial)" >&2; exit 2;
}
HIP_LTO_FLAGS=(-Xoffload-linker "--lto-partitions=$LTO_PARTITIONS")

JINJA_SRCS=(src/api/jinja_template.cpp third_party/llama/common/unicode.cpp
            third_party/llama/common/jinja/lexer.cpp third_party/llama/common/jinja/parser.cpp
            third_party/llama/common/jinja/runtime.cpp third_party/llama/common/jinja/string.cpp
            third_party/llama/common/jinja/value.cpp)
ENGINE_HOST_SRCS=(src/api/tokenizer.cpp src/api/chat_template.cpp src/api/json_py.cpp
                  "${JINJA_SRCS[@]}")
ENGINE_HOST_OBJS=()
ENGINE_HOST_XLINK=()

# tokenizer / chat_template / jinja 是纯 host 代码，单独用 $CXX 编译成对象再链接
# （--bench 的 decode 基准用），避免 hipcc 的 host/device 双 pass 解析 nlohmann
# （clang 23 + libstdc++ 在 get<int>() 的 value_t 转换上报错）。
compile_engine_host_objs() {
  local objdir=build/.engine-obj
  mkdir -p "$objdir"
  ENGINE_HOST_OBJS=()
  ENGINE_HOST_XLINK=()
  local pids=() srcs=() s obj
  for s in "${ENGINE_HOST_SRCS[@]}"; do
    obj="$objdir/host_${s//\//_}.o"
    ENGINE_HOST_OBJS+=("$obj")
    ENGINE_HOST_XLINK+=(-Xlinker "$obj")
    if [[ -f "$obj" && ! "$s" -nt "$obj" \
          && ! src/api/tokenizer.h -nt "$obj" \
          && ! src/api/chat_template.h -nt "$obj" \
          && ! src/api/jinja_template.h -nt "$obj" \
          && ! src/api/json_py.h -nt "$obj" ]]; then
      continue
    fi
    "$CXX" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE \
      -Wall -Wextra -Wpedantic -Werror \
      -Isrc/api -Ithird_party -Ithird_party/miniz -Ithird_party/llama/common \
      -c "$s" -o "$obj.tmp" && mv -f "$obj.tmp" "$obj" &
    pids+=($!)
    srcs+=("$s")
  done
  local i fail=0
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "  [Failed] ${srcs[$i]}" >&2; fail=1; }
  done
  [[ $fail == 0 ]]
}

build_engine() {
  local objdir=build/.engine-obj
  mkdir -p "$objdir"
  compile_engine_host_objs || return 1
  if [[ "${QWENOX_SPLIT_TU:-1}" == 1 ]]; then
    # 多 TU 并行编译：GPU kernel 拆成独立 .hip TU（无 -fgpu-rdc，
    # 各 TU 独立做设备 Full LTO），与 qwenox.cpp 主机主干并行编译后链接。
    # 增量：.o 比其依赖源文件新则跳过该 TU。
    local stamp="$objdir/.flags-stamp"
    local cur="${QWENOX_VERSION_RAW:-}|split"
    if [[ ! -f "$stamp" || "$(cat "$stamp" 2>/dev/null)" != "$cur" ]]; then
      rm -f "$objdir"/qwenox.o "$objdir"/tu_*.o
      echo "$cur" > "$stamp"
    fi
    local names=(qwenox tu_moe_gguf tu_moe_lut \
                 tu_dense_gguf_gemv tu_dense_gguf_wmma_k tu_dense_gguf_wmma_iq \
                 tu_vision tu_dflash2 tu_gdn \
                 tu_hgn_v2_ht tu_hgn_v2_q6 tu_hgn_v2_q8 \
                 tu_prefill tu_gemv tu_index_ple tu_moe_misc)
    local srcs=("src/engine/qwenox.cpp" src/engine/tu_moe_gguf.hip src/engine/tu_moe_lut.hip \
                src/engine/tu_dense_gguf_gemv.hip src/engine/tu_dense_gguf_wmma_k.hip \
                src/engine/tu_dense_gguf_wmma_iq.hip src/engine/tu_vision.hip \
                src/engine/tu_dflash2.hip src/engine/tu_gdn.hip \
                src/engine/tu_hgn_v2_ht.hip src/engine/tu_hgn_v2_q6.hip \
                src/engine/tu_hgn_v2_q8.hip src/engine/tu_prefill.hip \
                src/engine/tu_gemv.hip src/engine/tu_index_ple.hip src/engine/tu_moe_misc.hip)
    local rocm_inc
    rocm_inc="$(resolve_rocm_root 2>/dev/null || echo /opt/rocm)/include"
    local pids=() launched=() i fail=0
    for i in "${!names[@]}"; do
      local name="${names[$i]}" src="${srcs[$i]}"
      local obj="$objdir/$name.o" log="$objdir/$name.log"
      local deps=("$src" src/engine/engine_kernels.h)
      local extra=()
      case "$name" in
        qwenox)
          deps+=(src/engine/qwenox.cpp src/engine/*.h src/*.h)
          local f
          for f in src/engine/parts/*.inc; do
            case "$f" in
              */09_kernels_index.inc|*/20_kernels_gemv.inc|*/21_kernels_ple.inc|*/22_kernels_prefill.inc|*/23_kernels_moe_w4.inc|*/24_kernels_moe_lt.inc|*/25_kernels_gdn.inc|*/26_kernels_moe_gguf.inc|*/26_kernels_dense_gguf.inc|*/27_kernels_moe_lut.inc|*/28_kernels_hgn_v2.inc|*/28b_kernels_ht4r.inc|*/29_kernels_moe_gg_iu4.inc|*/wrappers_*.inc) ;;
              *) deps+=("$f") ;;
            esac
          done
          extra=(-DQWENOX_SPLIT_TU=1 "${NPU_FLAGS[@]}") ;;
        tu_moe_gguf|tu_moe_lut)
          deps+=(src/engine/gguf_iq3s_grid.h src/engine/gguf_iq3xxs_iq2s_grid.h \
                 src/engine/gguf_iq2xxs_iq2xs_grid.h) ;;
      esac
      case "$name" in
        tu_moe_gguf) deps+=(src/engine/parts/26_kernels_moe_gguf.inc) ;;
        tu_moe_lut) deps+=(src/engine/parts/27_kernels_moe_lut.inc \
                           src/engine/parts/29_kernels_moe_gg_iu4.inc) ;;
        tu_dense_gguf_gemv|tu_dense_gguf_wmma_k|tu_dense_gguf_wmma_iq)
          deps+=(src/engine/parts/26_kernels_dense_gguf.inc) ;;
        tu_vision) deps+=(src/engine/parts/31_vision.inc) ;;
        tu_dflash2) deps+=(src/engine/parts/40a_dflash2_state.inc
                           src/engine/parts/41_dflash2.inc src/engine/gguf.h) ;;
        tu_gdn) deps+=(src/engine/parts/25_kernels_gdn.inc) ;;
        tu_hgn_v2_ht|tu_hgn_v2_q6|tu_hgn_v2_q8)
          deps+=(src/engine/parts/28_kernels_hgn_v2.inc src/engine/parts/28b_kernels_ht4r.inc) ;;
        tu_prefill) deps+=(src/engine/parts/22_kernels_prefill.inc
                           src/engine/parts/wrappers_prefill.inc) ;;
        tu_gemv) deps+=(src/engine/parts/20_kernels_gemv.inc
                        src/engine/parts/wrappers_gemv.inc) ;;
        tu_index_ple) deps+=(src/engine/parts/09_kernels_index.inc
                             src/engine/parts/10_ple_io.inc
                             src/engine/parts/21_kernels_ple.inc
                             src/engine/parts/wrappers_index_ple.inc) ;;
        tu_moe_misc) deps+=(src/engine/parts/23_kernels_moe_w4.inc
                            src/engine/parts/24_kernels_moe_lt.inc
                            src/engine/parts/19_viz.inc
                            src/engine/parts/33_cvec.inc
                            src/engine/parts/wrappers_moe_misc.inc)
                     extra+=("${NPU_FLAGS[@]}") ;;
      esac
      local stale=0 d
      for d in "${deps[@]}"; do [[ ! -f "$obj" || "$d" -nt "$obj" ]] && { stale=1; break; }; done
      if (( ! stale )); then
        echo "[Skipped] $name (incremental)"
        continue
      fi
      echo "[Compiling] $obj"
      if [[ "$name" == qwenox ]]; then
        local host_dbg=()
        [[ "${QWENOX_HOST_DEBUG:-1}" == 0 ]] || host_dbg=(-g1)
        "$CXX" -O3 -std=c++17 -D__HIP_PLATFORM_AMD__ \
          -Wno-deprecated-declarations -Wno-nonnull \
          "${VER_FLAGS[@]}" "${host_dbg[@]}" \
          -isystem "$rocm_inc" "${extra[@]}" -c "$src" -o "$obj.tmp" \
          >"$log" 2>&1 && mv -f "$obj.tmp" "$obj" &
      else
        "$HIPCC" -O3 -Werror "${VER_FLAGS[@]}" "${HOST_DEBUG[@]}" \
          --offload-arch="$GPU_ARCH" "${HIP_LTO_FLAGS[@]}" "${extra[@]}" -c "$src" -o "$obj.tmp" \
          >"$log" 2>&1 && mv -f "$obj.tmp" "$obj" &
      fi
      pids+=($!)
      launched+=("$i")
    done
    local j
    for j in "${!launched[@]}"; do
      i="${launched[$j]}"
      if wait "${pids[$j]}"; then
        cat "$objdir/${names[$i]}.log"
      else
        fail=1
        echo "  [Failed] ${names[$i]}:" >&2
        tail -25 "$objdir/${names[$i]}.log" >&2
      fi
    done
    [[ $fail == 0 ]] || return 1
    local objs=()
    for name in "${names[@]}"; do objs+=("$objdir/$name.o"); done
    compile "build/$ENGINE_NAME" 8 600 "$HIPCC" -O3 "${VER_FLAGS[@]}" \
      --offload-arch="$GPU_ARCH" \
      "${objs[@]}" "${ENGINE_HOST_OBJS[@]}" \
      -lrocblas -lhipblaslt "${NPU_LINK[@]}" "${BUNDLE_RPATH[@]}"
  else
    compile "build/$ENGINE_NAME" 8 600 "$HIPCC" -O3 -Werror "${VER_FLAGS[@]}" "${HOST_DEBUG[@]}" \
      --offload-arch="$GPU_ARCH" "${HIP_LTO_FLAGS[@]}" "${NPU_FLAGS[@]}" src/engine/qwenox.cpp \
      "${ENGINE_HOST_XLINK[@]}" -lrocblas -lhipblaslt \
      "${NPU_LINK[@]}" "${BUNDLE_RPATH[@]}"
  fi
}

API_FLAGS=(-O2 -std=c++17 "${VER_FLAGS[@]}" -Isrc/api -Ithird_party -Ithird_party/miniz
           -Ithird_party/llama/common -Wall -Wextra -Wpedantic -Werror "${BUNDLE_RPATH[@]}")
# 静态页嵌入:编译生成器并重新生成 src/api/static_gen.inc。生成器输出是确定性的,
# 内容未变不会重写文件;static_gen.inc 是生成物,不入库(.gitignore),此处按需重新生成。
# api 与 launcher 目标并行时会同时需要生成器:编译走 tmp+mv,避免并发写坏。
ensure_gen_static_inc() {
  if [ ! -x build/gen_static_inc ] || [ tools/pipeline/gen_static_inc.cpp -nt build/gen_static_inc ]; then
    echo "[Generating] build/gen_static_inc"
    "$CXX" -O2 -std=c++17 tools/pipeline/gen_static_inc.cpp -o "build/gen_static_inc.tmp.$BASHPID" \
      && mv -f "build/gen_static_inc.tmp.$BASHPID" build/gen_static_inc || return 1
  fi
}
# 图标源文件全仓唯一(src/launch_win.ico / src/apple-touch-icon.png)，
# 各静态目录经 --map 嵌入同一份，不在源目录里放复制品。
gen_static_inc() {
  ensure_gen_static_inc || return 1
  echo "[Generating] src/api/static_gen.inc"
  ./build/gen_static_inc src/api/static src/api/static_gen.inc \
    --map=favicon.ico=src/launch_win.ico --map=apple-touch-icon.png=src/apple-touch-icon.png
}
gen_launcher_static_inc() {
  ensure_gen_static_inc || return 1
  echo "[Generating] src/launcher_static_gen.inc"
  ./build/gen_static_inc src/launcher_static src/launcher_static_gen.inc \
    --map=favicon.ico=src/launch_win.ico --map=apple-touch-icon.png=src/apple-touch-icon.png
}
# tokenizer/chat_template 由 CLI 与服务器共用,每个目标须显式列出源文件
# (否则 main.cpp 会与 CLI 的 main 冲突)。
build_api() {
  gen_static_inc || return 1
  # miniz 是 C：单独按 C 编译，避免 g++/clang++ 按 C++ 语义处理 .c。
  local objdir=build/.api-obj
  mkdir -p "$objdir"
  local m
  for m in miniz miniz_tdef miniz_tinfl miniz_zip; do
    "$CXX" -O2 -x c -Ithird_party/miniz -c "third_party/miniz/$m.c" \
      -o "$objdir/$m.o" || return 1
  done
  compile build/qwenox-api 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/http.cpp src/api/engine_client.cpp src/api/tokenizer.cpp \
    src/api/chat_template.cpp "${JINJA_SRCS[@]}" src/api/json_py.cpp src/api/toolparse.cpp \
    src/api/vision.cpp src/api/reqstat.cpp src/api/reqstat_read.cpp \
    src/api/power.cpp src/api/engine_sup.cpp src/api/snap_cuts.cpp \
    src/api/reqlog.cpp src/api/eventlog.cpp src/api/diagpack.cpp "$objdir"/miniz.o "$objdir"/miniz_tdef.o \
    "$objdir"/miniz_tinfl.o "$objdir"/miniz_zip.o \
    src/api/main.cpp -lpng -ljpeg -lwebp -lpthread || return 1
  compile build/tok_cli 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/tokenizer.cpp src/api/tok_cli.cpp || return 1
  compile build/tpl_cli 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/chat_template.cpp "${JINJA_SRCS[@]}" src/api/json_py.cpp src/api/tpl_cli.cpp || return 1
  compile build/eng_cli 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/engine_client.cpp src/api/tokenizer.cpp src/api/eng_cli.cpp || return 1
}

build_api_tests() {
  compile build/http_selftest 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/http.cpp src/api/http_selftest.cpp -lpthread || return 1
  compile build/engine_host_test 8 120 "$CXX" "${API_FLAGS[@]}" \
    tools/pipeline/engine_host_test.cpp || return 1
  compile build/toolparse_test 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/toolparse.cpp src/api/json_py.cpp src/api/toolparse_test.cpp || return 1
  compile build/snap_cuts_test 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/snap_cuts.cpp src/api/chat_template.cpp "${JINJA_SRCS[@]}" src/api/json_py.cpp \
    src/api/tokenizer.cpp src/api/vision.cpp src/api/snap_cuts_test.cpp \
    -lpng -ljpeg -lwebp -lpthread || return 1
  compile build/inject_test 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/chat_template.cpp "${JINJA_SRCS[@]}" src/api/json_py.cpp src/api/tokenizer.cpp \
    src/api/vision.cpp src/api/inject_test.cpp -lpng -ljpeg -lwebp -lpthread || return 1
  compile build/vision_test 8 120 "$CXX" "${API_FLAGS[@]}" \
    src/api/vision.cpp src/api/tokenizer.cpp src/api/vision_test.cpp \
    -lpng -ljpeg -lwebp -lpthread || return 1
}

build_settings() {
  # 跨平台终端设置工具：只编辑 service.conf，不依赖 HIP/ROCm 或 ncurses。
  compile qwenox-settings 1 60 "$CXX" -O2 -std=c++17 \
    -Wall -Wextra -Wpedantic -Werror src/settings_tui.cpp -pthread
}

build_launcher() {
  # 网页启动器 launcher_settings：API/引擎之前的配置+启动前端
  # （127.0.0.1:8729）。静态页 src/launcher_static/ 经 gen_static_inc 嵌入；
  # 复用 src/api 的 http.cpp。纯主机 C++，不依赖 HIP/ROCm。
  gen_launcher_static_inc || return 1
  compile launcher_settings 1 60 "$CXX" -O2 -std=c++17 \
    -Wall -Wextra -Wpedantic -Werror "${VER_FLAGS[@]}" -Ithird_party \
    src/launcher_settings.cpp src/api/http.cpp -pthread
}

build_test() {
  build_api_tests || return 1
  run 1 30 bash tools/pipeline/service_processes_test.sh || return 1
  run 1 30 python3 tools/pipeline/cvec_config_test.py --bash "$BASH" || return 1
  run 8 180 python3 tools/gguf/gguf_i4r_embed_test.py --cxx "$CXX" || return 1
  run 8 180 python3 tools/kv/kv_admission_test.py --cxx "$CXX" || return 1
  run 8 180 python3 tools/kv/kv_page_test.py --cxx "$CXX" || return 1
  # ktest.cu 内嵌 qwenox.cpp（含 qxbench），需要 tokenizer / chat_template 符号；
  # 与 build_engine 同规则编译主机对象后一并链接。
  compile_engine_host_objs || return 1
  compile build/ktest 8 600 "$HIPCC" -O3 -Werror --offload-arch="$GPU_ARCH" \
    "${NPU_FLAGS[@]}" -I src/engine tools/pipeline/ktest.cu "${ENGINE_HOST_XLINK[@]}" \
    -lrocblas -lhipblaslt "${NPU_LINK[@]}" "${BUNDLE_RPATH[@]}" || return 1
}

case "$TARGET" in
  engine)
    build_engine
    (( ! BUNDLE_RUNTIME )) || bundle_gpu_runtime "build/$ENGINE_NAME"
    ;;
  bench)
    echo "[Notice] bench is now integrated into the engine: build/$ENGINE_NAME --bench (this target is an alias for engine)"
    build_engine
    (( ! BUNDLE_RUNTIME )) || bundle_gpu_runtime "build/$ENGINE_NAME"
    ;;
  api)
    build_api
    (( ! BUNDLE_RUNTIME )) || bundle_api_runtime build/qwenox-api
    ;;
  api-tests)
    build_api_tests
    ;;
  settings)
    build_settings
    ;;
  launcher)
    build_launcher
    ;;
  test)
    build_test
    if (( BUNDLE_RUNTIME )); then
      bundle_gpu_runtime build/ktest
      rocblas_db="$ROOT/build/lib/rocblas/library"
      hipblaslt_db="$ROOT/build/lib/hipblaslt/library"
      [[ ! -d "$rocblas_db/$GPU_ARCH" ]] || rocblas_db="$rocblas_db/$GPU_ARCH"
      [[ ! -d "$hipblaslt_db/$GPU_ARCH" ]] || hipblaslt_db="$hipblaslt_db/$GPU_ARCH"
      run 8 600 env \
        "LD_LIBRARY_PATH=$ROOT/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        "ROCBLAS_TENSILE_LIBPATH=$rocblas_db" \
        "HIPBLASLT_TENSILE_LIBPATH=$hipblaslt_db" \
        build/ktest
    else
      run 8 600 build/ktest
    fi
    ;;
  all)
    pids=()
    build_engine & pids+=($!)
    build_api    & pids+=($!)
    build_settings & pids+=($!)
    build_launcher & pids+=($!)
    fail=0
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
    [[ "$fail" == 0 ]] || { echo '[Failed] See compiler output above' >&2; exit 1; }
    if (( BUNDLE_RUNTIME )); then
      bundle_gpu_runtime "build/$ENGINE_NAME"
      bundle_api_runtime build/qwenox-api
    fi
    ;;
esac
if (( BUNDLE_RUNTIME )); then
  printf 'GPU_ARCH=%s\n' "$GPU_ARCH" >build/bundled-runtime.conf
  echo '[Done] Distribution artifacts and private runtime libraries are in build/'
else
  # 仅在本轮编译成功后清理旧分发库，避免编译失败破坏上次可用产物。
  rm -rf -- build/lib
  rm -f -- build/bundled-runtime.conf
  echo '[Done] Build outputs are in build/ (using system runtime libraries)'
fi
