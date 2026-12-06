#!/usr/bin/env bash
# Windows (TheRock) build entry point: counterpart to Linux build.sh, with outputs in build/.
#
# Usage:
#   bash build_win.sh            # Build all artifacts: engine (including --bench), API, root launcher, and settings tools
#   bash build_win.sh bench      # bench is integrated into the engine: qwenox-engine-win.exe --bench (alias for engine)
#   bash build_win.sh api        # OpenAI HTTP frontend -> build/qwenox-win.exe
#                                #   (GUI tray app: API server + web console + engine start/stop)
#   bash build_win.sh launcher   # Minimal root launcher -> ./start_win.exe (double-click to launch the API)
#   bash build_win.sh settings   # Root GUI settings tool -> ./settings_win.exe (configure/check without starting services)
#   bash build_win.sh settings-tui # Cross-platform terminal settings tool -> ./qwenox-settings.exe
#   bash build_win.sh test       # Build build/ktest-win.exe and run kernel unit tests
#   bash build_win.sh vision-test # CPU-only image decoding regression; no model loaded
#   QWENOX_ENGINE_OUT=build/qwenox-engine-candidate.exe bash build_win.sh engine
#   QWENOX_API_OUT=build/qwenox-webp-candidate.exe bash build_win.sh api
#                                # Build standalone candidate engine/API without overwriting the running default exe
#   QWENOX_LTO_PARTITIONS=8 bash build_win.sh engine
#                                # Full LTO parallel code-generation partitions; default min(nproc,16), 1 for serial
#   QWENOX_SPLIT_TU=0 bash build_win.sh engine
#                                # 回退单 TU 编译（默认 1：4 个 GPU kernel TU 与主机
#                                #   主干并行编译，.o 增量复用）
#   bash build_win.sh npu        # NPU 检测工具（仅 Windows）→ build/npucheck-win.exe
#                                #   （GUI）+ build/npuio.exe + build/gpuload.exe；
#                                #   XRT 头/def 与 xclbin/insts 不进仓库，默认取自
#                                #   ~/npuprobe（NPUASSETS=/path 覆盖），缺资产时该
#                                #   目标报错，但不影响 all
# engine/test 默认不编入 NPU；显式 QWENOX_BUILD_NPU=1 且资产齐全时才编入
# （-DQWENOX_NPU=1；运行时还需 QWENOX_NPU=1 才启用）。
#
# 前置：TheRock 多架构包（默认 C:\therock-dist-windows-multiarch-10.0.0\...，
# 可用 THEROCK=/path 覆盖）；GPU_ARCH 默认 gfx1151。
#
# 脚本同时准备好运行环境（只需做一次，之后重复运行为幂等跳过）：
# - winlibs 暂存：hipcc 的 -l<name> 解析找 <name>.lib；TheRock 的 hipBLASLt
#   只有 libhipblaslt.dll.a —— 改名暂存一份（lld-link 直接吃 .dll.a 内容）。
# - 运行依赖 DLL 复制到 exe 旁（屏蔽 System32 里 HIP SDK 7.2 的旧 DLL）;
#   origami.dll 是 libhipblaslt.dll 的静态依赖（lld 的 "?" 报错不点名它）。
# - rocBLAS/hipBLASLt kernel db junction：rocBLAS 按 <exe目录>/rocblas/library
#   找 db（缺主索引 TensileLibrary.dat 时回退扫描 gfx1151/ 分片目录，目录必须
#   能枚举），TheRock 的 db 实际在 bin/rocblas/library —— mklink /J 免管理员。
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
TR="${THEROCK:-/c/therock-dist-windows-gfx1151-10.1.0}"
HIPCC="$TR/bin/hipcc.exe"
# hipcc 会读 HIP_PATH 定位 clang（实测指向坏路径直接编译失败；指向 HIP SDK 7.2
# 时靠布局差异侥幸回退自定位，不该依赖）。强制 HIP_PATH 指向 TheRock，屏蔽机器
# 上其他 HIP/ROCm 安装（SDK 6.4/7.1/7.2 会设 HIP_PATH/HIP_PATH_64/HIP_PATH_72）。
# ROCM_PATH 则必须不设：clang 看到它会去 $ROCM_PATH/amdgcn/bitcode 找设备库，
# 而 TheRock 的设备库在 lib/llvm/amdgcn/bitcode，靠 clang 自定位才找得到。
TR_WIN="$(cygpath -w "$TR")"
export HIP_PATH="$TR_WIN"
unset ROCM_PATH HIP_PATH_64 HIP_PATH_71 HIP_PATH_72
GPU_ARCH="${GPU_ARCH:-gfx1151}"
TARGET="${1:-all}"
[[ "$TARGET" == all || "$TARGET" == engine || "$TARGET" == bench || "$TARGET" == api || "$TARGET" == launcher || "$TARGET" == settings || "$TARGET" == settings-tui || "$TARGET" == test || "$TARGET" == vision-test || "$TARGET" == npu ]] || { sed -n '2,18p' "$0" >&2; exit 2; }

# HIP 工具链/winlibs/kernel db 只服务 engine/bench/test；api 与 launcher 是纯主机 C++，
# 在没有本机 gfx 分片 kernel db 的机器上（如只部署 API 的机器）也应能编译。
NEED_HIP=0
[[ "$TARGET" == all || "$TARGET" == engine || "$TARGET" == bench || "$TARGET" == test || "$TARGET" == npu ]] && NEED_HIP=1
[[ "$NEED_HIP" == 0 || -x "$HIPCC" ]] || { echo "TheRock hipcc not found: $HIPCC (set THEROCK=...)" >&2; exit 1; }

# 版本号：唯一来源是根目录 VERSION（见 src/version.h）。宏值不带引号，
# 由 version.h 字符串化——hipcc.exe 转发参数时会吃掉引号。
QWENOX_VER="$(tr -d ' \r\n' < VERSION 2>/dev/null || true)"
[[ "$QWENOX_VER" =~ ^[0-9A-Za-z.-]+$ ]] || { echo "VERSION file is missing or invalid (expected a value like 0.0.8)" >&2; exit 1; }
QWENOX_GITREV="$(git rev-parse --short=7 HEAD 2>/dev/null || echo nogit)"
VER_FLAGS=(-DQWENOX_VERSION_RAW="$QWENOX_VER" -DQWENOX_GIT_RAW="$QWENOX_GITREV")
echo "[Version] $QWENOX_VER ($QWENOX_GITREV)"

mkdir -p build
# MSVC 运行时（微软官方可再分发），覆盖没装 VC++ Redistributable 的裸机
for d in msvcp140.dll vcruntime140.dll vcruntime140_1.dll; do
  [[ -f "build/$d" ]] || cp "/c/windows/System32/$d" build/
done

if [[ "$NEED_HIP" == 1 ]]; then
mkdir -p build/winlibs
[[ -f build/winlibs/rocblas.lib ]]   || cp "$TR/lib/rocblas.lib" build/winlibs/
[[ -f build/winlibs/amdhip64.lib ]]  || cp "$TR/lib/amdhip64.lib" build/winlibs/
[[ -f build/winlibs/hipblaslt.lib ]] || cp "$TR/lib/libhipblaslt.dll.a" build/winlibs/hipblaslt.lib

for d in amdhip64_7.dll rocm_kpack.dll amd_comgr.dll rocblas.dll libhipblaslt.dll origami.dll; do
  [[ -f "build/$d" ]] || cp "$TR/bin/$d" build/
done

# kernel db 拷真身而非 junction：rocBLAS 按 <exe目录>/rocblas/library 找 db
# （缺主索引 TensileLibrary.dat 时回退枚举 gfx<arch>/ 分片目录，目录必须能
# 枚举）。只拷本机架构分片（rocblas 17M + hipblaslt 13M；全架构是 703M+530M）。
# 拷完 build/ 即自包含：目标机器无需安装 TheRock/ROCm 运行库，拷走即用。
for d in rocblas hipblaslt; do
  [[ ! -L "build/$d" ]] || rm "build/$d"  # 旧版 junction：删链接换真身
  if [[ ! -d "build/$d/library/$GPU_ARCH" ]]; then
    mkdir -p "build/$d/library"
    cp -r "$TR/bin/$d/library/$GPU_ARCH" "build/$d/library/" \
      || { echo "Failed to copy kernel db: $TR/bin/$d/library/$GPU_ARCH" >&2; exit 1; }
    echo "[db] Copied build/$d/library/$GPU_ARCH"
  fi
done
# rocBLAS 顶层另有按 arch 命名的 fallback 分片（KB 级），一并带上
for f in "$TR/bin/rocblas/library/"*"$GPU_ARCH"*; do
  [[ -f "$f" ]] || continue
  b="$(basename "$f")"
  [[ -f "build/rocblas/library/$b" ]] || cp "$f" build/rocblas/library/
done
fi  # NEED_HIP

# TheRock 默认对 HIP 设备代码做 Full LTO。整模块优化仍是串行的，但
# --lto-partitions 可把后续代码生成分到多个 worker；16 在 32 核机器上实测优于
# 32，也避免 all 同时编译 engine/API 时过度超额订阅。
CPU_COUNT="$(nproc 2>/dev/null || echo 16)"
[[ "$CPU_COUNT" =~ ^[1-9][0-9]*$ ]] || CPU_COUNT=16
DEFAULT_LTO_PARTITIONS=$((CPU_COUNT < 16 ? CPU_COUNT : 16))
LTO_PARTITIONS="${QWENOX_LTO_PARTITIONS:-$DEFAULT_LTO_PARTITIONS}"
[[ "$LTO_PARTITIONS" =~ ^[1-9][0-9]*$ ]] || {
  echo "QWENOX_LTO_PARTITIONS must be a positive integer (1 for serial)" >&2; exit 2;
}
HIP_LTO_FLAGS=(-Xoffload-linker "--lto-partitions=$LTO_PARTITIONS")
if (( NEED_HIP )) && [[ "$TARGET" != npu ]]; then
  echo "[Parallel] HIP Full LTO code-generation partitions: $LTO_PARTITIONS"
fi

# _CRT_NONSTDC_NO_DEPRECATE：屏蔽 MSVC 头文件对 strdup 等 POSIX 名的
# deprecated 标记（_CRT_NONSTDC_DEPRECATE → __declspec(deprecated)）。
COMPILE_FLAGS=(-O3 -std=c++17 --offload-arch="$GPU_ARCH" "${HIP_LTO_FLAGS[@]}"
               -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE "${VER_FLAGS[@]}"
               -I"$TR/include")
FLAGS=("${COMPILE_FLAGS[@]}" -Lbuild/winlibs -lrocblas -lhipblaslt)

# ---- NPU 卸载（QWENOX_NPU，仅 Windows）-------------------------------------
# 默认不编入。显式 QWENOX_BUILD_NPU=1 且检测到 XRT 资产（默认 ~/npuprobe，
# NPUASSETS 覆盖）才给 engine/test 加 -DQWENOX_NPU=1；运行时 QWENOX_NPU=1
# 才启用，同一份二进制可 A/B。xrt_coreutil.dll 走 delay-load，没装 NPU 驱动的机器照常运行。
NPU_FLAGS=()
NPU_LINK=()
npu_assets_ok() {  # $1=资产目录（XRT 头/def + xclbin/insts）
    [[ -d "$1/xrtinc" && -f "$1/xrt_coreutil.def" &&
       -f "$1/npu/final_4096x2560x1024_128x64x128.xclbin" &&
       -f "$1/npu/insts_4096x2560x1024_128x64x128.txt" ]]
}
ensure_xrt_lib() {  # $1=资产目录；由 xrt_coreutil.def 生成导入库
    [[ -f build/winlibs/xrt_coreutil.lib ]] && return 0
    local LLVMLIB="$TR/lib/llvm/bin/llvm-lib.exe"
    [[ -x "$LLVMLIB" ]] || LLVMLIB="/c/Program Files/AMD/ROCm/7.2/bin/llvm-lib.exe"
    "$LLVMLIB" /def:"$(cygpath -w "$1/xrt_coreutil.def")" /machine:x64 \
      /out:"$(cygpath -w "$ROOT/build/winlibs")\\xrt_coreutil.lib" >/dev/null \
      || { echo "llvm-lib failed to generate xrt_coreutil.lib" >&2; return 1; }
    echo "[Generating] build/winlibs/xrt_coreutil.lib"
}
gen_npu_bins() {  # $1=资产目录；内嵌 NPU 设备二进制（~900KB 源文本，增量生成）
    local XCLBIN="$1/npu/final_4096x2560x1024_128x64x128.xclbin"
    local INSTS="$1/npu/insts_4096x2560x1024_128x64x128.txt"
    local INC=build/npu_bins.inc
    [[ -f "$INC" && ! "$XCLBIN" -nt "$INC" && ! "$INSTS" -nt "$INC" ]] && return 0
    echo "[Generating] $INC (embedding xclbin+insts)"
    {
      echo "// generated by build_win.sh -- embedded NPU device binaries"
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
if [[ "$NEED_HIP" == 1 && "${QWENOX_BUILD_NPU:-0}" == 1 ]]; then
    NA="${NPUASSETS:-$HOME/npuprobe}"
    if npu_assets_ok "$NA" && ensure_xrt_lib "$NA" && gen_npu_bins "$NA"; then
        NPU_FLAGS=(-DQWENOX_NPU=1 -I"$(cygpath -w "$NA/xrtinc")"
                   -I"$(cygpath -w "$ROOT/build")")
        NPU_LINK=(-Xlinker build/winlibs/xrt_coreutil.lib
                  -Xlinker -delayload:xrt_coreutil.dll -Xlinker delayimp.lib)
        echo "[NPU] Enabling NPU in engine/test (set QWENOX_NPU=1 at runtime; excluded by default)"
    fi
fi

# 并行执行若干 build_* 函数（仅用于相互无依赖的目标）：每个后台跑，输出先
# 收进 build/.log-<fn>.txt，结束后按序回放；失败目标回放大尾巴并汇总非零返回。
run_parallel() {
    local fns=("$@") pids=() i fail=0
    for fn in "${fns[@]}"; do
        "$fn" >"build/.log-$fn.txt" 2>&1 &
        pids+=($!)
    done
    for i in "${!fns[@]}"; do
        if wait "${pids[$i]}"; then
            cat "build/.log-${fns[$i]}.txt"
        else
            fail=1
            echo "[Failed] ${fns[$i]}; end of log:" >&2
            tail -25 "build/.log-${fns[$i]}.txt" >&2
        fi
        rm -f "build/.log-${fns[$i]}.txt"
    done
    (( fail == 0 ))
}

# 调试符号（PDB）：崩溃时的 minidump / 崩溃报告里的 "模块+偏移" 要靠同一次编译的
# PDB 才能还原成函数名和源码行。只给主机代码加 -g（-Xarch_host；GPU kernel 不受
# 影响，主机代码生成也不变），链接时 /DEBUG 生成 build/<exe 名>.pdb，并显式保留
# /OPT:REF,ICF（/DEBUG 默认会关掉它们；写成大写 -OPT:：hipcc 的 clang-linker-wrapper
# 会把小写 -opt:ref 拆成 "-o pt:ref"）。PDB 不进用户分发包，发版时用
# tools/pipeline/pack_symbols_win.sh 另存。QWENOX_PDB=0 不生成。
PDB_ON=1
[[ "${QWENOX_PDB:-1}" == 0 ]] && PDB_ON=0
pdb_link() {  # $1 = pdb 路径；输出链接器参数（逐行）
    (( PDB_ON )) || return 0
    printf '%s\n' -Xlinker -DEBUG -Xlinker "-PDB:$1" -Xlinker -OPT:REF -Xlinker -OPT:ICF
}

# tokenizer / chat_template / jinja 是纯 host 代码，单独用 clang++ 编译成对象
# （--bench 的 decode 基准用）；不要放进 hipcc 的 TU（Linux 上 clang 23 + libstdc++
# 会在 nlohmann get<int>() 报错）。
ENGINE_HOST_SRCS=(src/api/tokenizer.cpp src/api/chat_template.cpp src/api/json_py.cpp
                  src/api/jinja_template.cpp third_party/llama/common/unicode.cpp
                  third_party/llama/common/jinja/lexer.cpp third_party/llama/common/jinja/parser.cpp
                  third_party/llama/common/jinja/runtime.cpp third_party/llama/common/jinja/string.cpp
                  third_party/llama/common/jinja/value.cpp)
ENGINE_HOST_XLINK=()

compile_engine_host_objs() {
    local tok_cxx="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$tok_cxx" ]] || { echo "TheRock clang++ not found: $tok_cxx" >&2; return 1; }
    mkdir -p build/.engine-obj
    ENGINE_HOST_XLINK=()
    local pids=() srcs=() s obj
    for s in "${ENGINE_HOST_SRCS[@]}"; do
      obj="build/.engine-obj/host_${s//\//_}.o"
      ENGINE_HOST_XLINK+=(-Xlinker "$obj")
      if [[ -f "$obj" && ! "$s" -nt "$obj" \
            && ! src/api/tokenizer.h -nt "$obj" \
            && ! src/api/chat_template.h -nt "$obj" \
            && ! src/api/jinja_template.h -nt "$obj" \
            && ! src/api/json_py.h -nt "$obj" ]]; then
        continue
      fi
      "$tok_cxx" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE \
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
    local out="${QWENOX_ENGINE_OUT:-build/qwenox-engine-win.exe}"
    echo "[Compiling] $out"
    local dbg=()
    (( PDB_ON )) && dbg=(-Xarch_host -g -Xarch_host -gcodeview)
    local tok_cxx="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$tok_cxx" ]] || { echo "TheRock clang++ not found: $tok_cxx" >&2; return 1; }
    local pdbl=()
    mapfile -t pdbl < <(pdb_link "${out%.exe}.pdb")
    mkres "$(basename "$out")" "Qwenox Inference Engine" Qwenox.Engine 0
    local resx=()
    [[ ${#RES[@]} -gt 0 ]] && resx=(-Xlinker "${RES[0]}")
    compile_engine_host_objs || return 1
    if [[ "${QWENOX_SPLIT_TU:-1}" == 1 ]]; then
      # 多 TU 并行编译：GPU kernel 拆成独立 .hip TU（无 -fgpu-rdc，
      # 各 TU 独立做设备 Full LTO），与 qwenox.cpp 主机主干并行编译后链接。
      # 增量：.o 比其依赖源文件新则跳过该 TU。
      local stamp=build/.engine-obj/.flags-stamp
      local cur="${QWENOX_VER}|${QWENOX_GITREV}|split"
      if [[ ! -f "$stamp" || "$(cat "$stamp" 2>/dev/null)" != "$cur" ]]; then
        rm -f build/.engine-obj/qwenox.o build/.engine-obj/tu_*.o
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
      local pids=() launched=() i fail=0
      for i in "${!names[@]}"; do
        local name="${names[$i]}" src="${srcs[$i]}"
        local obj="build/.engine-obj/$name.o" log="build/.engine-obj/$name.log"
        # qwenox.o 是纯主机 C++（clang++ 单 pass）；其余 15 个是独立 GPU .hip TU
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
            extra=(-DQWENOX_SPLIT_TU=1 ${NPU_FLAGS[@]+"${NPU_FLAGS[@]}"}) ;;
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
                       extra+=(${NPU_FLAGS[@]+"${NPU_FLAGS[@]}"}) ;;
        esac
        local stale=0 d
        for d in "${deps[@]}"; do [[ ! -f "$obj" || "$d" -nt "$obj" ]] && { stale=1; break; }; done
        if (( ! stale )); then
          echo "[Skipped] $name (incremental)"
          continue
        fi
        if [[ "$name" == qwenox ]]; then
          local host_dbg=()
          (( PDB_ON )) && host_dbg=(-g -gcodeview)
          "$tok_cxx" -O3 -std=c++17 -D__HIP_PLATFORM_AMD__ \
            -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE "${VER_FLAGS[@]}" \
            -I"$TR/include" ${host_dbg[@]+"${host_dbg[@]}"} ${extra[@]+"${extra[@]}"} \
            -c "$src" -o "$obj.tmp" >"$log" 2>&1 && mv -f "$obj.tmp" "$obj" &
        else
          "$HIPCC" "${COMPILE_FLAGS[@]}" ${dbg[@]+"${dbg[@]}"} ${extra[@]+"${extra[@]}"} \
            -c "$src" -o "$obj.tmp" >"$log" 2>&1 && mv -f "$obj.tmp" "$obj" &
        fi
        pids+=($!)
        launched+=("$i")
      done
      local j
      for j in "${!launched[@]}"; do
        i="${launched[$j]}"
        if wait "${pids[$j]}"; then
          cat "build/.engine-obj/${names[$i]}.log"
        else
          fail=1
          echo "  [Failed] ${names[$i]}:" >&2
          tail -25 "build/.engine-obj/${names[$i]}.log" >&2
        fi
      done
      [[ $fail == 0 ]] || return 1
      local objs=()
      for name in "${names[@]}"; do objs+=("build/.engine-obj/$name.o"); done
      "$HIPCC" -O3 -std=c++17 --offload-arch="$GPU_ARCH" -Lbuild/winlibs -lrocblas -lhipblaslt \
        "${objs[@]}" \
        "${ENGINE_HOST_XLINK[@]}" \
        ${NPU_LINK[@]+"${NPU_LINK[@]}"} ${pdbl[@]+"${pdbl[@]}"} ${resx[@]+"${resx[@]}"} \
        -o "$out.tmp" && mv -f "$out.tmp" "$out"
    else
      # 单 TU 回退（QWENOX_SPLIT_TU=0）：先编到临时文件再原子替换，编译失败
      # 保留上次成功的二进制（对齐 Linux build.sh）
      "$HIPCC" "${FLAGS[@]}" ${dbg[@]+"${dbg[@]}"} ${NPU_FLAGS[@]+"${NPU_FLAGS[@]}"} src/engine/qwenox.cpp \
        -o "$out.tmp" "${ENGINE_HOST_XLINK[@]}" \
        ${NPU_LINK[@]+"${NPU_LINK[@]}"} ${pdbl[@]+"${pdbl[@]}"} ${resx[@]+"${resx[@]}"} \
        && mv -f "$out.tmp" "$out"
    fi
}

# 静态页嵌入：编译生成器并重新生成 src/api/static_gen.inc（复用调用方设好的 CXX）。
# 生成器输出是确定性的，内容未变不会重写文件；static_gen.inc 是生成物，
# 不入库（.gitignore），此处按需重新生成。
# api 与 launcher 目标并行时会同时需要生成器：编译走 tmp+mv，避免并发写坏。
ensure_gen_static_inc() {
    [[ -x build/gen_static_inc.exe && ! tools/pipeline/gen_static_inc.cpp -nt build/gen_static_inc.exe ]] || {
        echo "[Compiling] build/gen_static_inc.exe"
        "$CXX" -O2 -std=c++17 tools/pipeline/gen_static_inc.cpp -o "build/gen_static_inc.exe.tmp.$$" \
            && mv -f "build/gen_static_inc.exe.tmp.$$" build/gen_static_inc.exe || exit 1
    }
}

gen_static_inc() {
    ensure_gen_static_inc
    echo "[Generating] src/api/static_gen.inc"
    ./build/gen_static_inc.exe src/api/static src/api/static_gen.inc \
      --map=favicon.ico=src/launch_win.ico --map=apple-touch-icon.png=src/apple-touch-icon.png || exit 1
}

# launcher_settings 的静态页嵌入：同一生成器，来源 src/launcher_static/。
gen_launcher_static_inc() {
    ensure_gen_static_inc
    echo "[Generating] src/launcher_static_gen.inc"
    ./build/gen_static_inc.exe src/launcher_static src/launcher_static_gen.inc \
      --map=favicon.ico=src/launch_win.ico --map=apple-touch-icon.png=src/apple-touch-icon.png || exit 1
}

# GUI 子系统链接选项（托盘/入口程序，双击不出控制台）；入口仍是 main()。
# 链接器选项用 - 前缀：Git Bash 会把 / 开头的参数当路径改写。
GUI_LDFLAGS=()
gui_ldflags() {
    [[ ${#GUI_LDFLAGS[@]} -gt 0 ]] && return
    if "$CXX" -dumpmachine | grep -q msvc; then
      GUI_LDFLAGS=(-Xlinker -subsystem:windows -Xlinker -entry:mainCRTStartup)
    else
      GUI_LDFLAGS=(-mwindows)
    fi
}

# 固定官方源码与校验值，只构建解码静态库；缓存和许可文件均在 build/。
prepare_webp() {
    local version=1.6.0
    local sha=e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564
    local url="https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-$version.tar.gz"
    local archive="$ROOT/build/deps/libwebp-$version.tar.gz"
    local src="$ROOT/build/deps/libwebp-$version"
    local cc="$TR/lib/llvm/bin/clang-cl.exe"
    local cmake="${CMAKE:-cmake}" ninja="${NINJA:-ninja}" rc='' mt='' f
    if ! command -v "$cmake" >/dev/null 2>&1; then
        cmake='/c/Program Files/CMake/bin/cmake.exe'
    fi
    if ! command -v "$ninja" >/dev/null 2>&1; then
        local vswhere='/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe'
        local vs
        vs="$("$vswhere" -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 \
              -property installationPath | tr -d '\r')"
        ninja="$(cygpath -u "$vs")/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
    fi
    for f in '/c/Program Files (x86)/Windows Kits/10/bin/'*/x64/rc.exe; do
        [[ ! -x "$f" ]] || rc="$f"
    done
    [[ -z "$rc" ]] || mt="${rc%/*}/mt.exe"
    for f in "$cmake" "$ninja" "$cc" "$rc" "$mt"; do
        command -v "$f" >/dev/null 2>&1 || {
            echo "Missing WebP build tool: $f (CMake, Ninja, TheRock, and Windows SDK are required)" >&2
            return 1
        }
    done
    cmake="$(command -v "$cmake")"
    ninja="$(command -v "$ninja")"
    mkdir -p "$ROOT/build/deps"
    if [[ ! -f "$archive" ]]; then
        curl --fail --location --retry 2 --connect-timeout 20 --max-time 180 \
          "$url" -o "$archive.tmp" && mv "$archive.tmp" "$archive" || return 1
    fi
    printf '%s  %s\n' "$sha" "$archive" | sha256sum -c - || return 1
    tar -xzf "$archive" -C "$ROOT/build/deps"
    local tool_id
    tool_id="$(printf '%s\n' "$(cygpath -m "$TR")" "$("$cc" --version)" | sha256sum)"
    local out="$ROOT/build/deps/webp-$version-x64-mt-${tool_id:0:12}"
    local opts=() feature
    for feature in ANIM_UTILS CWEBP DWEBP GIF2WEBP IMG2WEBP VWEBP WEBPINFO LIBWEBPMUX WEBPMUX EXTRAS; do
        opts+=("-DWEBP_BUILD_${feature}=OFF")
    done
    "$cmake" -S "$(cygpath -m "$src")" -B "$(cygpath -m "$out")" -G Ninja \
      "-DCMAKE_MAKE_PROGRAM=$(cygpath -m "$ninja")" \
      "-DCMAKE_C_COMPILER=$(cygpath -m "$cc")" \
      "-DCMAKE_LINKER=$(cygpath -m "$TR/lib/llvm/bin/lld-link.exe")" \
      "-DCMAKE_AR=$(cygpath -m "$TR/lib/llvm/bin/llvm-lib.exe")" \
      "-DCMAKE_RC_COMPILER=$(cygpath -m "$rc")" "-DCMAKE_MT=$(cygpath -m "$mt")" \
      -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DWEBP_LINK_STATIC=ON "${opts[@]}"
    "$cmake" --build "$(cygpath -m "$out")" --target webpdecoder --parallel
    WEBP_INCLUDE="$(cygpath -m "$src/src")"
    WEBP_LIB="$(cygpath -m "$out/libwebpdecoder.lib")"
    [[ -f "$out/libwebpdecoder.lib" ]] || { echo 'WebP static decoder library not found' >&2; return 1; }
    local notices="$ROOT/build/third-party-licenses/libwebp"
    mkdir -p "$notices"
    cp "$src/COPYING" "$src/PATENTS" "$src/AUTHORS" "$notices/"
    printf 'libwebp %s\nSource: %s\nSHA-256: %s\nStatic decoder; Release x64 /MT\n' \
      "$version" "$url" "$sha" > "$notices/SOURCE.txt"
}

build_api() {
    # OpenAI HTTP 前端：纯主机 C++，用 TheRock 自带 clang++（不拖 HIP 依赖）。
    # PNG/JPEG 走 stb_image，WebP 静态链接 libwebp，零新增 DLL。
    # Windows 上是 GUI 子系统托盘程序（默认无控制台，--console 恢复），
    # 取代旧 start_win.exe 启动器的生态位：托盘菜单/网页 #/engine 启停引擎。
    # 16 个 TU 互相独立，多核并行编译后一次链接。
    CXX="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$CXX" ]] || { echo "TheRock clang++ not found: $CXX" >&2; exit 1; }
    prepare_webp
    local api_out="${QWENOX_API_OUT:-build/qwenox-win.exe}"
    gen_static_inc
    gui_ldflags
    mkres "$(basename "$api_out")" "Qwenox API Server" Qwenox.Tray 1
    echo "[Compiling] $api_out (API + Jinja engine, static WebP)"
    local srcs=(http engine_client tokenizer chat_template jinja_template json_py toolparse vision
                reqstat reqstat_read power engine_sup tray_win snap_cuts reqlog eventlog diagpack main)
    local jinja_srcs=(third_party/llama/common/unicode.cpp
                      third_party/llama/common/jinja/lexer.cpp
                      third_party/llama/common/jinja/parser.cpp
                      third_party/llama/common/jinja/runtime.cpp
                      third_party/llama/common/jinja/string.cpp
                      third_party/llama/common/jinja/value.cpp)
    local dbg=() pdbl=()
    if (( PDB_ON )); then
      dbg=(-g)
      "$CXX" -dumpmachine | grep -q msvc && { dbg+=(-gcodeview); mapfile -t pdbl < <(pdb_link "${api_out%.exe}.pdb"); }
    fi
    local objdir=build/.api-obj
    mkdir -p "$objdir"
    # miniz 是 C：单独按 C 编译，别让 clang++ 按 C++ 语义处理。
    local m
    for m in miniz miniz_tdef miniz_tinfl miniz_zip; do
        "$CXX" -O2 -x c -D_CRT_SECURE_NO_WARNINGS -Ithird_party/miniz \
          -c "third_party/miniz/$m.c" -o "$objdir/$m.o" >"$objdir/$m.log" 2>&1 || {
            echo "  [Failed] third_party/miniz/$m.c:" >&2
            tail -15 "$objdir/$m.log" >&2
            exit 1
        }
    done
    local pids=() s i fail=0
    for s in "${srcs[@]}"; do
        "$CXX" -O2 -std=c++17 ${dbg[@]+"${dbg[@]}"} -D_CRT_SECURE_NO_WARNINGS "${VER_FLAGS[@]}" \
          -Isrc/api -Ithird_party -Ithird_party/miniz -Ithird_party/llama/common \
          -I"$TR/include" -I"$WEBP_INCLUDE" \
          -c "src/api/$s.cpp" -o "$objdir/$s.o" >"$objdir/$s.log" 2>&1 &
        pids+=($!)
    done
    for s in "${jinja_srcs[@]}"; do
        local obj="${s//\//_}"
        "$CXX" -O2 -std=c++17 ${dbg[@]+"${dbg[@]}"} -D_CRT_SECURE_NO_WARNINGS "${VER_FLAGS[@]}" \
          -Isrc/api -Ithird_party -Ithird_party/llama/common \
          -c "$s" -o "$objdir/$obj.o" >"$objdir/$obj.log" 2>&1 &
        pids+=($!)
    done
    for i in "${!srcs[@]}"; do
        wait "${pids[$i]}" || { fail=1; echo "  [Failed] ${srcs[$i]}.cpp:" >&2; tail -15 "$objdir/${srcs[$i]}.log" >&2; }
    done
    for i in "${!jinja_srcs[@]}"; do
        local obj="${jinja_srcs[$i]//\//_}"
        local pid_index=$((${#srcs[@]} + i))
        wait "${pids[$pid_index]}" || { fail=1; echo "  [Failed] ${jinja_srcs[$i]}" >&2; tail -15 "$objdir/$obj.log" >&2; }
    done
    [[ $fail == 0 ]] || exit 1
    # wevtapi：诊断包读 Windows 事件日志（diagpack.cpp）
    "$CXX" "$objdir"/*.o "$WEBP_LIB" -lws2_32 -lshell32 -luser32 -lgdi32 -ladvapi32 -lwevtapi \
      "${GUI_LDFLAGS[@]}" ${RES[@]+"${RES[@]}"} ${pdbl[@]+"${pdbl[@]}"} -o "$api_out.tmp"
    mv -f "$api_out.tmp" "$api_out"
}

build_vision_test() {
    CXX="$TR/lib/llvm/bin/clang++.exe"
    prepare_webp
    "$CXX" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -Isrc/api -Ithird_party \
      -I"$WEBP_INCLUDE" src/api/vision_test.cpp src/api/vision.cpp src/api/tokenizer.cpp \
      "$WEBP_LIB" -o build/vision-test-win.exe
    build/vision-test-win.exe --decode-only
}

# exe 资源：VERSIONINFO 版本信息 + 文件图标 + manifest，构建时按目标生成到 build/。
# 版本信息取自 VERSION 文件与 git rev（与 VER_FLAGS 同源）——未签名二进制没有
# 任何版本信息是杀软启发式与 SmartScreen 的强可疑特征，每个 exe 都带完整身份
# （CompanyName/ProductName/FileDescription/版本/OriginalFilename）。manifest 声明
# asInvoker（明确不提权）与 supportedOS(Win10/11)；GUI 目标另带 PerMonitorV2
# （没有 rc 工具时 win_dpi.h / main() 里的运行时 DPI 兜底仍生效）。
# 优先 TheRock 的 llvm-rc，退回 Windows SDK rc.exe；都没有时 RES 为空，调用方
# 退化为无资源编译。结果写入 RES 数组。
mkres() {  # $1=exe 文件名  $2=FileDescription  $3=manifest identity 名  $4=1 时含 DPI 段
    RES=()
    local name="${1%.exe}"
    local v1 v2 v3 _
    IFS=. read -r v1 v2 v3 _ <<< "$QWENOX_VER"
    v1="${v1//[^0-9]/}"; v2="${v2//[^0-9]/}"; v3="${v3//[^0-9]/}"
    local mf="$name.manifest" rc="$name.rc"
    {
      cat <<EOF
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <assemblyIdentity type="win32" name="$3" version="${v1:-0}.${v2:-0}.${v3:-0}.0" processorArchitecture="amd64"/>
  <description>$2</description>
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3">
    <security>
      <requestedPrivileges>
        <requestedExecutionLevel level="asInvoker" uiAccess="false"/>
      </requestedPrivileges>
    </security>
  </trustInfo>
  <compatibility xmlns="urn:schemas-microsoft-com:compatibility.v1">
    <application>
      <!-- {8e0f7a12-...} = Windows 10/11 -->
      <supportedOS Id="{8e0f7a12-bfb3-4fe8-b9a5-48fd50a15a9a}"/>
    </application>
  </compatibility>
EOF
      if [[ "$4" == 1 ]]; then
        cat <<'EOF'
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <dpiAware xmlns="http://schemas.microsoft.com/SMI/2005/WindowsSettings">true/pm</dpiAware>
      <dpiAwareness xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">PerMonitorV2, PerMonitor</dpiAwareness>
    </windowsSettings>
  </application>
EOF
      fi
      echo '</assembly>'
    } > "build/$mf"
    {
      cat <<EOF
1 ICON "../src/launch_win.ico"
1 24 "$mf"
1 VERSIONINFO
FILEVERSION ${v1:-0},${v2:-0},${v3:-0},0
PRODUCTVERSION ${v1:-0},${v2:-0},${v3:-0},0
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904b0"
        BEGIN
            VALUE "CompanyName", "Qwenox Project"
            VALUE "FileDescription", "$2"
            VALUE "FileVersion", "${v1:-0}.${v2:-0}.${v3:-0}.0"
            VALUE "InternalName", "$name"
            VALUE "LegalCopyright", "Qwenox Project"
            VALUE "OriginalFilename", "$1"
            VALUE "ProductName", "Qwenox"
            VALUE "ProductVersion", "$QWENOX_VER ($QWENOX_GITREV)"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x409, 1200
    END
END
EOF
    } > "build/$rc"
    local RC="$TR/lib/llvm/bin/llvm-rc.exe"
    local RCFLAGS=(-no-preprocess)
    if [[ ! -x "$RC" ]]; then
      RC="$(ls "/c/Program Files (x86)/Windows Kits/10/bin"/*/x64/rc.exe 2>/dev/null | sort -V | tail -1)"
      RCFLAGS=()
    fi
    # 在 build/ 内编译：manifest 是同目录生成的（裸文件名引用），图标直接用
    # 仓库唯一源文件 ../src/launch_win.ico，不复制副本。
    if [[ -n "$RC" && -x "$RC" ]] && ( cd build && "$RC" "${RCFLAGS[@]}" -fo "$name.res" "$rc" ); then
      RES=("build/$name.res")
    else
      echo "Note: rc tool unavailable; $1 will be built without version information/icon/manifest" >&2
    fi
}

build_launcher() {
    # 根目录最小入口 start_win.exe：只负责以项目根为工作目录拉起
    # launcher_settings.exe（网页启动器）。旧启动器（配置面板/双进程看守）
    # 已归档到 attic/launcher/，不再编译。
    CXX="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$CXX" ]] || { echo "TheRock clang++ not found: $CXX" >&2; exit 1; }
    gui_ldflags
    mkres start_win.exe "Qwenox Launcher" Qwenox.Launcher 1
    echo "[Compiling] start_win.exe"
    STUB_SRC=(-O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS src/start_stub_win.cpp
              -luser32 -lshell32 "${GUI_LDFLAGS[@]}" -o start_win.exe)
    if ! "$CXX" "${STUB_SRC[@]}" ${RES[@]+"${RES[@]}"}; then
      [[ ${#RES[@]} -gt 0 ]] || exit 1
      echo "Note: linking with icon resources failed; retrying without a file icon" >&2
      "$CXX" "${STUB_SRC[@]}"
    fi

    # launcher_settings.exe：API/引擎之前的网页配置+启动前端（默认
    # 127.0.0.1:8729）。静态页 src/launcher_static/ 用 gen_static_inc 同款
    # 机制嵌入；复用 src/api 的 http.cpp 与 third_party/nlohmann。
    gen_launcher_static_inc
    mkres launcher_settings.exe "Qwenox Web Launcher" Qwenox.WebLauncher 1
    echo "[Compiling] launcher_settings.exe"
    LAUNCHER_SRC=(-O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -I third_party
                  "${VER_FLAGS[@]}"
                  src/launcher_settings.cpp src/api/http.cpp
                  -lws2_32 -luser32 -lshell32 -ladvapi32 -lgdi32 "${GUI_LDFLAGS[@]}" -o launcher_settings.exe)
    if ! "$CXX" "${LAUNCHER_SRC[@]}" ${RES[@]+"${RES[@]}"}; then
      [[ ${#RES[@]} -gt 0 ]] || exit 1
      echo "Note: linking with icon resources failed; retrying without a file icon" >&2
      "$CXX" "${LAUNCHER_SRC[@]}"
    fi
}

build_settings() {
    # 根目录设置工具 settings_win.exe：双击打开配置面板（编辑参数 / 环境检查 /
    # 保存 service.conf），不启动服务。面板代码源自归档的旧启动器
    # （attic/launcher/），纯主机 C++，GUI 子系统。
    CXX="$TR/lib/llvm/bin/clang++.exe"
    [[ -x "$CXX" ]] || { echo "TheRock clang++ not found: $CXX" >&2; exit 1; }
    gui_ldflags
    mkres settings_win.exe "Qwenox Settings" Qwenox.Settings 1
    echo "[Compiling] settings_win.exe"
    SETTINGS_SRC=(-O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS src/settings_win.cpp
                  -lws2_32 -luser32 -lshell32 -lgdi32 -lgdiplus -ldwmapi -luxtheme -lcomdlg32 -lole32
                  "${GUI_LDFLAGS[@]}" -o settings_win.exe)
    if ! "$CXX" "${SETTINGS_SRC[@]}" ${RES[@]+"${RES[@]}"}; then
      [[ ${#RES[@]} -gt 0 ]] || exit 1
      echo "Note: linking with icon resources failed; retrying without a file icon" >&2
      "$CXX" "${SETTINGS_SRC[@]}"
    fi
}

build_settings_tui() {
    # 与 Linux 共用 src/settings_tui.cpp；控制台子系统，无 ncurses/HIP 依赖。
    # 纯主机工具可用 CXX=... 覆盖，未指定时才使用 TheRock 的 clang++。
    if [[ -z "${CXX:-}" ]]; then
      CXX="$TR/lib/llvm/bin/clang++.exe"
      [[ -x "$CXX" ]] || CXX="$TR/bin/clang++.exe"
    fi
    [[ -x "$CXX" ]] || { echo "C++ compiler not found: set CXX=/path/to/clang++ (or configure THEROCK)" >&2; exit 1; }
    echo "[Compiling] qwenox-settings.exe"
    # MinGW ld 吃不了 .res，只有 MSVC 目标（lld-link）才嵌资源
    local resx=()
    if "$CXX" -dumpmachine 2>/dev/null | grep -q msvc; then
      mkres qwenox-settings.exe "Qwenox Settings Console" Qwenox.SettingsConsole 0
      resx=(${RES[@]+"${RES[@]}"})
    fi
    "$CXX" -O2 -std=c++17 -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE \
      src/settings_tui.cpp ${resx[@]+"${resx[@]}"} -o qwenox-settings.exe.tmp \
      && mv -f qwenox-settings.exe.tmp qwenox-settings.exe
}

build_test() {
    python tools/pipeline/cvec_config_test.py --bash "$BASH"
    python tools/gguf/gguf_i4r_embed_test.py --cxx "$TR/lib/llvm/bin/clang++.exe"
    python tools/kv/kv_admission_test.py --cxx "$TR/lib/llvm/bin/clang++.exe"
    python tools/kv/kv_page_test.py --cxx "$TR/lib/llvm/bin/clang++.exe"
    echo "[Compiling] build/ktest-win.exe"
    # ktest.cu 内嵌 qwenox.cpp（含 qxbench），需要 tokenizer / chat_template 符号；
    # 与 build_engine 同规则编译主机对象后一并链接。
    compile_engine_host_objs || exit 1
    "$HIPCC" "${FLAGS[@]}" ${NPU_FLAGS[@]+"${NPU_FLAGS[@]}"} -I src/engine tools/pipeline/ktest.cu \
      -o build/ktest-win.exe "${ENGINE_HOST_XLINK[@]}" ${NPU_LINK[@]+"${NPU_LINK[@]}"}
    echo "[Running] ktest-win (expect ALL PASS at the end)"
    # 行不变性用例覆盖 P=1..48；未设置时生产默认上限是 24，会让 P25..48 全部被拒绝。
    (cd build && HIP_PATH="$TR_WIN" ROCM_PATH="$TR_WIN" QWENOX_GEMVMR_MAXP=48 ./ktest-win.exe)
}

# NPU 检测工具（仅 Windows）：GUI 版 build/npucheck-win.exe（xclbin/insts 内嵌、
# xrt_coreutil.dll delay-load——没装 NPU 驱动也能打开做 BIOS 检查）+ 脚本版用的
# build/npuio.exe / build/gpuload.exe。资产（XRT 2.19 头、xrt_coreutil.def、
# xclbin/insts）不进仓库，默认 ~/npuprobe，NPUASSETS 覆盖。XRT DLL 必须用
# System32 那份（DriverStore 的 shim 拒绝 register_xclbin），故只链导入库。
# 注意 .lib 走 -Xlinker（hipcc 会把 .lib 输入当 HIP 源）；链接器选项用 -
# 前缀（Git Bash 会把 / 开头的参数当路径改写）。
build_npuio() {
    echo "[Compiling] build/npuio.exe"
    "$HIPCC" -O2 -std=c++17 --offload-arch="$GPU_ARCH" -D_CRT_SECURE_NO_WARNINGS \
      -I"$NPU_XRTINC" -Wno-everything -c tools/npuprobe/npuio.hip -o build/npuio.o \
      && "$HIPCC" build/npuio.o -o build/npuio.exe.tmp -Xlinker build/winlibs/xrt_coreutil.lib \
      && mv -f build/npuio.exe.tmp build/npuio.exe || exit 1
}
build_gpuload() {
    echo "[Compiling] build/gpuload.exe"
    "$HIPCC" -O2 -std=c++17 --offload-arch="$GPU_ARCH" -Wno-everything \
      tools/npuprobe/gpuload.hip -o build/gpuload.exe.tmp \
      && mv -f build/gpuload.exe.tmp build/gpuload.exe || exit 1
}
build_npucheck_gui() {
    CXX="$TR/lib/llvm/bin/clang++.exe"  # gui_ldflags 用它判断目标三元组
    [[ -x "$CXX" ]] || { echo "TheRock clang++ not found: $CXX" >&2; exit 1; }
    gui_ldflags
    echo "[Compiling] build/npucheck-win.exe"
    "$HIPCC" -O2 -std=c++17 --offload-arch="$GPU_ARCH" -D_CRT_SECURE_NO_WARNINGS \
      -I"$NPU_XRTINC" -I"$NPU_INCDIR" -Wno-everything \
      -c tools/npucheck/npucheck_win.hip -o build/npucheck_win.o \
      && "$HIPCC" build/npucheck_win.o -o build/npucheck-win.exe.tmp \
         -Xlinker build/winlibs/xrt_coreutil.lib -Xlinker -delayload:xrt_coreutil.dll \
         -Xlinker delayimp.lib -lwevtapi -luser32 -lgdi32 -ladvapi32 "${GUI_LDFLAGS[@]}" \
      && mv -f build/npucheck-win.exe.tmp build/npucheck-win.exe || exit 1
}
build_npu() {
    local NA="${NPUASSETS:-$HOME/npuprobe}"
    npu_assets_ok "$NA" \
      || { echo "XRT assets not found: $NA (xrtinc/, xrt_coreutil.def, and" \
                "xclbin/insts under npu/ are required; set NPUASSETS=...)" >&2; exit 1; }
    ensure_xrt_lib "$NA" || exit 1
    gen_npu_bins "$NA"

    NPU_XRTINC="$(cygpath -w "$NA/xrtinc")"
    NPU_INCDIR="$(cygpath -w "$ROOT/build")"
    run_parallel build_npuio build_gpuload build_npucheck_gui
}

case "$TARGET" in
  all)
    run_parallel build_engine build_api build_launcher build_settings build_settings_tui
    ;;
  engine) build_engine ;;
  bench)
    echo "[Notice] bench is now integrated into the engine: build/qwenox-engine-win.exe --bench (this target is an alias for engine)"
    build_engine
    ;;
  api) build_api ;;
  launcher) build_launcher ;;
  settings) build_settings ;;
  settings-tui) build_settings_tui ;;
  test) build_test ;;
  vision-test) build_vision_test ;;
  npu) build_npu ;;
esac
echo '[Done] Build outputs are in build/; start services with ./start_win.exe (or bash start_win.sh), use ./settings_win.exe for GUI configuration, and ./qwenox-settings.exe for terminal configuration'
