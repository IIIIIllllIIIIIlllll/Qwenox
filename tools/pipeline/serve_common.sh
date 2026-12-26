# start_hgn.sh / start_gguf.sh 的公共部分（由启动器 source，不单独运行）。
# 启动器依次：
#   serve_init "$@"       参数、service.conf、随包运行库、数值与编译产物检查
#   need 说明 路径 [提示]  登记本格式需要的权重文件，缺失的在 serve_run 里一次性列出
#   设 FORMAT / MAIN_MODEL / MODEL_ARGS / VISION / MISSING_HINT，需要时 export QWENOX_GGUF_*
#   serve_run             tokenizer、端口、进程、内存检查，生产环境变量，--check 或启动
# 调用前需已设置 ROOT（项目根目录，已 cd 进去）和 LAUNCHER（启动器文件名）。

fail() { echo "错误：$*" >&2; exit 1; }

MISSING=()
need() {
  [[ -f "$2" && -r "$2" ]] || MISSING+=("$1：$2${3:+（$3）}")
}

serve_init() {
  local usage="用法：bash $LAUNCHER [--check]"
  [[ $# -le 1 ]] || fail "$usage"
  case "${1:-}" in
    -h|--help) echo "$usage；--check 只检查配置，Ctrl+C 停止服务。"; exit 0 ;;
    '') CHECK=0 ;;
    --check) CHECK=1 ;;
    *) fail "$usage" ;;
  esac
  source "$ROOT/service.conf"
  ENGINE_HOST="${ENGINE_HOST:-127.0.0.1}"
  # 旧版 service.conf 没有这几项时的缺省值（与 service.conf 相同）
  QSA_INDEXER_BUDGET="${QSA_INDEXER_BUDGET:-0}"
  [[ "$QSA_INDEXER_BUDGET" =~ ^(0|4096)$ ]] || fail 'QSA_INDEXER_BUDGET 只允许 0 或 4096'
  local budget=2048
  if [[ "$QSA_INDEXER_BUDGET" == 4096 ]]; then budget=4096; fi
  export QWENOX_INDEXER_BUDGET="${QWENOX_INDEXER_BUDGET:-$budget}"
  [[ "$QWENOX_INDEXER_BUDGET" =~ ^(2048|4096)$ ]] || fail 'QWENOX_INDEXER_BUDGET 只允许 2048 或 4096'
  KV_PAGED="${KV_PAGED:-1}"
  KV_TYPE="${KV_TYPE:-bf16}"
  MTP_KV_TYPE="${MTP_KV_TYPE:-bf16}"
  # MTP 投机草稿总开关：0 = 导出 QWENOX_NOSPEC=1，引擎完全不跑 MTP 草稿轮
  # （chain 退化为纯 ngram 轮 + 串行，见 51_host_cfg.inc 的 chain_mtp/use_spec）。
  # 引擎只查 QWENOX_NOSPEC 的存在性，用户已 export 的值不覆盖（同名环境变量优先）。
  MTP="${MTP:-1}"
  if (( ! MTP )); then export QWENOX_NOSPEC="${QWENOX_NOSPEC:-1}"; fi
  # n-gram 草稿轮开关：0 = 导出 QWENOX_DRAFTER=mtp，chain 不跑 ngram 轮、只留
  # MTP 轮（引擎 env_default_drafter 返回 -1 走 use_spec 纯 MTP 投机循环）。
  # PLE n-gram 表照常映射，只是不用于起草。NGRAM=0 + MTP=0 语义自洽：
  # DRAFTER=mtp + NOSPEC=1 → use_spec 被 NOSPEC 关掉 → 纯串行解码。
  # 引擎只查 QWENOX_DRAFTER 的存在性，用户已 export 的值不覆盖（同名环境变量优先）。
  NGRAM="${NGRAM:-1}"
  if (( ! NGRAM )); then export QWENOX_DRAFTER="${QWENOX_DRAFTER:-mtp}"; fi
  # 控制向量（CVEC，见 docs/CVEC.md）：留空 = 关闭。
  CVEC="${CVEC-}"
  CVEC_MODE="${CVEC_MODE:-project}"
  CVEC_SCALE="${CVEC_SCALE:-1.0}"
  CVEC_LAYERS="${CVEC_LAYERS:-4 44}"
  KV_POOL_TOKENS="${KV_POOL_TOKENS:-0}"
  PARALLEL="${PARALLEL:-1}"
  CONC_PREFILL_CHUNK="${CONC_PREFILL_CHUNK:-8192}"
  PREFILL_CHUNK="${PREFILL_CHUNK:-0}"
  MAX_IMAGES="${MAX_IMAGES:-8}"
  ROPE_FACTOR="${ROPE_FACTOR:-1}"
  ROPE_ORIGINAL_CTX="${ROPE_ORIGINAL_CTX:-262144}"
  ROPE_BETA_FAST="${ROPE_BETA_FAST:-32}"
  ROPE_BETA_SLOW="${ROPE_BETA_SLOW:-1}"
  ROPE_ATTN_SCALE="${ROPE_ATTN_SCALE:-0}"
  if [[ -f "$ROOT/build/bundled-runtime.conf" ]]; then
    # --bundle 产物优先使用随包库；新版 kernel db 的环境变量须指向 gfx 子目录。
    [[ -d "$ROOT/build/lib" ]] || fail '缺少 build/lib，请重新运行 bash build.sh --bundle'
    local GPU_ARCH rocblas_db hipblaslt_db
    source "$ROOT/build/bundled-runtime.conf"
    [[ "$GPU_ARCH" =~ ^gfx[0-9A-Za-z]+$ ]] || fail 'bundled-runtime.conf 中的 GPU_ARCH 无效'
    rocblas_db="$ROOT/build/lib/rocblas/library"
    hipblaslt_db="$ROOT/build/lib/hipblaslt/library"
    [[ ! -d "$rocblas_db/$GPU_ARCH" ]] || rocblas_db="$rocblas_db/$GPU_ARCH"
    [[ ! -d "$hipblaslt_db/$GPU_ARCH" ]] || hipblaslt_db="$hipblaslt_db/$GPU_ARCH"
    export LD_LIBRARY_PATH="$ROOT/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export ROCBLAS_TENSILE_LIBPATH="$rocblas_db"
    export HIPBLASLT_TENSILE_LIBPATH="$hipblaslt_db"
    [[ -d "$ROCBLAS_TENSILE_LIBPATH" && -d "$HIPBLASLT_TENSILE_LIBPATH" ]] || \
      fail '缺少 rocBLAS/hipBLASLt kernel db，请重新运行 bash build.sh --bundle'
    local pattern
    for pattern in 'libamdhip64.so.*' 'librocblas.so.*' 'libhipblaslt.so.*' \
                   'libpng16.so.*' 'libjpeg.so.*' 'libwebp.so.*'; do
      compgen -G "$ROOT/build/lib/$pattern" >/dev/null || \
        fail "缺少随包运行库：$pattern，请重新运行 bash build.sh --bundle"
    done
  fi
  local key value cmd
  [[ "$ENGINE_HOST" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || fail 'ENGINE_HOST 必须是 IPv4 地址'
  local engine_octets octet
  IFS=. read -r -a engine_octets <<< "$ENGINE_HOST"
  for octet in "${engine_octets[@]}"; do
    [[ "$octet" =~ ^(0|[1-9][0-9]{0,2})$ ]] && (( 10#$octet <= 255 )) || fail 'ENGINE_HOST 必须是 IPv4 地址'
  done
  for key in ENGINE_PORT API_PORT MAX_CONTEXT MEMORY_CAP_GB MIN_AVAILABLE_GB START_TIMEOUT STALL_TIMEOUT ROPE_ORIGINAL_CTX; do
    value="${!key}"
    [[ "$value" =~ ^[1-9][0-9]*$ && ${#value} -le 8 ]] || fail "$key 必须为正整数"
  done
  for key in KVSNAP_MAX_GB RCKPT_MAX KV_POOL_TOKENS MTP_GAMMA CONC_PREFILL_CHUNK PREFILL_CHUNK; do
    value="${!key}"
    [[ "$value" =~ ^(0|[1-9][0-9]*)$ && ${#value} -le 8 ]] || fail "$key 必须为非负整数"
  done
  [[ "$PLE_URING" =~ ^[01]$ ]] || fail 'PLE_URING 必须为 0 或 1'
  [[ "$KV_TYPE" == bf16 || "$KV_TYPE" == fp16 || "$KV_TYPE" == q8 || "$KV_TYPE" == nvfp4 ]] || fail "KV_TYPE must be bf16, fp16, q8 or nvfp4"
  [[ "$MTP_KV_TYPE" == bf16 || "$MTP_KV_TYPE" == fp16 || "$MTP_KV_TYPE" == q8 ]] || fail "MTP_KV_TYPE must be bf16, fp16 or q8"
  # 控制向量：只在启用（CVEC 非空）时校验模式/scale/层区间，关闭时不理会残留参数。
  if [[ -n "$CVEC" ]]; then
    [[ "$CVEC_MODE" == project || "$CVEC_MODE" == add ]] || fail 'CVEC_MODE 只允许 project 或 add'
    [[ "$CVEC_SCALE" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail 'CVEC_SCALE 必须为正小数'
    awk "BEGIN { exit !($CVEC_SCALE > 0) }" || fail 'CVEC_SCALE 必须大于 0'
    read -r cvec_lo cvec_hi <<< "${CVEC_LAYERS//,/ }"
    [[ "$cvec_lo" =~ ^[1-9][0-9]?$ && "$cvec_hi" =~ ^[1-9][0-9]?$ ]] || \
      fail 'CVEC_LAYERS 必须为 "<起> <止>" 两个正整数'
    (( cvec_lo >= 1 && cvec_hi >= cvec_lo && cvec_hi <= 47 )) || \
      fail "CVEC_LAYERS 范围为 1–47 且起<=止（当前 $cvec_lo..$cvec_hi）"
  fi
  [[ "$KV_PAGED" =~ ^[01]$ ]] || fail 'KV_PAGED 必须为 0 或 1'
  [[ "$MTP" =~ ^[01]$ ]] || fail 'MTP 必须为 0 或 1'
  [[ "$NGRAM" =~ ^[01]$ ]] || fail 'NGRAM 必须为 0 或 1'
  [[ "$PARALLEL" =~ ^[1-8]$ ]] || fail 'PARALLEL 范围为 1–8'
  [[ "${MOE_A4:-0}" =~ ^[0-3]$ ]] || fail 'MOE_A4 范围为 0–3'
  ROUTER_Q8="${ROUTER_Q8:-0}"
  [[ "$ROUTER_Q8" =~ ^[01]$ ]] || fail 'ROUTER_Q8 必须为 0 或 1'
  [[ "${GGUF_DENSE_Q6:-0}" =~ ^[01]$ ]] || fail 'GGUF_DENSE_Q6 必须为 0 或 1'
  [[ "$MAX_IMAGES" =~ ^[1-9][0-9]*$ && "$MAX_IMAGES" -le 256 ]] || fail 'MAX_IMAGES 范围为 1–256'
  [[ "$ROPE_FACTOR" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail 'ROPE_FACTOR 必须为非负小数'
  [[ "$ROPE_BETA_FAST" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail 'ROPE_BETA_FAST 必须为非负小数'
  [[ "$ROPE_BETA_SLOW" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail 'ROPE_BETA_SLOW 必须为非负小数'
  [[ "$ROPE_ATTN_SCALE" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail 'ROPE_ATTN_SCALE 必须为非负小数'
  awk "BEGIN { exit !($ROPE_FACTOR >= 1 && $ROPE_BETA_FAST > 0 && $ROPE_BETA_SLOW > 0 && $ROPE_ATTN_SCALE >= 0) }" || \
    fail 'ROPE_FACTOR 必须 >=1，beta 必须 >0，ROPE_ATTN_SCALE 必须 >=0'
  # GGUF 模型的原生上下文以权重文件元数据为准（与引擎 gguf_cfg_apply 一致）：
  # ROPE_ORIGINAL_CTX 仍是默认值 262144 时，按 GGUF context_length 做下面两项检查，
  # 避免原生 1M 的 Qwen4-35B 被误判为超出 262144。
  local rope_original_ctx_eff="$ROPE_ORIGINAL_CTX"
  if [[ "$LAUNCHER" == start_gguf.sh && "$ROPE_ORIGINAL_CTX" == 262144 && -n "${GGUF_FILE:-}" && -r "$GGUF_FILE" ]] && \
     command -v python3 >/dev/null 2>&1; then
    local gguf_ctx
    gguf_ctx=$(python3 "$ROOT/tools/pipeline/gguf_native_ctx.py" "$GGUF_FILE" 2>/dev/null || true)
    [[ "$gguf_ctx" =~ ^[1-9][0-9]*$ && "$gguf_ctx" != 262144 ]] && rope_original_ctx_eff="$gguf_ctx"
  fi
  # 单条上限不得超出位置编码范围（与引擎 52_main.inc 的校验一致）：YaRN 开启时
  # MAX_CONTEXT 上限 = ROPE_FACTOR × ROPE_ORIGINAL_CTX；想给并发备更多 KV，
  # 用 KV_POOL_TOKENS 扩大共享池，不要拉伸 MAX_CONTEXT。
  awk "BEGIN { exit !($ROPE_FACTOR <= 1 || $MAX_CONTEXT <= $ROPE_FACTOR * $rope_original_ctx_eff) }" || \
    fail "MAX_CONTEXT=$MAX_CONTEXT 超出 YaRN 上限 ROPE_FACTOR×ROPE_ORIGINAL_CTX；调小 MAX_CONTEXT 或调大 ROPE_FACTOR（并发容量用 KV_POOL_TOKENS 扩）"
  awk "BEGIN { exit !($ROPE_FACTOR > 1 || $MAX_CONTEXT <= $rope_original_ctx_eff) }" || \
    echo "警告：ROPE_FACTOR=1 且 MAX_CONTEXT=$MAX_CONTEXT 超过原生 $rope_original_ctx_eff，超出部分的位置编码未验证（需要时请设 ROPE_FACTOR）" >&2
  (( PARALLEL == 1 || KV_PAGED )) || fail 'PARALLEL>1 需要 KV_PAGED=1'
  (( ENGINE_PORT <= 65535 && API_PORT <= 65535 && ENGINE_PORT != API_PORT )) || fail '端口必须为不同的 1–65535 整数'
  (( MTP_GAMMA <= 8 )) || fail 'MTP_GAMMA 范围为 0–8（0=引擎按模式自选：greedy 4；采样由置信门规划）'
  for cmd in flock ss systemctl stat awk setsid; do command -v "$cmd" >/dev/null || fail "缺少命令：$cmd"; done
  systemctl --user show-environment >/dev/null || fail 'systemd 用户会话不可用，请通过普通用户 SSH 登录运行'
  [[ -x build/qwenox-engine && -x build/qwenox-api ]] || fail '缺少编译产物，请先运行 bash build.sh'
  # 权重格式只由启动器决定：外部残留的 QWENOX_GGUF* 一律清掉，GGUF 启动器再按 service.conf 导出。
  unset QWENOX_GGUF QWENOX_GGUF_DENSE QWENOX_GGUF_MTP QWENOX_GGUF_MTP_EXPERTS QWENOX_GGUF_PLE QWENOX_GGUF_DENSE_FILTER QWENOX_GGUF_DENSE_Q6 QWENOX_GGUF_NATIVE
}

serve_run() {
  # GGUF 权重（或以 .gguf 作为 NGRAM_FILE / MTP_FILE 叠加）的词表内嵌在 GGUF 元数据里
  if [[ "$FORMAT" != GGUF && "${NGRAM_FILE:-}" != *.gguf && "${MTP_FILE:-}" != *.gguf ]]; then
    need tokenizer "$TOKENIZER_DIR/tokenizer.json" 'hgn 权重用；GGUF 用内嵌词表'
  fi
  [[ -z "$CVEC" ]] || need cvec "$CVEC" 'refusal projection 控制向量；不需要时留空'
  if (( ${#MISSING[@]} )); then
    {
      echo "错误：$LAUNCHER（$FORMAT 权重）缺少以下文件："
      printf '  %s\n' "${MISSING[@]}"
      echo "$MISSING_HINT"
      echo '路径在 service.conf 中配置（MODEL_DIR 默认为项目下的 ./models），同名环境变量优先。'
    } >&2
    exit 1
  fi
  local port processes available
  for port in "$ENGINE_PORT" "$API_PORT"; do
    [[ -z "$(ss -H -ltn "sport = :$port")" ]] || fail "端口 $port 已被占用"
  done
  source "$ROOT/tools/pipeline/service_processes.sh"
  if processes="$(running_service_processes)"; then
    fail "已有引擎或 API 进程，请先停止：$processes"
  fi
  available="$(awk '/MemAvailable:/{print int($2/1048576)}' /proc/meminfo)"
  (( available >= MIN_AVAILABLE_GB )) || fail "可用内存 ${available} GiB，要求至少 ${MIN_AVAILABLE_GB} GiB"
  # Existing production options; no closed-source modules or experimental paths.
  # （放在 --check 之前：--check 会打印这些变量，验证脚本据此复现生产环境）
  export QWENOX_KV_TYPE="$KV_TYPE"
  export QWENOX_MTP_KV_TYPE="$MTP_KV_TYPE"
  # 控制向量（CVEC）：留空时清掉外部残留，其余参数只在开启时导出。
  unset QWENOX_CVEC QWENOX_CVEC_MODE QWENOX_CVEC_SCALE QWENOX_CVEC_LAYERS
  if [[ -n "$CVEC" ]]; then
    export QWENOX_CVEC="$CVEC" QWENOX_CVEC_MODE="$CVEC_MODE" \
           QWENOX_CVEC_SCALE="$CVEC_SCALE" QWENOX_CVEC_LAYERS="$CVEC_LAYERS"
  else
    unset QWENOX_CVEC_DIR QWENOX_CVEC_PROBE
  fi
  # 自写 WMMA dense GEMM（Phase 3g）：8K +2%、32K +3%，对拍 8049 token 仅尾部分歧 4 个。
  #export QWENOX_PROF=1        # 临时诊断：每个 prefill chunk 打印 ple_host/ple_wait 等耗时
  # GDN 融合持久化 kernel（Phase 3c）：intra+strip 全融合、ws 不落 DRAM，kernel 3.34×，
  # 8K +5.7%、32K +4.4%，ids 对拍 8054 token 0 分歧。与 QWENOX_GDN_PIPE2 互斥（fused 优先）。
  # 32768: 32K prompt 单 chunk 实测 +7.4%（1155 vs 1076 tok/s）；65536 超内存 PSI 上限。
  # 32768性能最佳但是吃的显存太多，8192吃的最少但是性能最差，16384折中一下，性能损失不大，吃的显存更少
  # service.conf 的 PREFILL_CHUNK>0 时优先（同名环境变量再优先于 conf），否则 16384。
  if (( PREFILL_CHUNK > 0 )); then
    export QWENOX_PREFILL_CHUNK="$PREFILL_CHUNK"
  else
    export QWENOX_PREFILL_CHUNK=16384
  fi
  # 并发（D1a）：引擎 serve 且 QWENOX_PARALLEL>1 时用这个分段代替上面的 16384。prefill 只在
  # 层间让出 GPU，32K prompt 时别的会话最长卡顿 16384 约 0.8–1.4 s、8192 约 0.6 s，
  # 单独 PP 不变（09-29 d1a 验证）。由引擎判断并发，离线工具（pp_prod/kld 等复用这些 ENV）不受影响。
  unset QWENOX_CONC_PREFILL_CHUNK
  if (( CONC_PREFILL_CHUNK > 0 )); then export QWENOX_CONC_PREFILL_CHUNK="$CONC_PREFILL_CHUNK"; fi
  if (( KVSNAP_MAX_GB )); then export QWENOX_KVSNAP=1; else export QWENOX_KVSNAP=0; fi
  # PLE io_uring 聚集由 service.conf 的 PLE_URING 控制；引擎只查 QWENOX_PLE_URING
  # 的存在性（设 0 也会开），故 0 时必须不导出。
  if (( PLE_URING )); then export QWENOX_PLE_URING=1; fi
  export QWENOX_KVSNAP_MAX_GB="$KVSNAP_MAX_GB"
  # KVSNAP_DIR 留空时不动 QWENOX_KVSNAP_DIR（引擎默认 data/kvsnap，外部指定照常生效）
  if [[ -n "${KVSNAP_DIR:-}" ]]; then export QWENOX_KVSNAP_DIR="${KVSNAP_DIR%/}/qwenox-kvsnap"; fi
  export QWENOX_RCKPT_MAX="$RCKPT_MAX"
  # 分页 KV（A5 起默认开启）。引擎按 atoi 解析，0 即关闭；这里仍然只在开启时导出，
  # 并清掉外部环境里可能残留的值，保证 service.conf 说了算。
  unset QWENOX_KV_PAGED QWENOX_KV_POOL_TOKENS
  if (( KV_PAGED )); then
    export QWENOX_KV_PAGED=1
    if (( KV_POOL_TOKENS )); then export QWENOX_KV_POOL_TOKENS="$KV_POOL_TOKENS"; fi
  fi
  export QWENOX_PARALLEL="$PARALLEL"
  # VIZ=1：运行时可视化埋点（GET /viz，页面 /viz-live，见 docs/VIZ.md）
  if (( ${VIZ:-0} )); then export QWENOX_VIZ=1; else unset QWENOX_VIZ; fi
  # MOE_A4=1–3：prefill MoE 4-bit 激活（int4 WMMA，见 service.conf）
  if (( ${MOE_A4:-0} )); then export QWENOX_MOE_A4="$MOE_A4"; else unset QWENOX_MOE_A4; fi
  export QWENOX_ROUTER_Q8="$ROUTER_Q8"
  # GGUF_DENSE_Q6=1：GGUF 加载时 dense 权重重压缩为 q6g64（见 service.conf）
  if (( ${GGUF_DENSE_Q6:-0} )); then export QWENOX_GGUF_DENSE_Q6=1; else unset QWENOX_GGUF_DENSE_Q6; fi
  export QWENOX_API_MAX_IMAGES="$MAX_IMAGES"
  export QWENOX_ROPE_FACTOR="$ROPE_FACTOR"
  export QWENOX_ROPE_ORIGINAL_CTX="$ROPE_ORIGINAL_CTX"
  export QWENOX_ROPE_BETA_FAST="$ROPE_BETA_FAST"
  export QWENOX_ROPE_BETA_SLOW="$ROPE_BETA_SLOW"
  export QWENOX_ROPE_ATTN_SCALE="$ROPE_ATTN_SCALE"
  # --serve reads QWENOX_SPEC_GAMMA; --gamma is for offline --spec-gen.
  # MTP_GAMMA=0：不导出，引擎按请求模式自选（greedy 4；采样由置信门规划，默认 0.95,0.98）。
  if (( MTP_GAMMA > 0 )); then export QWENOX_SPEC_GAMMA="$MTP_GAMMA"; fi
  local engine_connect_host="$ENGINE_HOST"
  if [[ "$engine_connect_host" == 0.0.0.0 ]]; then engine_connect_host=127.0.0.1; fi
  local engine=("$ROOT/build/qwenox-engine" "${MODEL_ARGS[@]}" --serve --host "$ENGINE_HOST" --port "$ENGINE_PORT" --maxctx "$MAX_CONTEXT")
  [[ -z "$VISION" ]] || engine+=(--vision-tower "$VISION")

  echo "项目：$ROOT"
  echo "权重：$FORMAT，$MAIN_MODEL"
  echo "配置：${MAX_CONTEXT} 上下文，MTP gamma=$([[ $MTP_GAMMA == 0 ]] && echo 'auto（greedy 4 / 采样置信门）' || echo "$MTP_GAMMA")，engine ${ENGINE_HOST}:${ENGINE_PORT}，API ${API_HOST}:${API_PORT}"
  if (( KV_PAGED )); then
    echo "KV：分页，页池 $(( (KV_POOL_TOKENS > MAX_CONTEXT ? KV_POOL_TOKENS : MAX_CONTEXT) )) token（${PARALLEL} 路并发共享），RAM 检查点 ${RCKPT_MAX} 个"
  else
    echo "KV：不分页（KV_PAGED=0）"
  fi
  if [[ -n "$CVEC" ]]; then
    echo "控制向量：$CVEC（$CVEC_MODE，层 $CVEC_LAYERS，scale $CVEC_SCALE）"
  fi
  if (( PARALLEL > 1 && CONC_PREFILL_CHUNK > 0 )); then
    local conc=$CONC_PREFILL_CHUNK
    (( conc > QWENOX_PREFILL_CHUNK )) && conc=$QWENOX_PREFILL_CHUNK
    echo "prefill 分段：${conc}（并发，取 CONC_PREFILL_CHUNK 与单路 ${QWENOX_PREFILL_CHUNK} 的较小值）"
  fi
  if (( CHECK )); then
    # 机器可读：引擎环境变量与命令行（pp_prod.sh 等解析这两段）
    env | grep '^QWENOX_' | sort | sed 's/^/ENV /'
    printf 'CMD'; printf ' %q' "${engine[@]}"; echo
    echo '检查通过；没有启动引擎或 API。'
    exit 0
  fi

  mkdir -p logs
  exec 9>logs/.service.lock
  flock -n 9 || fail '本目录已有启动脚本在运行'
  exec 8>"${XDG_RUNTIME_DIR:-/run/user/$UID}/hgn-work.lock"
  flock -n 8 || fail '另一个 Qwenox 编译或启动任务正在运行'
  RUN_LOG_DIR="logs/$(date +%Y%m%d-%H%M%S)-$$"
  mkdir "$RUN_LOG_DIR"
  ENGINE_LOG="$RUN_LOG_DIR/engine.log"
  API_LOG="$RUN_LOG_DIR/api.log"
  engine_pid=''
  api_pid=''
  scope=''
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP

  echo "加载模型中，日志：$ENGINE_LOG；Ctrl+C 停止。"
  setsid bash tools/pipeline/run_capped.sh "$MEMORY_CAP_GB" -- "${engine[@]}" >"$ENGINE_LOG" 2>&1 9>&- 8>&- &
  engine_pid=$!
  scope="capped-${engine_pid}.scope"

  local begin=$SECONDS last_progress=$SECONDS previous='' current result
  until grep -q 'serve: listening' "$ENGINE_LOG"; do
    kill -0 "$engine_pid" 2>/dev/null || { tail -n 15 "$ENGINE_LOG" >&2; fail '引擎提前退出'; }
    (( SECONDS - begin < START_TIMEOUT )) || fail "引擎启动超过 ${START_TIMEOUT} 秒，查看 $ENGINE_LOG"
    current="$(progress_stamp)"
    if [[ "$current" != "$previous" ]]; then previous="$current"; last_progress=$SECONDS; fi
    (( SECONDS - last_progress < STALL_TIMEOUT )) || fail "加载停滞 ${STALL_TIMEOUT} 秒，查看 $ENGINE_LOG"
    sleep 1
  done
  kill -0 "$engine_pid" 2>/dev/null || fail '引擎已退出'
  local api_tokenizer="$TOKENIZER_DIR"
  if [[ "$FORMAT" == GGUF ]]; then
    api_tokenizer="$MAIN_MODEL"
  elif [[ "${NGRAM_FILE:-}" == *.gguf ]]; then
    api_tokenizer="$NGRAM_FILE"
  elif [[ "${MTP_FILE:-}" == *.gguf ]]; then
    api_tokenizer="$MTP_FILE"
  fi
  "$ROOT/build/qwenox-api" --tokenizer "$api_tokenizer" \
    --engine "$engine_connect_host:$ENGINE_PORT" --host "$API_HOST" \
    --port "$API_PORT" --context "$MAX_CONTEXT" >"$API_LOG" 2>&1 9>&- 8>&- &
  api_pid=$!
  begin=$SECONDS
  until [[ -n "$(ss -H -ltn "sport = :$API_PORT")" ]]; do
    kill -0 "$engine_pid" 2>/dev/null || fail '引擎已退出'
    kill -0 "$api_pid" 2>/dev/null || { tail -n 15 "$API_LOG" >&2; fail 'API 提前退出'; }
    (( SECONDS - begin < 15 )) || fail "API 启动超时，查看 $API_LOG"
    sleep 0.2
  done
  echo "服务已就绪：http://${API_HOST}:${API_PORT}/v1（0.0.0.0 表示监听所有网卡）"
  echo "日志：$RUN_LOG_DIR；Ctrl+C 同时停止 API 和引擎。"
  if wait -n "$engine_pid" "$api_pid"; then
    result=0
  else
    result=$?
  fi
  # 引擎先退出：打诊断包（崩溃报告在 logs/crash，日志在本次运行目录）
  if ! kill -0 "$engine_pid" 2>/dev/null; then collect_diag "引擎意外退出（退出码 $result）" "$result"; fi
  (( result != 0 )) || fail '服务进程意外结束'
  echo "服务进程退出（$result），查看 $RUN_LOG_DIR" >&2
  exit "$result"
}

# 诊断包：build/qwenox-api --collect-diag（不监听端口），路径打印给用户
collect_diag() {  # $1 = 原因  $2 = 退出码
  [[ -x "$ROOT/build/qwenox-api" ]] || return 0
  local p
  p="$(timeout 120 "$ROOT/build/qwenox-api" --collect-diag --diag-engine-log "$ENGINE_LOG" \
        --diag-api-log "$API_LOG" --diag-reason "$1" --diag-exit-code "$2" 2>/dev/null)" || return 0
  [[ -n "$p" ]] && echo "诊断包：$p（出问题时把这个 zip 发给开发者）" >&2
  return 0
}

cleanup() {
  local result=$?
  trap - EXIT INT TERM HUP
  # Stop only the scope created by this invocation, including GPU descendants.
  if [[ -n "$api_pid" ]]; then kill -TERM "$api_pid" 2>/dev/null || true; fi
  # setsid makes the wrapper and its children our private process group. This
  # also handles interruption before systemd has finished creating the scope.
  if [[ -n "$engine_pid" ]]; then kill -TERM -- "-$engine_pid" 2>/dev/null || true; fi
  if [[ -n "$scope" ]]; then
    timeout -k 2 8 systemctl --user stop "$scope" >/dev/null 2>&1 || \
      systemctl --user kill --signal=KILL "$scope" >/dev/null 2>&1 || true
  fi
  if [[ -n "$engine_pid" ]]; then kill -KILL -- "-$engine_pid" 2>/dev/null || true; fi
  if [[ -n "$api_pid" ]]; then
    for _ in {1..20}; do kill -0 "$api_pid" 2>/dev/null || break; sleep 0.1; done
    kill -KILL "$api_pid" 2>/dev/null || true
    wait "$api_pid" 2>/dev/null || true
  fi
  if [[ -n "$engine_pid" ]]; then wait "$engine_pid" 2>/dev/null || true; fi
  echo "本次服务已停止。日志：$RUN_LOG_DIR"
  exit "$result"
}

# Track actual engine I/O and GPU allocation as well as log output while loading.
progress_stamp() {
  local cg pid f
  stat -c %s "$ENGINE_LOG"
  cg="$(systemctl --user show "$scope" -p ControlGroup --value 2>/dev/null || true)"
  if [[ -n "$cg" && -r "/sys/fs/cgroup$cg/cgroup.procs" ]]; then
    while read -r pid; do
      awk '/^(rchar|wchar|read_bytes|write_bytes):/{print}' "/proc/$pid/io" 2>/dev/null || true
    done <"/sys/fs/cgroup$cg/cgroup.procs"
  fi
  for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
    [[ ! -r "$f" ]] || cat "$f"
  done
}
