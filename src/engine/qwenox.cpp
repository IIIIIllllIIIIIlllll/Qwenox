// qwenox.cpp — Phase 2: gfx1151 GPU decode path (single-token forward).
// Phase 3a: prefill_batch — batched (GEMM) prefill; QWENOX_NOPREFILLBATCH=1
// falls back to the old per-token forward() loop.
// Phase 3c: k_qsa_flash — batched causal flash attention for prefill;
// QWENOX_QSA_LOOP=1 falls back to the per-token k_qsa_step loop.
// Phase 3b: k_gdn_chunk — chunked (64) GDN prefill, fp32;
// QWENOX_GDN_LOOP=1 falls back to the per-token recurrence loop.
// Phase 3b-split: k_gdn_intra (per chunk-head, state-independent) +
// k_gdn_inter (per-head serial d-tile pass) replace k_gdn_chunk by default;
// QWENOX_GDN_NOSPLIT=1 restores the single-kernel path.
// Phase 3b-strip: k_gdn_inter_strip splits the inter pass into 4 independent
// 32-column S strips per head (grid (4,48), ~25 KiB LDS/block, 2 blocks/CU).
// 32-wide strips quarter the redundant kcd/q/attn2/k DRAM re-reads of the
// original 16-wide version (~1.7x at 32K, bit-identical);
// QWENOX_GDN_NOSTRIP=1 restores k_gdn_inter.
// Phase 3b-pipe2: k_gdn_intra_p2 — fp16-resident WMMA intra, 64 chunks per
// block (2.8x over the fp32 intra at P=8192 in proto; fp16 input rounding,
// not bit-exact); QWENOX_GDN_PIPE2=1 selects it.
// Phase 3d-1: PLE batched prefill (ple_gpu_b); QWENOX_PLE_LOOP=1 falls back
// to the per-token ple_gpu_t loop. MoE fused W4 GEMM (k_moe_w4_up/down read
// Q4C-P codes directly, bf16 v_dot2 with fp32 accumulate); QWENOX_MOE_NAIVE=1
// falls back to grouped GEMV.
// Phase 3f: stable GPU MoE routing and 64-token expert tasks.
// QWENOX_MOE_HOST_ROUTE=1 / QWENOX_MOE_UNTILED=1 restore the respective old paths.
// Sparse prefill stages V in LDS; QWENOX_QSA_GLOBAL_V=1 restores global V reads.
// Prefill GR emits cached BF16 inputs; QWENOX_PREFILL_UNFUSED=1 restores separate kernels.
// MoE prefill passes BF16 activations directly; QWENOX_MOE_FP32_IO=1 restores FP32 staging.
// QSA KV cache stores bf16 (f2bf RNE on write, fp32 reads/compute).
// BF16 KV mode also runs sparse prefill through k_qsa_flash_bf16 (bf16 LDS
// tiles + fdot2 scores); the FP32 sparse path is bit-identical to before.
// The prefill MoE LT path (dequant-to-bf16 + per-expert hipBLASLt GEMM,
// batched-GEMM pipeline; different rounding than the fused W4 kernels) is
// the fallback selected by QWENOX_MOE_Q4W=0; its expert GEMM outputs are
// bf16. Both need GPU routing + deterministic mode.
// QWENOX_MOE_LT_OVL=1 double-buffers the dequant scratch
// and runs the next 4-expert group's dequant on a side stream overlapping
// the current group's GEMMs; event-chained, bit-identical.
// Phase 3g: self-written bf16 WMMA dense GEMM (k_gemm_wmma) for the four
// prefill projection shapes at P >= 1024, always on;
// QWENOX_GEMM_NO_K64=1 / QWENOX_GEMM_RB=1 / QWENOX_GEMM_D9_OLD=1 revert the
// respective variants
// (~37-38 vs ~32 TFLOPS hipBLASLt on N=6144..12288 K=2560; N=2560 K=6144
// ~parity-to-+11%). Different K accumulation order than Tensile (not
// bit-identical).
// Phase 3h: tail-merge — a final prefill remainder of <= QWENOX_PREFILL_TAIL_SLACK
// (default 1024 on Linux, 0 elsewhere) tokens is absorbed into the previous
// chunk instead of running as its own fixed-cost chunk; batch workspace is
// allocated at maxbatch_cap = maxbatch + slack. QWENOX_GDN_WINDOW_CHUNKS now
// also sizes d_gdn_split_ws (was hardcoded 4; window>4 used to be an
// illegal-memory-access bug).
// 2026-09-24: KST=64 k_gemm_wmma variants for (2560,6144)/(320,10240)
// (QWENOX_GEMM_NO_K64=1 reverts); fp32 indexer projection runs a timed-pick
// rocBLAS solution index (QWENOX_IPROJ_SGEMM=1 reverts); MTP indexer scores use
// the trunk's tiled kernel (QWENOX_MTP_INDEX_SGEMM=1 reverts).
// 2026-09-25: hgn q4cp routed-expert prefill (P > 16) runs the LUT-decode F16
// WMMA kernels (parts/27_kernels_moe_lut.inc) by default; QWENOX_MOE_Q4W=0
// restores the old path (bit-identical). While on, the LT path and its
// buffers are disabled. Decode is unchanged.
// --kld-base/--kld-save: llama-perplexity-compatible KL divergence against a
// llama.cpp logits file (parts/48_kld.inc, KLD.md).
// M-RoPE (vision, stage 1b/1c): requests may carry image grid_thw triples
// (CLI --mrope-grid t,h,w / serve GEN suffix MROPE k t h w ...); the host
// expands them to per-token 3-row positions (HF get_rope_index
// semantics) and fills the k_rope_cs cos/sin table with
// the slot-interleaved frequencies; decode adds the request's rope_delta to
// the rope angle position (*d_pos + *d_rdelta). Text-only requests never
// touch the mrope path (delta 0, device-table fill) and are bitwise
// identical to before. QWENOX_MROPE_DUMP=<file> dumps the filled table and
// per-decode-step rope cos/sin (debug; syncs the stream).
// Vision (stage 4): --vision-tower loads the ViT sidecar; GEN requests may
// then carry VIMG k binary patch frames (one per MROPE grid) whose embeds
// are masked-scattered over the image placeholder rows after the embedding
// gather in prefill_chunk (k_img_inject_*, bf16 source). Without the flag
// the engine is text-only and image requests whose placeholders are not
// covered by grid data are rejected, naming the flag).
// All weights (except the 47.7 GiB PLE table) are memcpy'd into one 68 GiB
// hipMalloc arena at startup (4 threads + pinned staging). PLE table rows
// (16 x 160 B per token) are read host-side from the mmap and uploaded
// through a small pinned staging buffer.
//
// Semantics follow HF transformers modeling_qwen4_exp.py exactly (same as ref.cpp).
// QSA selects 512 complete 4-token blocks by default, or 1024 with
// QWENOX_INDEXER_BUDGET=4096, plus all incomplete tail tokens.
// QWENOX_QSA_DENSE=1 restores the old dense path for performance comparisons.
//
// Build: hipcc -O3 -o qwenox qwenox.cpp -lrocblas -lhipblaslt
// Usage: qwenox <base.hgn> [overlay.hgn ...] --tokens 1,2,3 [--gen N] [--dump]
//        [--maxctx N]   (multiple overlays apply in order; later wins)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#define ROCBLAS_BETA_FEATURES_API  // rocblas_gemm_ex_get_solutions (iproj_sgemm)
#include <rocblas/rocblas.h>
#include <hipblaslt/hipblaslt.h>
#ifndef QWENOX_SPLIT_TU
#include <rocprim/block/block_radix_sort.hpp>
#include <rocprim/block/block_scan.hpp>
#include <rocprim/device/device_radix_sort.hpp>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#include "os_win32.h"
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <linux/io_uring.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "../hgn.h"
#include "gguf.h"
#include "gguf_map.h"
#include "../engine_net.h"
#include "../ple_prefetch.h"
#include "../kv_admission.h"
#include "../vision_memory.h"
#include "../perfsnap.h"
#include "../kvstat.h"
#include "../version.h"
#include "../crashdiag.h"  // 崩溃报告 / 飞行记录（CK 记录调用点，见 00_platform.inc）
#include "../api/tokenizer.h"
#include "engine_kernels.h"

#include "parts/00_platform.inc"
#include "parts/01_syncprof.inc"
#include "parts/05_config.inc"
#include "parts/06_memstats.inc"
#include "parts/07_kprof.inc"
#ifndef QWENOX_SPLIT_TU
#include "parts/09_kernels_index.inc"
#endif
#include "parts/10_ple_io.inc"
#include "parts/19_viz.inc"
#ifndef QWENOX_SPLIT_TU
#include "parts/20_kernels_gemv.inc"
#include "parts/21_kernels_ple.inc"
#include "parts/22_kernels_prefill.inc"
#include "parts/23_kernels_moe_w4.inc"
#include "parts/24_kernels_moe_lt.inc"
#include "parts/25_kernels_gdn.inc"
#include "parts/26_kernels_moe_gguf.inc"
#include "parts/26_kernels_dense_gguf.inc"
#include "parts/27_kernels_moe_lut.inc"
#include "parts/29_kernels_moe_gg_iu4.inc"
#include "parts/28_kernels_hgn_v2.inc"
#include "parts/wrappers_gemv.inc"
#include "parts/wrappers_prefill.inc"
#include "parts/wrappers_index_ple.inc"
#include "parts/wrappers_moe_misc.inc"
#endif
#include "parts/29_npu.inc"
#include "parts/30_host_util.inc"
#include "parts/31_vision.inc"
#include "parts/33_cvec.inc"
#include "parts/40a_dflash2_state.inc"
#include "parts/40_model.inc"
#include "parts/41_dflash2.inc"
#include "parts/48_kld.inc"
#include "parts/49_rckpt.inc"
#include "parts/50_serve.inc"
#include "parts/51_host_cfg.inc"
// --bench（53_bench.inc）依赖 52_main.inc 里的静态加载辅助（open_base 等），
// 放在其后包含；前置声明供 main() 调用。
namespace qxbench { int run(const char* argv0, int argc, char** argv); }
#include "parts/52_main.inc"
#include "parts/53_bench.inc"
