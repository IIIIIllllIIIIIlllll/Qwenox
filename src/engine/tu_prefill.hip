// tu_prefill.hip — Standalone GPU TU for the prefill batch (Phase 3a) kernels.
#define QWENOX_SPLIT_TU 1
#include "engine_kernels.h"

#include "parts/22_kernels_prefill.inc"
#include "parts/wrappers_prefill.inc"

// 本 TU 的 rope 表同步：与 qwenox 侧的 rope_tab_sync_host_st 同一语义。
void rope_tab_sync_st(const double* tab, double theta, int rotary, float mscale,
                      bool kernel_fill, hipStream_t st) {
  if (kernel_fill) {
    k_rope_tab_init<<<1, 64, 0, st>>>(theta, rotary, mscale);
  } else {
    hipError_t e = hipMemcpyToSymbol(g_rope_tab, tab,
                                     (size_t)rotary / 2 * sizeof(double));
    if (e != hipSuccess) {
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__,
              __LINE__);
      exit(1);
    }
    e = hipMemcpyToSymbol(g_rope_mscale, &mscale, sizeof(mscale));
    if (e != hipSuccess) {
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__,
              __LINE__);
      exit(1);
    }
  }
}

// 本 TU 的 g_index_budget_d 同步
void g_index_budget_sync_st(int budget) {
  hipError_t e = hipMemcpyToSymbol(g_index_budget_d, &budget, sizeof(budget));
  if (e != hipSuccess) {
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__,
            __LINE__);
    exit(1);
  }
}
