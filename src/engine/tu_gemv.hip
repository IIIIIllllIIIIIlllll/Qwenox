// tu_gemv.hip — Standalone GPU TU for the GEMV/attention/utility kernels of
// 20_kernels_gemv.inc plus the P-dispatch wrappers for the switch(P)
// dispatchers in 30_host_util.inc's gemv(). g_rope_tab/g_rope_mscale are
// per-TU copies (engine_kernels.h) initialized by rope_tab_ensure_all via
// rope_tab_sync_gemv_st.
#define QWENOX_SPLIT_TU 1
#include "engine_kernels.h"

#include "parts/20_kernels_gemv.inc"
#include "parts/wrappers_gemv.inc"

// ---- rope 表同步（20 的 k_rope 系列 kernel 读本 TU 的 g_rope_tab 副本） -------

__global__ void k_rope_tab_init_gemv(double theta, int rotary, float mscale) {
  int i = threadIdx.x;
  if (i < rotary / 2) g_rope_tab[i] = pow(theta, -2.0 * i / rotary);
  if (i == 0) g_rope_mscale = mscale;
}
void rope_tab_sync_gemv_st(const double* tab, double theta, int rotary, float mscale,
                           bool kernel_fill, hipStream_t st) {
  if (kernel_fill) {
    k_rope_tab_init_gemv<<<1, 64, 0, st>>>(theta, rotary, mscale);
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
void g_index_budget_sync_gemv_st(int budget) {
  hipError_t e = hipMemcpyToSymbol(g_index_budget_d, &budget, sizeof(budget));
  if (e != hipSuccess) {
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__,
            __LINE__);
    exit(1);
  }
}
