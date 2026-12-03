// tu_moe_misc.hip — Standalone GPU TU for MoE W4/LT kernels and small utility
// kernels (01_syncprof, 19_viz, 23_moe_w4, 24_moe_lt, 29_npu, 33_cvec, 40_model tail).
#define QWENOX_SPLIT_TU 1
#define QWENOX_MOE_MISC_KERNELS_ONLY 1
#include "engine_kernels.h"

#include "parts/23_kernels_moe_w4.inc"
#include "parts/24_kernels_moe_lt.inc"

// ---- 01_syncprof small-copy kernels ----------------------------------------
__global__ void k_wsc_copy(uint32_t* dst, const uint32_t* src, unsigned n4) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
    dst[i] = src[i];
  __threadfence_system();
}
__global__ void k_wsc_set(int* dst, WscVals s) {
  if ((int)threadIdx.x < s.n) dst[threadIdx.x] = s.v[threadIdx.x];
}

void launch_wsc_copy(unsigned grid, uint32_t* dst, const uint32_t* src, unsigned n4,
                     hipStream_t st) {
  k_wsc_copy<<<grid, 256, 0, st>>>(dst, src, n4);
}
void launch_wsc_set(int* dst, WscVals v, hipStream_t st) {
  k_wsc_set<<<1, 32, 0, st>>>(dst, v);
}

// ---- 19_viz kernels --------------------------------------------------------
#include "parts/19_viz.inc"

// ---- 33_cvec kernel --------------------------------------------------------
#include "parts/33_cvec.inc"

void launch_cvec_apply(bool bf16, bool project, dim3 grid, void* buf, const float* dir,
                       float s, int row_stride, int n, hipStream_t st) {
  if (bf16) {
    if (project)
      k_cvec_apply<true, true><<<grid, 256, 0, st>>>(buf, dir, s, row_stride, n);
    else
      k_cvec_apply<true, false><<<grid, 256, 0, st>>>(buf, dir, s, row_stride, n);
  } else {
    if (project)
      k_cvec_apply<false, true><<<grid, 256, 0, st>>>(buf, dir, s, row_stride, n);
    else
      k_cvec_apply<false, false><<<grid, 256, 0, st>>>(buf, dir, s, row_stride, n);
  }
}

// ---- 40_model small kernels live in parts/wrappers_moe_misc.inc ------------

#ifdef QWENOX_NPU
#include "parts/29_npu.inc"
#endif

#include "parts/wrappers_moe_misc.inc"

// ---- Per-TU rope sync (for k_qsa_qsplit / k_qsa_kprep) ---------------------
__global__ void k_rope_tab_init_misc(double theta, int rotary, float mscale) {
  int i = threadIdx.x;
  if (i < rotary / 2) g_rope_tab[i] = pow(theta, -2.0 * i / rotary);
  if (i == 0) g_rope_mscale = mscale;
}

void rope_tab_sync_misc_st(const double* tab, double theta, int rotary, float mscale,
                           bool kernel_fill, hipStream_t st) {
  if (kernel_fill) {
    k_rope_tab_init_misc<<<1, 64, 0, st>>>(theta, rotary, mscale);
  } else {
    hipError_t e = hipMemcpyToSymbol(g_rope_tab, tab, (size_t)rotary / 2 * sizeof(double));
    if (e != hipSuccess) {
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__);
      exit(1);
    }
    e = hipMemcpyToSymbol(g_rope_mscale, &mscale, sizeof(mscale));
    if (e != hipSuccess) {
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__);
      exit(1);
    }
  }
}
