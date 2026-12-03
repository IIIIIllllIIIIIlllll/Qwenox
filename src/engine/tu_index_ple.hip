// tu_index_ple.hip — Standalone GPU TU for indexer, PLE IO/dequant, sampling,
// and MoE routing/tiling kernels (09_kernels_index, 10_ple_io GPU half, 21_kernels_ple).
#define QWENOX_SPLIT_TU 1
#define QWENOX_INDEX_PLE_KERNELS_ONLY 1
#include "engine_kernels.h"

#include <rocprim/block/block_radix_sort.hpp>
#include <rocprim/block/block_scan.hpp>
#include <rocprim/device/device_radix_sort.hpp>

#define TU_CK_(x)                                                            \
  do {                                                                       \
    hipError_t e_ = (x);                                                     \
    if (e_ != hipSuccess) {                                                  \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_),      \
              __FILE__, __LINE__);                                           \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

#include "parts/09_kernels_index.inc"
#include "parts/10_ple_io.inc"
#include "parts/21_kernels_ple.inc"
#include "parts/wrappers_index_ple.inc"

// ---- GpuMoeRouting methods -------------------------------------------------
void GpuMoeRouting::init(int capacity, int experts) {
  for (int v = experts - 1; v; v >>= 1) bits++;
  TU_CK_(hipMalloc(&keys_in, (size_t)capacity * sizeof(int)));
  TU_CK_(hipMalloc(&keys_out, (size_t)capacity * sizeof(int)));
  TU_CK_(hipMalloc(&values_in, (size_t)capacity * sizeof(int)));
  TU_CK_(hipMalloc(&values_out, (size_t)capacity * sizeof(int)));
  TU_CK_(rocprim::radix_sort_pairs(nullptr, scratch_bytes, keys_in, keys_out,
                                   values_in, values_out, capacity, 0, bits));
  TU_CK_(hipMalloc(&scratch, scratch_bytes));
}

void GpuMoeRouting::run_st(const int* ids, const float* weights, int* tokidx, float* pw,
                           int* eoff, int* pairids, int P, int k, int experts,
                           hipStream_t st) {
  int pairs = P * k;
  k_moe_route_pack<<<(pairs + 255) / 256, 256, 0, st>>>(ids, keys_in, values_in, pairs, k);
  TU_CK_(rocprim::radix_sort_pairs(scratch, scratch_bytes, keys_in, keys_out,
                                   values_in, values_out, pairs, 0, bits, st));
  k_moe_route_unpack<<<(pairs + 255) / 256, 256, 0, st>>>(
      keys_out, values_out, ids, weights, tokidx, pw, eoff, pairids, pairs, k, experts);
}

GpuMoeRouting::~GpuMoeRouting() {
  if (scratch) {
    TU_CK_(hipFree(keys_in));
    TU_CK_(hipFree(keys_out));
    TU_CK_(hipFree(values_in));
    TU_CK_(hipFree(values_out));
    TU_CK_(hipFree(scratch));
  }
}

// ---- index_select host wrappers --------------------------------------------
void index_select_rocprim_st(bool combined, int budget, const float* scores, int stride,
                             int* selected, int first, int count, const int* pos,
                             hipStream_t st) {
  if (combined) {
    if (budget == 512)
      k_index_select<4, 512, true><<<count, 256, 0, st>>>(scores, stride, selected, first, pos);
    else
      k_index_select<8, 1024, true><<<count, 256, 0, st>>>(scores, stride, selected, first, pos);
  } else {
    if (budget == 512)
      k_index_select<4, 512, false><<<count, 256, 0, st>>>(scores, stride, selected, first, pos);
    else
      k_index_select<8, 1024, false><<<count, 256, 0, st>>>(scores, stride, selected, first, pos);
  }
}

void index_select_st(int budget, const float* scores, int stride, int* selected,
                     int first, int count, const int* pos, hipStream_t st) {
  int n = pos ? stride : std::min(stride, (first + count) / 4);
  static bool old_sel = getenv("QWENOX_INDEX_OLDSEL") != nullptr;
  if (!old_sel && n > budget && n <= 8192) {
    k_index_select_rs<<<count, 256, 0, st>>>(scores, stride, selected, first, pos);
    return;
  }
  index_select_rocprim_st(false, budget, scores, stride, selected, first, count, pos, st);
}

// ---- Per-TU device symbol sync ---------------------------------------------
__global__ void k_rope_tab_init_index(double theta, int rotary, float mscale) {
  int i = threadIdx.x;
  if (i < rotary / 2) g_rope_tab[i] = pow(theta, -2.0 * i / rotary);
  if (i == 0) g_rope_mscale = mscale;
}

void rope_tab_sync_index_st(const double* tab, double theta, int rotary, float mscale,
                            bool kernel_fill, hipStream_t st) {
  if (kernel_fill) {
    k_rope_tab_init_index<<<1, 64, 0, st>>>(theta, rotary, mscale);
  } else {
    TU_CK_(hipMemcpyToSymbol(g_rope_tab, tab, (size_t)rotary / 2 * sizeof(double)));
    TU_CK_(hipMemcpyToSymbol(g_rope_mscale, &mscale, sizeof(mscale)));
  }
}

void g_index_budget_sync_index_st(int budget) {
  TU_CK_(hipMemcpyToSymbol(g_index_budget_d, &budget, sizeof(budget)));
}
