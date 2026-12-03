// tu_gdn.hip — Standalone GPU TU for the GDN chunked/fused kernels.
#define QWENOX_SPLIT_TU 1
#include "engine_kernels.h"

#include "parts/25_kernels_gdn.inc"

#ifdef QWENOX_PHASE_PROF
// g_ph 是本 TU 的 __device__ 全局；qwenox.o 侧的 memcpyToSymbol/FromSymbol 经此转发。
void gdn_ph_write(const unsigned long long* z) {
  hipMemcpyToSymbol(g_ph, z, sizeof(unsigned long long) * 16);
}
void gdn_ph_read(unsigned long long* h) {
  hipMemcpyFromSymbol(h, g_ph, sizeof(unsigned long long) * 16);
}
#endif
