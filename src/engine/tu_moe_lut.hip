// tu_moe_lut.hip — Standalone GPU TU for LUT-decoded 4-bit/IQ/Q2_0 & W4A4 MoE kernels.
#define QWENOX_SPLIT_TU 1
#include "engine_kernels.h"

#include "gguf_iq3s_grid.h"
#include "gguf_iq3xxs_iq2s_grid.h"
#include "gguf_iq2xxs_iq2xs_grid.h"

namespace moegg {
static __constant__ uint32_t c_iq3s_grid[512] = GGUF_IQ3S_GRID_INIT;
static __constant__ uint32_t c_iq3xxs_grid[256] = GGUF_IQ3XXS_GRID_INIT;
static __constant__ uint64_t c_iq2xxs_grid[256] = GGUF_IQ2XXS_GRID_INIT;
static __constant__ uint64_t c_iq2xs_grid[512] = GGUF_IQ2XS_GRID_INIT;
static __constant__ uint64_t c_iq2s_grid[1024] = GGUF_IQ2S_GRID_INIT;
static __constant__ uint8_t c_iq2xs_signs[128] = GGUF_KSIGNS_IQ2XS_INIT;
}  // namespace moegg

#include "parts/27_kernels_moe_lut.inc"
#include "parts/29_kernels_moe_gg_iu4.inc"
