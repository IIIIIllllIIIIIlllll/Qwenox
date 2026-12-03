// tu_dflash2.hip — Standalone GPU TU for the DFlash2 draft-head kernels.
#define QWENOX_SPLIT_TU 1
#define QWENOX_DF2_KERNELS_ONLY 1
#include "engine_kernels.h"

#include "gguf.h"

// kDf2* constants + g_df2_rope_tab / g_df2_rope_mscale device globals (each TU
// owns its copy; written only by k_df2_rope_tab_init inside this TU).
#include "parts/40a_dflash2_state.inc"

#include "parts/41_dflash2.inc"
