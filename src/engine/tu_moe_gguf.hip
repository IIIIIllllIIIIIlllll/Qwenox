// tu_moe_gguf.hip — Standalone GPU TU for GGUF routed-expert WMMA & GEMV kernels.
#define QWENOX_SPLIT_TU 1
#include "engine_kernels.h"

#include "parts/26_kernels_moe_gguf.inc"
