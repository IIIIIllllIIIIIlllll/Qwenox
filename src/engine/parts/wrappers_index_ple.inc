// Kernel launch wrappers for index/PLE/sampling kernels
QWENOX_TU_API void launch_k_q4cp_row_b(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_,
                                          const uint8_t* codes, const uint8_t* scales,
                                          const float* cb, const int* d_tokens, uint64_t cols,
                                          uint64_t scale_stride, float* out,
                                          uint64_t out_stride) {
  k_q4cp_row_b<<<g_, b_, lds_, st_>>>(codes, scales, cb, d_tokens, cols, scale_stride, out,
                                      out_stride);
}

QWENOX_TU_API void launch_k_index_qa_p1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* inorm, float* queries, float* ring, float* keys, const int* pos, float eps, double theta, const int* d_rdelta QWENOX_DEF_ARG(nullptr), const int* ptab QWENOX_DEF_ARG(nullptr), uint16_t* keys16 QWENOX_DEF_ARG(nullptr), int8_t* queries8 QWENOX_DEF_ARG(nullptr), float* queries_s QWENOX_DEF_ARG(nullptr), int8_t* keys8 QWENOX_DEF_ARG(nullptr), float* keys_s QWENOX_DEF_ARG(nullptr)) {
  k_index_qa_p1<<<g_, b_, lds_, st_>>>(proj, inorm, queries, ring, keys, pos, eps, theta, d_rdelta, ptab, keys16, queries8, queries_s, keys8, keys_s);
}

QWENOX_TU_API void launch_k_index_scores_p1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* queries, const float* keys, float* scores, const int* pos, const int* ptab QWENOX_DEF_ARG(nullptr)) {
  k_index_scores_p1<<<g_, b_, lds_, st_>>>(queries, keys, scores, pos, ptab);
}

QWENOX_TU_API void launch_k_index_scores_p1_q8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* k8, const float* ks, float* scores, const int* pos, const int* ptab QWENOX_DEF_ARG(nullptr), float* tmax16 QWENOX_DEF_ARG(nullptr)) {
  k_index_scores_p1_q8<<<g_, b_, lds_, st_>>>(q8, qs, k8, ks, scores, pos, ptab, tmax16);
}

QWENOX_TU_API void launch_k_index_select_p1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* row, int* selected, const int* pos, const float* tmax16 QWENOX_DEF_ARG(nullptr)) {
  k_index_select_p1<<<g_, b_, lds_, st_>>>(row, selected, pos, tmax16);
}

QWENOX_TU_API void launch_k_index_q(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* norm, float* queries, int P, float eps, double theta, const int* pos QWENOX_DEF_ARG(nullptr), int base QWENOX_DEF_ARG(0), const float2* cs_tab QWENOX_DEF_ARG(nullptr), const int* d_rdelta QWENOX_DEF_ARG(nullptr), const int* d_vb QWENOX_DEF_ARG(nullptr), uint16_t* queries16 QWENOX_DEF_ARG(nullptr), int8_t* queries8 QWENOX_DEF_ARG(nullptr), float* queries_s QWENOX_DEF_ARG(nullptr)) {
  k_index_q<<<g_, b_, lds_, st_>>>(proj, norm, queries, P, eps, theta, pos, base, cs_tab, d_rdelta, d_vb, queries16, queries8, queries_s);
}

QWENOX_TU_API void launch_k_index_append(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* norm, float* ring, float* keys, const int* pos, float eps, double theta, const int* d_rdelta QWENOX_DEF_ARG(nullptr), const int* ptab QWENOX_DEF_ARG(nullptr), uint16_t* keys16 QWENOX_DEF_ARG(nullptr), int8_t* keys8 QWENOX_DEF_ARG(nullptr), float* keys_s QWENOX_DEF_ARG(nullptr)) {
  k_index_append<<<g_, b_, lds_, st_>>>(proj, norm, ring, keys, pos, eps, theta, d_rdelta, ptab, keys16, keys8, keys_s);
}

QWENOX_TU_API void launch_k_index_scores(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* queries, const float* keys, float* scores, int stride, const int* pos, const int* ptab QWENOX_DEF_ARG(nullptr)) {
  k_index_scores<<<g_, b_, lds_, st_>>>(queries, keys, scores, stride, pos, ptab);
}

QWENOX_TU_API void launch_k_moe_tiles(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int* eoff, MoeTile* tiles, int* total, int experts, int cap) {
  k_moe_tiles<<<g_, b_, lds_, st_>>>(eoff, tiles, total, experts, cap);
}

QWENOX_TU_API void launch_k_ple_iq4nl_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, size_t nblk, const uint32_t* ple_ready QWENOX_DEF_ARG(nullptr)) {
  k_ple_iq4nl_dequant<<<g_, b_, lds_, st_>>>(src, dst, nblk, ple_ready);
}

QWENOX_TU_API void launch_k_ple_q50_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, size_t nblk, const uint32_t* ple_ready QWENOX_DEF_ARG(nullptr)) {
  k_ple_q50_dequant<<<g_, b_, lds_, st_>>>(src, dst, nblk, ple_ready);
}
QWENOX_TU_API void launch_k_ple_q80_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, size_t nblk, const uint32_t* ple_ready QWENOX_DEF_ARG(nullptr)) {
  k_ple_q80_dequant<<<g_, b_, lds_, st_>>>(src, dst, nblk, ple_ready);
}

QWENOX_TU_API void launch_k_ple_bf16_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, size_t n16, const uint32_t* ple_ready QWENOX_DEF_ARG(nullptr)) {
  k_ple_bf16_dequant<<<g_, b_, lds_, st_>>>(src, dst, n16, ple_ready);
}

QWENOX_TU_API void launch_k_ple_fp8_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, float scale, size_t n16, const uint32_t* ple_ready QWENOX_DEF_ARG(nullptr)) {
  k_ple_fp8_dequant<<<g_, b_, lds_, st_>>>(src, dst, scale, n16, ple_ready);
}

QWENOX_TU_API void launch_k_ple_fp8_dequant_pipe(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src2, float* dst, float scale, size_t n16, size_t rows_bytes, const uint32_t* cnt, const int* d_pos, const int* req_base) {
  k_ple_fp8_dequant_pipe<<<g_, b_, lds_, st_>>>(src2, dst, scale, n16, rows_bytes, cnt, d_pos, req_base);
}

QWENOX_TU_API void launch_k_repeat4(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, float* R, int d) {
  k_repeat4<<<g_, b_, lds_, st_>>>(x, R, d);
}

QWENOX_TU_API void launch_k_index_pool(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* norm, float* keys, float eps, double theta, int base QWENOX_DEF_ARG(0), const float* ring QWENOX_DEF_ARG(nullptr), const float2* cs_tab QWENOX_DEF_ARG(nullptr), const int* ptab QWENOX_DEF_ARG(nullptr), const int* d_vb QWENOX_DEF_ARG(nullptr), uint16_t* keys16 QWENOX_DEF_ARG(nullptr), int P_lim QWENOX_DEF_ARG(0), int8_t* keys8 QWENOX_DEF_ARG(nullptr), float* keys_s QWENOX_DEF_ARG(nullptr)) {
  k_index_pool<<<g_, b_, lds_, st_>>>(proj, norm, keys, eps, theta, base, ring, cs_tab, ptab, d_vb, keys16, P_lim, keys8, keys_s);
}

QWENOX_TU_API void launch_k_index_ring(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, float* ring, int P, int base QWENOX_DEF_ARG(0), const int* d_vb QWENOX_DEF_ARG(nullptr)) {
  k_index_ring<<<g_, b_, lds_, st_>>>(proj, ring, P, base, d_vb);
}

QWENOX_TU_API void launch_k_index_pool_vseg(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* norm, float* keys, float eps, double theta, const float2* cs_tab, IdxVSegs sg, uint16_t* keys16 QWENOX_DEF_ARG(nullptr), int8_t* keys8 QWENOX_DEF_ARG(nullptr), float* keys_s QWENOX_DEF_ARG(nullptr)) {
  k_index_pool_vseg<<<g_, b_, lds_, st_>>>(proj, norm, keys, eps, theta, cs_tab, sg, keys16, keys8, keys_s);
}

QWENOX_TU_API void launch_k_index_ring_vseg(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, IdxVSegs sg) {
  k_index_ring_vseg<<<g_, b_, lds_, st_>>>(proj, sg);
}

QWENOX_TU_API void launch_k_index_scores_vg_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* queries, const float* keys, float* scores, int score_stride, int P, int base, const int* d_vb QWENOX_DEF_ARG(nullptr), const int* ptab QWENOX_DEF_ARG(nullptr)) {
  k_index_scores_vg<8><<<g_, b_, lds_, st_>>>(queries, keys, scores, score_stride, P, base, d_vb, ptab);
}

QWENOX_TU_API void launch_k_index_scores_vg_16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* queries, const float* keys, float* scores, int score_stride, int P, int base, const int* d_vb QWENOX_DEF_ARG(nullptr), const int* ptab QWENOX_DEF_ARG(nullptr)) {
  k_index_scores_vg<16><<<g_, b_, lds_, st_>>>(queries, keys, scores, score_stride, P, base, d_vb, ptab);
}

QWENOX_TU_API void launch_k_index_scores_vg_q8_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* k8, const float* ks, float* scores, int score_stride, int P, int base, const int* d_vb QWENOX_DEF_ARG(nullptr), const int* ptab QWENOX_DEF_ARG(nullptr)) {
  k_index_scores_vg_q8<8><<<g_, b_, lds_, st_>>>(q8, qs, k8, ks, scores, score_stride, P, base, d_vb, ptab);
}

QWENOX_TU_API void launch_k_index_scores_vg_q8_16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* k8, const float* ks, float* scores, int score_stride, int P, int base, const int* d_vb QWENOX_DEF_ARG(nullptr), const int* ptab QWENOX_DEF_ARG(nullptr)) {
  k_index_scores_vg_q8<16><<<g_, b_, lds_, st_>>>(q8, qs, k8, ks, scores, score_stride, P, base, d_vb, ptab);
}

QWENOX_TU_API void launch_k_index_select_2p(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* scores, int stride, int* selected, int first, int cap QWENOX_DEF_ARG(ISEL_CAP), const int* pos QWENOX_DEF_ARG(nullptr)) {
  k_index_select_2p<<<g_, b_, lds_, st_>>>(scores, stride, selected, first, cap, pos);
}

QWENOX_TU_API void launch_k_ik_gather(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* src, const int* ptab, float* dst, int nb) {
  k_ik_gather<<<g_, b_, lds_, st_>>>(src, ptab, dst, nb);
}

QWENOX_TU_API void launch_k_ik_gather16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* src, const int* ptab, uint16_t* dst, int nb) {
  k_ik_gather16<<<g_, b_, lds_, st_>>>(src, ptab, dst, nb);
}

QWENOX_TU_API void launch_k_ik_gather8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* src8, const float* srcs, const int* ptab, int8_t* dst8, float* dsts, int nb) {
  k_ik_gather8<<<g_, b_, lds_, st_>>>(src8, srcs, ptab, dst8, dsts, nb);
}

QWENOX_TU_API void launch_k_index_scores_wmma16_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* q, const uint16_t* keys, uint16_t* out, int nb, int count, int first) {
  k_index_scores_wmma16<false><<<g_, b_, lds_, st_>>>(q, keys, out, nb, count, first);
}

QWENOX_TU_API void launch_k_index_scores_wmma32_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* q, const uint16_t* keys, uint16_t* out_tiled, uint16_t* tmax_row, int nb, int count, int first, int count_pad, int tmax_stride) {
  k_index_scores_wmma32<false><<<g_, b_, lds_, st_>>>(q, keys, out_tiled, tmax_row, nb, count, first, count_pad, tmax_stride);
}

QWENOX_TU_API void launch_k_index_scores_wmma32_q8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* keys8, const float* ks, uint16_t* out_tiled, uint16_t* tmax_row, int nb, int count, int first, int count_pad, int tmax_stride) {
  k_index_scores_wmma32_q8<<<g_, b_, lds_, st_>>>(q8, qs, keys8, ks, out_tiled, tmax_row, nb, count, first, count_pad, tmax_stride);
}
QWENOX_TU_API void launch_k_index_scores_wmma32_q8_f32(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* keys8, const float* ks, float* scores, int nb, int count, int first) {
  k_index_scores_wmma32_q8<<<g_, b_, lds_, st_>>>(q8, qs, keys8, ks, scores, nullptr, nb, count, first, 0, 0);
}

QWENOX_TU_API void launch_k_index_select_tmax(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* out_tiled, const uint16_t* tmax_row, int nb, int count_pad, int tmax_stride, int* selected, int first) {
  k_index_select_tmax<<<g_, b_, lds_, st_>>>(out_tiled, tmax_row, nb, count_pad, tmax_stride, selected, first);
}

QWENOX_TU_API void launch_k_index_select_rs_true___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* scores, int stride, int* selected, int first, const int* pos QWENOX_DEF_ARG(nullptr)) {
  k_index_select_rs<true, __half><<<g_, b_, lds_, st_>>>(scores, stride, selected, first, pos);
}

QWENOX_TU_API void launch_k_index_select_2p_half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* scores, int stride, int* selected, int first, int cap QWENOX_DEF_ARG(ISEL_CAP), const int* pos QWENOX_DEF_ARG(nullptr)) {
  k_index_select_2p<__half><<<g_, b_, lds_, st_>>>(scores, stride, selected, first, cap, pos);
}

QWENOX_TU_API void launch_k_index_scores_t64(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* q, const float* keys, float* out, int nb, int count, int first) {
  k_index_scores_t64<<<g_, b_, lds_, st_>>>(q, keys, out, nb, count, first);
}

QWENOX_TU_API void launch_k_index_scores_tiled(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* q, const float* keys, float* out, int nb, int count, int first) {
  k_index_scores_tiled<<<g_, b_, lds_, st_>>>(q, keys, out, nb, count, first);
}

QWENOX_TU_API void launch_k_index_select_rs_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* scores, int stride, int* selected, int first, const int* pos QWENOX_DEF_ARG(nullptr)) {
  k_index_select_rs<true><<<g_, b_, lds_, st_>>>(scores, stride, selected, first, pos);
}

QWENOX_TU_API void launch_k_index_select_stream_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* scores, int stride, int* selected, int first, const int* pos QWENOX_DEF_ARG(nullptr)) {
  k_index_select_stream<true><<<g_, b_, lds_, st_>>>(scores, stride, selected, first, pos);
}

QWENOX_TU_API void launch_k_moe_tiles_hyb(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int* eoff, MoeTile* tb, int* nb, MoeTile* ta, int* na, int experts) {
  k_moe_tiles_hyb<<<g_, b_, lds_, st_>>>(eoff, tb, nb, ta, na, experts);
}

QWENOX_TU_API void launch_k_ple_gate_b(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* kn, const float* qn, const float* v, float* U, int d, int branches) {
  k_ple_gate_b<<<g_, b_, lds_, st_>>>(kn, qn, v, U, d, branches);
}

QWENOX_TU_API void launch_k_ple_conv_b(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* Un, const float* cw, float* out, int P, int n, int base QWENOX_DEF_ARG(0), const float* ring QWENOX_DEF_ARG(nullptr), const int* d_vb QWENOX_DEF_ARG(nullptr)) {
  k_ple_conv_b<<<g_, b_, lds_, st_>>>(Un, cw, out, P, n, base, ring, d_vb);
}

QWENOX_TU_API void launch_k_ple_ring_wr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* Un, float* ring, int P, int n, int base QWENOX_DEF_ARG(0), const int* d_vb QWENOX_DEF_ARG(nullptr)) {
  k_ple_ring_wr<<<g_, b_, lds_, st_>>>(Un, ring, P, n, base, d_vb);
}

QWENOX_TU_API void launch_k_repeat4_b(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, float* R, int d) {
  k_repeat4_b<<<g_, b_, lds_, st_>>>(x, R, d);
}

QWENOX_TU_API void launch_k_dv_map(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int* ids, int* io) {
  k_dv_map<<<g_, b_, lds_, st_>>>(ids, io);
}

QWENOX_TU_API void launch_k_f32_copy_vec4_hdr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float* dst, const float* src, size_t n, const int* hdr) {
  k_f32_copy_vec4_hdr<<<g_, b_, lds_, st_>>>(dst, src, n, hdr);
}

QWENOX_TU_API void launch_k_corr_apply_hdr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float* x, int stride, const int* ci, const float* cv, const int* hdr, const int* q2_blocks) {
  k_corr_apply_hdr<<<g_, b_, lds_, st_>>>(x, stride, ci, cv, hdr, q2_blocks);
}

QWENOX_TU_API void launch_k_tk_init_hdr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, int* ctrl, const int* hdr) {
  k_tk_init_hdr<<<g_, b_, lds_, st_>>>(ctrl, hdr);
}

QWENOX_TU_API void launch_k_zero_u32(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, unsigned* dst, int n) {
  k_zero_u32<<<g_, b_, lds_, st_>>>(dst, n);
}

QWENOX_TU_API void launch_k_tk_hist_hdr_0(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, const float* scratch, int n, int stride, const int* ctrl, unsigned* hist, const int* hdr) {
  k_tk_hist_hdr<0><<<g_, b_, lds_, st_>>>(logits, scratch, n, stride, ctrl, hist, hdr);
}

QWENOX_TU_API void launch_k_tk_scan_0(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const unsigned* hist, int* ctrl, int* cand_n) {
  k_tk_scan<0><<<g_, b_, lds_, st_>>>(hist, ctrl, cand_n);
}

QWENOX_TU_API void launch_k_tk_hist_hdr_1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, const float* scratch, int n, int stride, const int* ctrl, unsigned* hist, const int* hdr) {
  k_tk_hist_hdr<1><<<g_, b_, lds_, st_>>>(logits, scratch, n, stride, ctrl, hist, hdr);
}

QWENOX_TU_API void launch_k_tk_scan_1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const unsigned* hist, int* ctrl, int* cand_n) {
  k_tk_scan<1><<<g_, b_, lds_, st_>>>(hist, ctrl, cand_n);
}

QWENOX_TU_API void launch_k_tk_collect_hdr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, const float* scratch, int n, int stride, const int* ctrl, int* ids, float* vals, int* cand_n, int tcap, const int* hdr) {
  k_tk_collect_hdr<<<g_, b_, lds_, st_>>>(logits, scratch, n, stride, ctrl, ids, vals, cand_n, tcap, hdr);
}

QWENOX_TU_API void launch_k_batch_nll(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, int vocab, const int* targets, float* losses) {
  k_batch_nll<<<g_, b_, lds_, st_>>>(logits, vocab, targets, losses);
}

QWENOX_TU_API void launch_k_corr_apply(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float* x, int stride, const int* b_ids, const float* b_vals, int nb, const int* h_ids, const float* h_vals, int nh, const int* p_ids, const float* p_vals, const int* p_n, int pcap, float repeat) {
  k_corr_apply<<<g_, b_, lds_, st_>>>(x, stride, b_ids, b_vals, nb, h_ids, h_vals, nh, p_ids, p_vals, p_n, pcap, repeat);
}

QWENOX_TU_API void launch_k_tk_init(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, int* ctrl, int k) {
  k_tk_init<<<g_, b_, lds_, st_>>>(ctrl, k);
}

QWENOX_TU_API void launch_k_tk_hist_0(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, int n, int stride, const int* ctrl, unsigned* hist) {
  k_tk_hist<0><<<g_, b_, lds_, st_>>>(x, n, stride, ctrl, hist);
}

QWENOX_TU_API void launch_k_tk_hist_1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, int n, int stride, const int* ctrl, unsigned* hist) {
  k_tk_hist<1><<<g_, b_, lds_, st_>>>(x, n, stride, ctrl, hist);
}

QWENOX_TU_API void launch_k_tk_collect(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, int n, int stride, const int* ctrl, int* ids, float* vals, int* cand_n, int tcap) {
  k_tk_collect<<<g_, b_, lds_, st_>>>(x, n, stride, ctrl, ids, vals, cand_n, tcap);
}

QWENOX_TU_API void launch_k_corr_apply_hist(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float* x, int stride, const int* ci, const float* cv, const int* hdr, const uint16_t* counts) {
  k_corr_apply_hist<<<g_, b_, lds_, st_>>>(x, stride, ci, cv, hdr, counts);
}

QWENOX_TU_API void launch_k_samp_prepare_draw(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int* cand_ids, const float* cand_vals, const int* cand_n, const int* hdr, uint64_t* rng_state, uint16_t* hist_counts, int* out_tok, float* out_lp, int* out_flag, int* dbg_ids, float* dbg_pr, int* dbg_n) {
  k_samp_prepare_draw<<<g_, b_, lds_, st_>>>(cand_ids, cand_vals, cand_n, hdr, rng_state, hist_counts, out_tok, out_lp, out_flag, dbg_ids, dbg_pr, dbg_n);
}

QWENOX_TU_API void launch_k_ik_twin_build(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* src, const int* ptab, uint16_t* dst, int nb) {
  k_ik_twin_build<<<g_, b_, lds_, st_>>>(src, ptab, dst, nb);
}
