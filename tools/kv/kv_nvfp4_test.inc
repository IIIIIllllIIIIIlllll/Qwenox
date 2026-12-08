// NVFP4 (E2M1 + group-16 + FP16 scale) KV storage and attention regressions; included by ktest.cu.
template <class T>
static std::vector<T> nvfp4_get(const T* p, size_t n) {
  std::vector<T> v(n);
  TCK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

static inline float nvfp4_ref_elem(const KvNvfp4Block& b, int l16) {
  const uint8_t byte = b.q[l16 >> 1];
  const uint8_t nib = (l16 & 1) ? (byte >> 4) : (byte & 0xFu);
  return e2m1_decode(nib, 0.5f * __half2float(b.scale));
}

static void test_nvfp4_e2m1_codec() {
  static const float kCode[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  double bad = 0;
  for (int nib = 0; nib < 16; nib++) {
    const float exp = ((nib & 8) ? -1.f : 1.f) * kCode[nib & 7];
    const float got = e2m1_decode((uint8_t)nib, 0.5f);
    if (got != exp) bad += 1;
    // Scale-folded decode check
    if (e2m1_decode((uint8_t)nib, 0.5f * 2.5f) != exp * 2.5f) bad += 1;
  }
  // Ties-to-even midpoints (even codes: 0, 2, 4, 6)
  struct Case { float u; uint8_t exp; };
  static const Case kCases[] = {
      {0.00f, 0}, {0.25f, 0}, {0.26f, 1}, {0.74f, 1}, {0.75f, 2},
      {1.25f, 2}, {1.26f, 3}, {1.74f, 3}, {1.75f, 4},
      {2.50f, 4}, {2.51f, 5}, {3.49f, 5}, {3.50f, 6},
      {5.00f, 6}, {5.01f, 7}, {99.0f, 7},
  };
  for (const auto& c : kCases) {
    if (f32_to_e2m1_rn(c.u, 1.f) != c.exp) bad += 1;
    const uint8_t neg_exp = c.exp == 0 ? 0 : (uint8_t)(c.exp | 8);
    if (f32_to_e2m1_rn(-c.u, 1.f) != neg_exp) bad += 1;
  }
  if (f32_to_e2m1_rn(-0.0f, 1.f) != 0) bad += 1;
  if (f32_to_e2m1_rn(-0.25f, 1.f) != 0) bad += 1;
  if (f32_to_e2m1_rn(1.5f, 0.f) != 0) bad += 1;
  check("nvfp4_e2m1_rne_codec", bad, 0);
}

static void test_nvfp4_prefill_expand() {
  for (int sparse = 0; sparse < 2; sparse++) {
    const int base = sparse ? g_index_first : KV_PAGE - 3;
    const int P = 10, N = base + P, padded = (N + 3) & ~3;
    const int nr = ((padded + KV_PAGE - 1) / KV_PAGE) * KV_PAGE;
    std::vector<float> k((size_t)nr * 512), v(k.size()), q((size_t)P * 6144);
    for (size_t i = 0; i < k.size(); i++) {
      float scale = (i / 16) % 3 == 0 ? 0.f : ((i / 16) % 3 == 1 ? 1e-7f : 4.f);
      k[i] = frand() * scale; v[i] = frand() * scale * 3.f;
    }
    for (auto& x : q) x = frand();
    std::vector<int> tab(nr / KV_PAGE), sel((size_t)P * g_index_budget);
    for (size_t i = 0; i < tab.size(); i++) tab[i] = (int)tab.size() - 1 - (int)i;
    for (int r = 0; r < P; r++) for (int i = 0; i < g_index_budget; i++)
      sel[(size_t)r * g_index_budget + i] = (base + r + 1) / 4 - g_index_budget + i;
    auto* dk = dup(k); auto* dv = dup(v); auto* dq = dup(q);
    auto* dt = dup(tab); auto* ds = dup(sel);
    std::vector<KvNvfp4Block> empty((size_t)nr * 32);
    auto* kn = dup(empty); auto* vn = dup(empty);
    k_store_kv_nvfp4<<<nr * 4, 128>>>(dk, dv, kn, vn, nr, 0, dt);
    auto hk = nvfp4_get(kn, empty.size()), hv = nvfp4_get(vn, empty.size());
    const uint16_t sentinel = 0x7fc1;
    std::vector<uint16_t> kb((size_t)(padded + 4) * 512, sentinel), vt(kb.size(), sentinel);
    for (int t = 0; t < padded; t++) for (int d = 0; d < 512; d++) {
      const size_t src = (size_t)(tab[t / KV_PAGE] * KV_PAGE + t % KV_PAGE) * 32 + d / 16;
      kb[(size_t)t * 512 + d] = t < N ? bf16_bits(nvfp4_ref_elem(hk[src], d & 15)) : 0;
      vt[((size_t)(t / 4) * 512 + d) * 4 + t % 4] =
          t < N ? bf16_bits(nvfp4_ref_elem(hv[src], d & 15)) : 0;
    }
    auto* ek = dup(kb); auto* ev = dup(vt);
    std::vector<uint16_t> poison(kb.size(), sentinel);
    auto* sk = dup(poison); auto* sv = dup(poison);
    k_nvfp4_prefill_expand<<<((N + 3) / 4 * 16 + 3) / 4, 128>>>(kn, vn, sk, sv, N, dt);
    auto gotk = nvfp4_get(sk, kb.size()), gotv = nvfp4_get(sv, vt.size());
    check(sparse ? "nvfp4_expand_sparse_paged_tail" : "nvfp4_expand_dense_paged_tail",
          memcmp(kb.data(), gotk.data(), kb.size() * 2) ||
          memcmp(vt.data(), gotv.data(), vt.size() * 2), 0);
    float *a = dalloc(q.size()), *ref = dalloc(q.size());
    if (sparse) {
      const int ga = (base + 3) & ~3, ge = (base + P) & ~3, ng = (ge - ga) / 4;
      auto* ub = dup(std::vector<uint32_t>((size_t)ng * QSA_UCAP));
      auto* um = dup(std::vector<uint16_t>((size_t)ng * QSA_UCAP));
      auto* uc = dup(std::vector<int>(ng));
      k_qsa_union_merge<<<ng, 128>>>(ds, ga, ub, um, uc, QSA_UCAP, base, P);
      k_qsa_wmma_u<<<dim3(ng, 2), 256>>>(dq, sk, sv, a, 256, 2, 24,
          ub, um, uc, QSA_UCAP, ga, base, nullptr, P);
      k_qsa_wmma_u<<<dim3(ng, 2), 256>>>(dq, ek, ev, ref, 256, 2, 24,
          ub, um, uc, QSA_UCAP, ga, base, nullptr, P);
      for (auto edge : {std::pair<int,int>{base, ga - base}, {ge, base + P - ge}}) {
        if (!edge.second) continue;
        auto* es = ds + (size_t)(edge.first - base) * g_index_budget;
        k_qsa_wmma<true><<<dim3(edge.second, 2), 256>>>(dq, sk, (const uint16_t*)nullptr, sv, a, P, 256, 2, 24, es, edge.first, base);
        k_qsa_wmma<true><<<dim3(edge.second, 2), 256>>>(dq, ek, (const uint16_t*)nullptr, ev, ref, P, 256, 2, 24, es, edge.first, base);
      }
      TCK(hipFree(ub)); TCK(hipFree(um)); TCK(hipFree(uc));
    } else {
      k_qsa_wmma<true, false, true><<<dim3(P, 2), 256>>>(dq, sk, (const uint16_t*)nullptr, sv, a, P, 256, 2, 24, nullptr, base, base);
      k_qsa_wmma<true, false, true><<<dim3(P, 2), 256>>>(dq, ek, (const uint16_t*)nullptr, ev, ref, P, 256, 2, 24, nullptr, base, base);
    }
    auto ah = dget(a, q.size()), rh = dget(ref, q.size());
    double bad = 0;
    for (size_t i = 0; i < ah.size(); i++)
      bad += !std::isfinite(ah[i]) || ah[i] != rh[i];
    check(sparse ? "nvfp4_expand_union_ragged_ref" : "nvfp4_expand_dense_btv_ref", bad, 0);
    for (void* p : {(void*)dk, (void*)dv, (void*)dq, (void*)dt, (void*)ds,
                    (void*)kn, (void*)vn, (void*)ek, (void*)ev, (void*)sk,
                    (void*)sv, (void*)a, (void*)ref}) TCK(hipFree(p));
  }
}

static void test_kv_nvfp4() {
  const auto saved_rng = rng;
  test_nvfp4_e2m1_codec();
  test_nvfp4_prefill_expand();
  rng = saved_rng;

  // Reverse physical pages and write across a page seam. Zero, subnormal,
  // normal, and extreme outlier groups exercise independent K/V scales.
  const int P = KV_PAGE + 7, base = KV_PAGE - 3, rows = 3 * KV_PAGE;
  std::vector<float> k((size_t)P * 512), v(k.size());
  for (size_t i = 0; i < k.size(); i++) {
    const int g = (int)(i / 16) % 5;
    float s = g == 0 ? 0.f : (g == 1 ? 1e-7f : (g == 2 ? 3.f : (g == 3 ? 25.f : 1e6f)));
    k[i] = frand() * s;
    v[i] = frand() * (g == 4 ? 1e6f : s * 7.f);
  }
  std::vector<int> tab = {2, 0, 1};
  int* pt = dup(tab);
  float *dk = dup(k), *dv = dup(v);
  std::vector<KvNvfp4Block> zero((size_t)rows * 32);
  KvNvfp4Block *kc = dup(zero), *vc = dup(zero), *ks = dup(zero), *vs = dup(zero);
  k_store_kv_nvfp4<<<P * 4, 128>>>(dk, dv, kc, vc, P, base, pt);
  int* dp = dup(std::vector<int>{base});
  for (int t = 0; t < P; t++) {
    int pos = base + t;
    TCK(hipMemcpy(dp, &pos, sizeof pos, hipMemcpyHostToDevice));
    k_store_kv_nvfp4<<<4, 128>>>(dk + (size_t)t * 512, dv + (size_t)t * 512,
                                 ks, vs, 1, 0, pt, dp);
  }
  auto hk = nvfp4_get(kc, zero.size()), hv = nvfp4_get(vc, zero.size());
  auto sk = nvfp4_get(ks, zero.size()), sv = nvfp4_get(vs, zero.size());
  check("nvfp4_batch_vs_step",
        memcmp(hk.data(), sk.data(), hk.size() * sizeof(KvNvfp4Block)) ||
        memcmp(hv.data(), sv.data(), hv.size() * sizeof(KvNvfp4Block)), 0);

  double bad = 0;
  std::vector<KvNvfp4Block> ek = zero, ev = zero;
  auto reference = [&](const std::vector<float>& x, std::vector<KvNvfp4Block>& expected) {
    for (int t = 0; t < P; t++) for (int g = 0; g < 32; g++) {
      float mx = 0;
      for (int j = 0; j < 16; j++) mx = std::max(mx, fabsf(x[(size_t)t * 512 + g * 16 + j]));
      int pos = base + t, row = tab[pos / KV_PAGE] * KV_PAGE + pos % KV_PAGE;
      auto& b = expected[(size_t)row * 32 + g];
      b.scale = __float2half_rn(mx == 0 ? 0.f : std::min(std::max(mx / 6.f, 0x1p-24f), 65504.f));
      float s = __half2float(b.scale);
      for (int j = 0; j < 8; j++) {
        uint8_t lo = f32_to_e2m1_rn(x[(size_t)t * 512 + g * 16 + 2 * j + 0], s);
        uint8_t hi = f32_to_e2m1_rn(x[(size_t)t * 512 + g * 16 + 2 * j + 1], s);
        b.q[j] = (uint8_t)(lo | (hi << 4));
      }
    }
  };
  reference(k, ek); reference(v, ev);
  for (size_t i = 0; i < hk.size(); i++)
    bad += memcmp(&hk[i], &ek[i], sizeof(KvNvfp4Block)) != 0 ||
           memcmp(&hv[i], &ev[i], sizeof(KvNvfp4Block)) != 0;
  check("nvfp4_paged_cpu_reference", bad, 0);

  // Verify fused k_qsa_prep_p1<4> matches unfused norm + rope + k_store_kv_nvfp4 bit-for-bit.
  {
    const int hq = 16, pos_v = base + 5;
    std::vector<float> qg(hq * 512), qnw(256), knw(256), kb0(512), vb0(512);
    for (auto& x : qg) x = frand();
    for (auto& x : qnw) x = frand() * 0.2f;
    for (auto& x : knw) x = frand() * 0.2f;
    for (auto& x : kb0) x = frand() * 2.f;
    for (auto& x : vb0) x = frand() * 2.f;
    float *dqg = dup(qg), *dqnw = dup(qnw), *dknw = dup(knw);
    float *dkb1 = dup(kb0), *dkb2 = dup(kb0), *dvb = dup(vb0);
    float *dqs1 = dalloc(hq * 256), *dgs1 = dalloc(hq * 256);
    float *dqs2 = dalloc(hq * 256), *dgs2 = dalloc(hq * 256);
    KvNvfp4Block *kf1 = dup(zero), *vf1 = dup(zero), *kf2 = dup(zero), *vf2 = dup(zero);
    int* dpos = dup(std::vector<int>{pos_v});
    rope_tab_ensure_all(1e7, 64);
    k_qsa_prep_p1<4><<<hq + 2, 256>>>(dqg, dqnw, dqs1, dgs1, dkb1, dvb, dknw,
                                      kf1, vf1, nullptr, pt, dpos, nullptr, 1e-6f);
    k_qsa_qsplit<<<hq, 256>>>(dqg, dqnw, dqs2, dgs2, 256, 1e-6f);
    k_rmsnorm_zc_grouped<<<2, 256>>>(dkb2, dknw, dkb2, 256, 1e-6f, 1);
    k_rope<<<(hq * 32 + 127) / 128, 128>>>(dqs2, hq, 256, 64, dpos, 1e7, nullptr);
    k_rope<<<(2 * 32 + 127) / 128, 128>>>(dkb2, 2, 256, 64, dpos, 1e7, nullptr);
    k_store_kv_nvfp4<<<4, 128>>>(dkb2, dvb, kf2, vf2, 1, 0, pt, dpos);
    auto hkf1 = nvfp4_get(kf1, zero.size()), hvf1 = nvfp4_get(vf1, zero.size());
    auto hkf2 = nvfp4_get(kf2, zero.size()), hvf2 = nvfp4_get(vf2, zero.size());
    check("nvfp4_prep_p1_vs_store",
          memcmp(hkf1.data(), hkf2.data(), hkf1.size() * sizeof(KvNvfp4Block)) ||
          memcmp(hvf1.data(), hvf2.data(), hvf1.size() * sizeof(KvNvfp4Block)), 0);
    for (void* p : {(void*)dqg, (void*)dqnw, (void*)dknw, (void*)dkb1, (void*)dkb2,
                    (void*)dvb, (void*)dqs1, (void*)dgs1, (void*)dqs2, (void*)dgs2,
                    (void*)kf1, (void*)vf1, (void*)kf2, (void*)vf2, (void*)dpos}) TCK(hipFree(p));
  }

  for (void* p : {(void*)pt, (void*)dk, (void*)dv, (void*)kc, (void*)vc,
                  (void*)ks, (void*)vs, (void*)dp}) TCK(hipFree(p));

  // Dense and sparse attention (decode + WMMA + paged + NaN-poisoned future mask)
  // compared against explicit dequantization so scale/nibble bugs cannot hide.
  for (int sparse = 0; sparse < 2; sparse++) {
    const int b = sparse ? g_index_first : KV_PAGE - 2, N = b + 4;
    const int nr = ((N + KV_PAGE - 1) / KV_PAGE) * KV_PAGE;
    std::vector<float> kh((size_t)nr * 512), vh(kh.size()), q(4 * 6144);
    for (auto& x : kh) x = frand();
    for (auto& x : vh) x = frand();
    for (auto& x : q) x = frand();
    auto* kf = dup(kh); auto* vf = dup(vh); auto* dq = dup(q);
    std::vector<KvNvfp4Block> empty((size_t)nr * 32);
    auto* kn = dup(empty); auto* vn = dup(empty);
    k_store_kv_nvfp4<<<nr * 4, 128>>>(kf, vf, kn, vn, nr, 0);
    auto kr = nvfp4_get(kn, empty.size()), vr = nvfp4_get(vn, empty.size());
    std::vector<uint16_t> kb(kh.size()), vb(vh.size());
    for (size_t i = 0; i < kh.size(); i++) {
      kh[i] = nvfp4_ref_elem(kr[i / 16], (int)(i & 15));
      vh[i] = nvfp4_ref_elem(vr[i / 16], (int)(i & 15));
      kb[i] = bf16_bits(kh[i]); vb[i] = bf16_bits(vh[i]);
    }
    TCK(hipMemcpy(kf, kh.data(), kh.size() * 4, hipMemcpyHostToDevice));
    TCK(hipMemcpy(vf, vh.data(), vh.size() * 4, hipMemcpyHostToDevice));
    auto* kbf = dup(kb); auto* vbf = dup(vb);
    std::vector<int> tabs(nr / KV_PAGE), sel(4 * g_index_budget);
    for (size_t i = 0; i < tabs.size(); i++) tabs[i] = (int)tabs.size() - 1 - (int)i;
    for (int r = 0; r < 4; r++) for (int i = 0; i < g_index_budget; i++)
      sel[(size_t)r * g_index_budget + i] = (i * 13 + r) % ((b + r + 1) / 4);
    auto* dt = dup(tabs); auto* ds = dup(sel);
    auto kp = empty, vp = empty;
    for (int t = 0; t < nr; t++) {
      int pr = tabs[t / KV_PAGE] * KV_PAGE + t % KV_PAGE;
      memcpy(kp.data() + (size_t)pr * 32, kr.data() + (size_t)t * 32, KV_NVFP4_ROW_BYTES);
      memcpy(vp.data() + (size_t)pr * 32, vr.data() + (size_t)t * 32, KV_NVFP4_ROW_BYTES);
    }
    auto* pk = dup(kp); auto* pv = dup(vp);
    float *a = dalloc(q.size()), *ref = dalloc(q.size()), *paged = dalloc(q.size());
    int* pos = dup(std::vector<int>{N - 1});
    float *pm = dalloc(2 * QSA_DEC_NSPLIT * 12 * 2),
          *pa = dalloc(2 * QSA_DEC_NSPLIT * 12 * 256);
    k_qsa_flash<true, false, KvNvfp4Block, true><<<dim3(QSA_DEC_NSPLIT, 2), 128>>>(
        dq, pk, pv, a, 1, 256, 2, 24, sparse ? ds : nullptr, 0, pos, pa, pm, 0, dt);
    k_qsa_flash_combine<<<dim3(12, 2), 64>>>(pm, pa, a, 12, 256, pos);
    k_qsa_flash<true, false, float, true><<<dim3(QSA_DEC_NSPLIT, 2), 128>>>(
        dq, kf, vf, ref, 1, 256, 2, 24, sparse ? ds : nullptr, 0, pos, pa, pm);
    k_qsa_flash_combine<<<dim3(12, 2), 64>>>(pm, pa, ref, 12, 256, pos);
    auto ah = dget(a, 6144), rh = dget(ref, 6144);
    double err = 0;
    for (size_t i = 0; i < ah.size(); i++) err = std::max(err, fabs((double)ah[i] - rh[i]));
    check(sparse ? "nvfp4_sparse_decode" : "nvfp4_dense_decode", err, 2e-6);
    if (sparse) {
      k_qsa_wmma<false><<<dim3(4, 2), 256>>>(dq, kn, vn, nullptr, a, 4, 256, 2, 24, ds, b, b);
      k_qsa_wmma<false, true><<<dim3(4, 2), 256>>>(dq, pk, pv, nullptr, paged, 4, 256, 2, 24, ds, b, b, dt);
      k_qsa_wmma<false><<<dim3(4, 2), 256>>>(dq, kbf, vbf, nullptr, ref, 4, 256, 2, 24, ds, b, b);
    } else {
      k_qsa_wmma<false, false, true><<<dim3(4, 2), 256>>>(dq, kn, vn, nullptr, a, 4, 256, 2, 24, nullptr, b, b);
      k_qsa_wmma<false, true, true><<<dim3(4, 2), 256>>>(dq, pk, pv, nullptr, paged, 4, 256, 2, 24, nullptr, b, b, dt);
      k_qsa_wmma<false, false, true><<<dim3(4, 2), 256>>>(dq, kbf, vbf, nullptr, ref, 4, 256, 2, 24, nullptr, b, b);
    }
    ah = dget(a, q.size()); rh = dget(ref, q.size()); auto ph = dget(paged, q.size());
    err = 0;
    for (size_t i = 0; i < ah.size(); i++) err = std::max(err, fabs((double)ah[i] - rh[i]));
    check(sparse ? "nvfp4_sparse_wmma_reference" : "nvfp4_dense_wmma_reference", err, 2e-5);
    check(sparse ? "nvfp4_sparse_wmma_paged" : "nvfp4_dense_wmma_paged",
          memcmp(ah.data(), ph.data(), ah.size() * 4) != 0, 0);
    // Poisoning future V with NaN scale (0x7e00) must not perturb accepted verify rows.
    std::vector<KvNvfp4Block> nan_row(32);
    uint16_t nan_h = 0x7e00;
    for (auto& blk : nan_row) {
      memcpy(&blk.scale, &nan_h, 2);
      memset(blk.q, 0x77, 8);
    }
    TCK(hipMemcpy(vn + (size_t)(b + 3) * 32, nan_row.data(), KV_NVFP4_ROW_BYTES, hipMemcpyHostToDevice));
    if (sparse)
      k_qsa_wmma<false><<<dim3(3, 2), 256>>>(dq, kn, vn, nullptr, a, 3, 256, 2, 24, ds, b, b);
    else
      k_qsa_wmma<false, false, true><<<dim3(3, 2), 256>>>(dq, kn, vn, nullptr, a, 3, 256, 2, 24, nullptr, b, b);
    auto first3 = dget(a, 3 * 6144);
    check(sparse ? "nvfp4_sparse_future_nan_mask" : "nvfp4_dense_future_nan_mask",
          memcmp(ah.data(), first3.data(), first3.size() * 4) != 0, 0);
    for (void* p : {(void*)kf, (void*)vf, (void*)dq, (void*)kn, (void*)vn,
                    (void*)kbf, (void*)vbf, (void*)dt, (void*)ds, (void*)pk,
                    (void*)pv, (void*)a, (void*)ref, (void*)paged, (void*)pos,
                    (void*)pm, (void*)pa}) TCK(hipFree(p));
  }
}
