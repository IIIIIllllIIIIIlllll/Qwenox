// Unit tests for HostSampler alignment with llama.cpp sampling semantics:
//   chain order: logit_bias -> penalties -> top_k -> top_p -> min_p -> temperature -> dist
// Covers dense prepare(), sparse prepare_sparse(), greedy() with bias/penalties,
// boundary values (top_k=0/513/vocab/INT_MAX, top_p=0/1, min_p=0/1), and residual draws.

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../src/engine/host_sampler.h"

namespace {

int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
  if (!cond) {
    fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    g_fail++;
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

bool near(float a, float b, float tol = 1e-5f) {
  return fabsf(a - b) <= tol;
}

// Helper: extract top-k (val desc, id asc) from corrected logits, matching GPU sms_topk_rows.
void extract_topk(const std::vector<float>& corrected, int k,
                  std::vector<int>& out_ids, std::vector<float>& out_vals) {
  std::vector<int> idx(corrected.size());
  for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)i;
  std::sort(idx.begin(), idx.end(), [&](int a, int b) {
    if (corrected[a] != corrected[b]) return corrected[a] > corrected[b];
    return a < b;
  });
  out_ids.resize(k);
  out_vals.resize(k);
  for (int i = 0; i < k; i++) {
    out_ids[i] = idx[i];
    out_vals[i] = corrected[idx[i]];
  }
}

void test_chain_order_temp_after_top_p_min_p() {
  // Raw logits [1.0, 0.0]:
  //   raw softmax (T=1.0) = [0.7310586, 0.2689414]
  //   top_p = 0.80 -> cum(0) = 0.7311 < 0.80 -> keeps BOTH tokens
  //   min_p = 0.20 -> min_logit = 1.0 + ln(0.2) = -0.6094 <= 0.0 -> keeps BOTH tokens
  //   temperature = 0.5 -> scaled logits [2.0, 0.0] -> probs [0.880797, 0.119203]
  // (Temperature-first would have dropped token 1 under both top_p and min_p.)
  HostSampler s;
  s.temp = 0.5f;
  s.top_k = 0;
  s.top_p = 0.8f;
  s.min_p = 0.2f;

  std::vector<float> logits = {1.0f, 0.0f};
  s.prepare(logits);
  CHECK(s.cand.size() == 2);
  const float p0 = 1.0f / (1.0f + expf(-2.0f));
  const float p1 = 1.0f - p0;
  CHECK(near(logits[0], p0));
  CHECK(near(logits[1], p1));

  // Reverse check: high temperature (T=2.0) must NOT rescue a token below raw min_p.
  //   min_p = 0.5 -> min_logit = 1.0 + ln(0.5) = 0.30685 > 0.0 -> drops token 1.
  HostSampler s2;
  s2.temp = 2.0f;
  s2.top_k = 0;
  s2.top_p = 1.0f;
  s2.min_p = 0.5f;
  std::vector<float> logits2 = {1.0f, 0.0f};
  s2.prepare(logits2);
  CHECK(s2.cand.size() == 1);
  CHECK(s2.cand[0] == 0);
  CHECK(near(logits2[0], 1.0f));
  CHECK(near(logits2[1], 0.0f));
}

void test_top_p_boundaries() {
  // top_p = 0.0 keeps only the single top candidate (tie-broken by lowest id).
  {
    HostSampler s;
    s.temp = 1.0f;
    s.top_k = 0;
    s.top_p = 0.0f;
    s.min_p = 0.0f;
    std::vector<float> logits = {0.5f, 2.0f, 2.0f, 1.0f};
    s.prepare(logits);
    CHECK(s.cand.size() == 1);
    CHECK(s.cand[0] == 1);
    CHECK(near(logits[1], 1.0f));
    CHECK(near(logits[2], 0.0f));
  }

  // top_p = 1.0 disables top_p (keeps all positive-probability tokens).
  {
    HostSampler s;
    s.temp = 1.0f;
    s.top_k = 0;
    s.top_p = 1.0f;
    s.min_p = 0.0f;
    std::vector<float> logits = {2.0f, 1.0f, 0.0f, -1.0f};
    s.prepare(logits);
    CHECK(s.cand.size() == 4);
    float sum = 0.0f;
    for (float p : logits) {
      CHECK(p > 0.0f);
      sum += p;
    }
    CHECK(near(sum, 1.0f));
  }

  // Large vocab (> 1024) exercises adaptive partial_sort in top_p.
  {
    const int V = 2048;
    std::vector<float> logits(V, -5.0f);
    logits[1500] = 3.0f;
    logits[300] = 2.5f;
    logits[1900] = 1.0f;
    HostSampler s;
    s.temp = 0.7f;
    s.top_k = 0;
    s.top_p = 0.85f;
    s.min_p = 0.0f;
    s.prepare(logits);
    // Raw exp diffs: 1500->1.0, 300->0.6065, 1900->0.1353, 2045 others->2045*exp(-8)=0.686.
    // Total ≈ 2.4278; 0.85 * total ≈ 2.0636.
    // cum(1500) = 1.0, cum(+300) = 1.6065, cum(+1900) = 1.7418 < 2.0636 -> triggers full sort!
    CHECK(s.cand.size() > 3);
    CHECK(s.cand[0] == 1500);
    CHECK(s.cand[1] == 300);
    CHECK(s.cand[2] == 1900);
    float sum = 0.0f;
    for (int id : s.cand) sum += logits[id];
    CHECK(near(sum, 1.0f, 1e-4f));
  }
}

void test_min_p_boundaries() {
  // min_p = 1.0 keeps only max-logit token(s) (including exact ties).
  HostSampler s;
  s.temp = 1.0f;
  s.top_k = 0;
  s.top_p = 1.0f;
  s.min_p = 1.0f;
  std::vector<float> logits = {1.0f, 3.0f, 2.999f, 3.0f};
  s.prepare(logits);
  CHECK(s.cand.size() == 2);
  CHECK(near(logits[1], 0.5f));
  CHECK(near(logits[3], 0.5f));
  CHECK(near(logits[0], 0.0f));
  CHECK(near(logits[2], 0.0f));
}

void test_top_k_large_and_extremes() {
  const int V = 600;
  std::vector<float> base(V);
  for (int i = 0; i < V; i++) base[i] = 0.01f * (float)i;

  // top_k = 513 (> 512) must keep 513 candidates, not truncate to 512.
  {
    HostSampler s;
    s.temp = 1.0f;
    s.top_k = 513;
    s.top_p = 1.0f;
    s.min_p = 0.0f;
    std::vector<float> l = base;
    s.prepare(l);
    CHECK(s.cand.size() == 513);
  }

  // top_k = V and top_k = INT_MAX must behave identically to top_k = 0.
  std::vector<float> l0 = base, lv = base, lmax = base;
  HostSampler s0, sv, smax;
  s0.temp = sv.temp = smax.temp = 0.8f;
  s0.top_p = sv.top_p = smax.top_p = 1.0f;
  s0.min_p = sv.min_p = smax.min_p = 0.0f;
  s0.top_k = 0;
  sv.top_k = V;
  smax.top_k = INT_MAX;
  s0.prepare(l0);
  sv.prepare(lv);
  smax.prepare(lmax);
  CHECK(s0.cand.size() == (size_t)V);
  CHECK(sv.cand.size() == (size_t)V);
  CHECK(smax.cand.size() == (size_t)V);
  for (int i = 0; i < V; i++) {
    CHECK(near(l0[i], lv[i]));
    CHECK(near(l0[i], lmax[i]));
  }
}

void test_dense_vs_sparse_equivalence() {
  std::vector<float> base = {
      0.2f, 3.1f, -1.5f, 2.7f, 2.7f, 1.9f, 0.0f, 3.5f, -0.4f, 2.1f,
      1.2f, -2.0f, 2.4f, 0.8f, 3.0f, 1.5f
  };
  const int ks[] = {1, 5, 10};
  const float ps[] = {0.0f, 0.5f, 0.9f, 1.0f};
  const float mps[] = {0.0f, 0.05f, 0.4f, 1.0f};
  const float ts[] = {0.3f, 0.8f, 1.0f, 1.7f};

  for (int k : ks) {
    for (float tp : ps) {
      for (float mp : mps) {
        for (float t : ts) {
          HostSampler sd, ss;
          sd.temp = ss.temp = t;
          sd.top_k = ss.top_k = k;
          sd.top_p = ss.top_p = tp;
          sd.min_p = ss.min_p = mp;

          std::vector<float> dense = base;
          sd.prepare(dense);

          std::vector<int> tids;
          std::vector<float> tvals;
          extract_topk(base, k, tids, tvals);
          HostSampler::SDist sdist;
          ss.prepare_sparse(tids.data(), tvals.data(), k, sdist);

          CHECK(sd.cand.size() == sdist.ids.size());
          for (size_t i = 0; i < base.size(); i++) {
            const float sp = HostSampler::sdist_prob(sdist, (int)i);
            CHECK(near(dense[i], sp, 1e-5f));
          }
        }
      }
    }
  }

  // Also verify prepare_sparse handles unsorted inputs identically.
  std::vector<int> uids = {3, 7, 1, 4, 14};
  std::vector<float> uvals = {2.7f, 3.5f, 3.1f, 2.7f, 3.0f};
  HostSampler ss;
  ss.temp = 0.6f;
  ss.top_k = 5;
  ss.top_p = 0.8f;
  ss.min_p = 0.1f;
  HostSampler::SDist sdist;
  ss.prepare_sparse(uids.data(), uvals.data(), 5, sdist);
  HostSampler sd = ss;
  std::vector<float> dense = base;
  sd.prepare(dense);
  CHECK(sd.cand.size() == sdist.ids.size());
  for (size_t i = 0; i < base.size(); i++)
    CHECK(near(dense[i], HostSampler::sdist_prob(sdist, (int)i), 1e-5f));
}

void test_greedy_bias_and_penalties() {
  // Greedy with logit_bias bans top token.
  {
    HostSampler s;
    s.bias = {{2, -100.0f}};
    std::vector<float> logits = {0.5f, 1.5f, 5.0f, 1.0f};
    const int tok = s.greedy(logits);
    CHECK(tok == 1);
  }

  // Greedy with logit_bias + llama_penalties: bias applies BEFORE penalties
  // (matching llama.cpp chain: logit_bias -> penalties -> greedy).
  // Token 0 starts at -1.0, bias +3.0 -> +2.0 (positive), then repeat_penalty 2.0
  // divides by 2.0 -> +1.0, minus presence 0.25 -> +0.75.
  // (If penalties ran before bias, -1.0 * 2.0 - 0.25 + 3.0 = +0.75... pick asymmetric numbers!)
  // Token 0: raw -1.0, bias +4.0 -> +3.0 (positive) -> /2.0 = +1.5 -> -0.1 = +1.4.
  // If penalties ran first: -1.0 * 2.0 - 0.1 = -2.1 -> +4.0 = +1.9.
  // Token 1: raw +1.6. So bias-first picks token 1 (+1.6 > +1.4), penalty-first would pick 0 (+1.9 > +1.6)!
  {
    HostSampler s;
    s.llama_penalties = true;
    s.llama.configure(64, 2.0f, 0.0f, 0.1f, 64);
    s.seed_prompt({0});
    s.bias = {{0, 4.0f}};
    std::vector<float> logits = {-1.0f, 1.6f};
    const int tok = s.greedy(logits);
    CHECK(tok == 1);
    CHECK(near(logits[0], 1.4f));
  }
}

void test_residual_and_degenerate() {
  // Residual draws only from tokens where p[i] > q[i], reports log(p[sel]).
  HostSampler s;
  s.rng = 42;
  std::vector<float> p = {0.2f, 0.5f, 0.3f};
  std::vector<float> q = {0.4f, 0.3f, 0.3f};
  float lp = 0.0f;
  const int sel = s.sample_residual(p, q, &lp);
  CHECK(sel == 1);
  CHECK(near(lp, logf(0.5f)));

  HostSampler::SDist sp{{0, 1, 2}, {0.2f, 0.5f, 0.3f}};
  HostSampler::SDist sq{{0, 1, 2}, {0.4f, 0.3f, 0.3f}};
  float slp = 0.0f;
  const int ssel = s.sample_residual_sparse(sp, sq, &slp);
  CHECK(ssel == 1);
  CHECK(near(slp, logf(0.5f)));

  // Degenerate all -INFINITY logits must not produce NaN or empty support.
  HostSampler d;
  d.temp = 1.0f;
  d.top_k = 0;
  d.top_p = 0.9f;
  d.min_p = 0.1f;
  std::vector<float> infs = {-INFINITY, -INFINITY, -INFINITY};
  d.prepare(infs);
  CHECK(d.cand.size() == 1);
  CHECK(d.cand[0] == 0);
  CHECK(near(infs[0], 1.0f));
}

}  // namespace

int main() {
  test_chain_order_temp_after_top_p_min_p();
  test_top_p_boundaries();
  test_min_p_boundaries();
  test_top_k_large_and_extremes();
  test_dense_vs_sparse_equivalence();
  test_greedy_bias_and_penalties();
  test_residual_and_degenerate();
  if (g_fail) {
    fprintf(stderr, "sampler_test: %d FAILED\n", g_fail);
    return 1;
  }
  printf("sampler_test: ALL PASS\n");
  return 0;
}
