#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "penalty_state.h"

// Host-side sampler aligned with llama.cpp's default sampler chain:
//   logit_bias -> penalties -> top_k -> top_p -> min_p -> temperature -> dist
// top_p and min_p operate on corrected raw logits (T = 1.0) before temperature
// scaling, matching llama_sampler_top_p_apply / llama_sampler_min_p_apply.
// top_p >= 1.0 disables top-p; top_p <= 0.0 keeps the single highest-logit
// candidate (tie-broken by lowest token id). min_p <= 0.0 disables min-p.
// top_k <= 0 or top_k >= vocab disables top-k.
// RNG is splitmix64: deterministic per (seed, emitted sequence).
struct HostSampler {
  float temp = 1.0f;
  float top_p = 1.0f;
  float min_p = 0.0f;
  int top_k = 0;
  uint64_t rng = 0;
  float presence = 0.0f;
  float frequency = 0.0f;
  bool llama_penalties = false;
  LlamaPenaltyState llama;
  std::vector<std::pair<int, float>> bias;
  std::unordered_map<int, int> hist;  // legacy mode: emitted token counts (not the prompt)
  std::vector<int> cand;              // scratch: candidate token ids
  std::vector<float> work;            // scratch: temporary weights / residual

  static uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  uint64_t next64() {  // splitmix64
    return mix64(rng += 0x9E3779B97F4A7C15ull);
  }

  double uniform() {
    return (double)(next64() >> 11) * (1.0 / 9007199254740992.0);
  }

  HostSampler fork_stream(uint64_t tag) const {
    HostSampler out = *this;
    out.rng = mix64(rng ^ tag);
    out.cand.clear();
    out.work.clear();
    return out;
  }

  void remember(int id) {
    hist[id]++;
    if (llama_penalties) llama.accept(id);
  }

  void seed_prompt(const std::vector<int>& ids) {
    if (!llama_penalties) return;
    for (int id : ids) llama.accept(id);
  }

  void correct(std::vector<float>& logits) {
    const int n = (int)logits.size();
    for (auto& b : bias)
      if (b.first >= 0 && b.first < n) logits[b.first] += b.second;
    if (llama_penalties) {
      llama.apply(logits);
    } else if (presence != 0.0f || frequency != 0.0f) {
      for (auto& h : hist)
        if (h.first >= 0 && h.first < n)
          logits[h.first] -= presence + frequency * (float)h.second;
    }
  }

  int greedy(std::vector<float>& logits) {
    correct(logits);
    int sel = 0;
    for (int i = 1; i < (int)logits.size(); i++)
      if (logits[i] > logits[sel]) sel = i;
    remember(sel);
    return sel;
  }

  // Convert raw logits in place to the normalized distribution after
  // bias -> penalties -> top_k -> top_p -> min_p -> temperature -> softmax.
  void prepare(std::vector<float>& logits) {
    correct(logits);
    const int n = (int)logits.size();
    cand.clear();
    if (n <= 0) return;

    auto cmp = [&](int a, int b) {
      if (logits[a] != logits[b]) return logits[a] > logits[b];
      return a < b;
    };

    // 1. top_k on corrected raw logits (<= 0 or >= n disables top_k).
    cand.resize(n);
    for (int i = 0; i < n; i++) cand[i] = i;
    if (top_k > 0 && top_k < n) {
      std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(), cmp);
      cand.resize(top_k);
    }

    // 2. top_p on raw logits (T = 1.0), matching llama_sampler_top_p_apply:
    //    >= 1.0 disables; <= 0.0 keeps only the single top candidate.
    bool sorted = false;
    if (top_p < 1.0f && !cand.empty()) {
      float lmax = -INFINITY;
      for (int id : cand) lmax = fmaxf(lmax, logits[id]);

      size_t k_sort = cand.size();
      if (cand.size() > 1024) {
        k_sort = 256;
        std::partial_sort(cand.begin(), cand.begin() + k_sort, cand.end(), cmp);
      } else {
        std::sort(cand.begin(), cand.end(), cmp);
        sorted = true;
      }

      if (top_p <= 0.0f || !std::isfinite(lmax)) {
        cand.resize(1);
      } else {
        double total = 0.0;
        for (int id : cand) total += (double)expf(logits[id] - lmax);
        const double target = (double)top_p * total;
        double cum = 0.0;
        size_t last_idx = cand.size();
        for (size_t i = 0; i < cand.size(); i++) {
          cum += (double)expf(logits[cand[i]] - lmax);
          if (cum >= target) {
            last_idx = i + 1;
            break;
          }
          if (!sorted && i + 1 == k_sort && k_sort < cand.size()) {
            std::sort(cand.begin() + k_sort, cand.end(), cmp);
            sorted = true;
          }
        }
        cand.resize(last_idx);
      }
      sorted = true;
    }

    // 3. min_p on raw logits (T = 1.0), matching llama_sampler_min_p_apply:
    //    logit >= max_logit + logf(min_p). <= 0.0 disables.
    if (min_p > 0.0f && !cand.empty()) {
      float lmax = -INFINITY;
      int best_id = cand[0];
      if (sorted) {
        lmax = logits[cand[0]];
      } else {
        for (int id : cand) {
          if (logits[id] > lmax || (logits[id] == lmax && id < best_id)) {
            lmax = logits[id];
            best_id = id;
          }
        }
      }
      if (std::isfinite(lmax)) {
        const float min_logit = lmax + logf(min_p);
        if (sorted) {
          size_t keep_n = 1;  // first token always matches
          for (; keep_n < cand.size(); keep_n++) {
            if (logits[cand[keep_n]] < min_logit) break;
          }
          cand.resize(keep_n);
        } else {
          std::vector<int> keep;
          keep.reserve(cand.size());
          for (int id : cand)
            if (logits[id] >= min_logit) keep.push_back(id);
          if (keep.empty()) keep.push_back(best_id);
          cand.swap(keep);
        }
      } else {
        cand.assign(1, best_id);
        sorted = true;
      }
    }

    // 4. temperature scaling + softmax normalization on surviving candidates.
    float lmax = -INFINITY;
    int best_id = cand[0];
    if (sorted) {
      lmax = logits[cand[0]];
    } else {
      for (int id : cand) {
        if (logits[id] > lmax || (logits[id] == lmax && id < best_id)) {
          lmax = logits[id];
          best_id = id;
        }
      }
    }
    work.resize(cand.size());
    double z = 0.0;
    if (std::isfinite(lmax)) {
      for (size_t j = 0; j < cand.size(); j++) {
        const float w = expf((logits[cand[j]] - lmax) / temp);
        work[j] = w;
        z += (double)w;
      }
    }
    std::fill(logits.begin(), logits.end(), 0.0f);
    if (z > 0.0) {
      size_t out_n = 0;
      for (size_t j = 0; j < cand.size(); j++) {
        const float p = (float)((double)work[j] / z);
        if (p > 0.0f) {
          logits[cand[j]] = p;
          cand[out_n++] = cand[j];
        }
      }
      if (out_n > 0) {
        cand.resize(out_n);
      } else {
        logits[best_id] = 1.0f;
        cand.assign(1, best_id);
      }
    } else {
      logits[best_id] = 1.0f;
      cand.assign(1, best_id);
    }
  }

  // Draw from a distribution produced by prepare(). Candidate order is kept
  // stable with the serial sampler so existing seeded behavior is unchanged.
  int draw_prepared(const std::vector<float>& probs, float* lp,
                    bool add_hist) {
    double z = 0;
    for (int i : cand) z += probs[i];
    double u = uniform() * z;
    int sel = cand.back();
    for (int i : cand) {
      u -= probs[i];
      if (u <= 0) { sel = i; break; }
    }
    if (lp) *lp = (float)(log((double)probs[sel]) - log(z));
    if (add_hist) remember(sel);
    return sel;
  }

  int sample(std::vector<float>& logits, float* lp) {
    prepare(logits);
    return draw_prepared(logits, lp, true);
  }

  // Standard speculative correction distribution: normalize max(p-q, 0).
  // The reported logprob remains the target probability p(token), matching
  // serial LOGPROBS semantics rather than the residual draw probability.
  int sample_residual(const std::vector<float>& p,
                      const std::vector<float>& q, float* lp) {
    const int n = (int)p.size();
    work.assign(n, 0.0f);
    cand.clear();
    double z = 0.0;
    for (int i = 0; i < n; i++) {
      float d = fmaxf(0.0f, p[i] - q[i]);
      if (d > 0.0f) {
        work[i] = d;
        cand.push_back(i);
        z += d;
      }
    }
    if (cand.empty() || z <= 0.0) {
      for (int i = 0; i < n; i++)
        if (p[i] > 0.0f) {
          work[i] = p[i];
          cand.push_back(i);
          z += p[i];
        }
    }
    double u = uniform() * z;
    int sel = cand.back();
    for (int i : cand) {
      u -= work[i];
      if (u <= 0.0) {
        sel = i;
        break;
      }
    }
    if (lp) *lp = p[sel] > 0.0f ? logf(p[sel]) : -INFINITY;
    return sel;
  }

  // ---- sparse candidates (GPU top-k path) ----
  // SDist is the sparse mirror of a prepare()d row: the candidate ids in draw
  // scan order and their normalized probabilities. prepare_sparse() replays
  // the post-top_k filter chain (top_p -> min_p -> temperature -> softmax)
  // on the exact top-k corrected raw logits supplied by the GPU.
  struct SDist {
    std::vector<int> ids;
    std::vector<float> pr;
  };

  void prepare_sparse(const int* ids, const float* vals, int k, SDist& out) {
    out.ids.clear();
    out.pr.clear();
    if (k <= 0) return;

    cand.assign(ids, ids + k);
    work.assign(vals, vals + k);

    // Ensure descending (logit desc, id asc) order. GPU sms_topk_rows already
    // supplies this order, so the O(k) check avoids sorting on the hot path.
    bool sorted = true;
    for (int j = 1; j < k; j++) {
      if (work[j] > work[j - 1] ||
          (work[j] == work[j - 1] && cand[j] < cand[j - 1])) {
        sorted = false;
        break;
      }
    }
    if (!sorted) {
      std::vector<int> ord(k);
      for (int j = 0; j < k; j++) ord[j] = j;
      std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (vals[a] != vals[b]) return vals[a] > vals[b];
        return ids[a] < ids[b];
      });
      for (int j = 0; j < k; j++) {
        cand[j] = ids[ord[j]];
        work[j] = vals[ord[j]];
      }
    }

    size_t keep_n = (size_t)k;
    const float lmax = work[0];

    // 2. top_p on raw logits (T = 1.0)
    if (top_p < 1.0f && keep_n > 0) {
      if (top_p <= 0.0f || !std::isfinite(lmax)) {
        keep_n = 1;
      } else {
        double total = 0.0;
        for (size_t j = 0; j < keep_n; j++)
          total += (double)expf(work[j] - lmax);
        const double target = (double)top_p * total;
        double cum = 0.0;
        size_t last_idx = keep_n;
        for (size_t j = 0; j < keep_n; j++) {
          cum += (double)expf(work[j] - lmax);
          if (cum >= target) {
            last_idx = j + 1;
            break;
          }
        }
        keep_n = last_idx;
      }
    }

    // 3. min_p on raw logits (T = 1.0)
    if (min_p > 0.0f && keep_n > 0) {
      if (std::isfinite(lmax)) {
        const float min_logit = lmax + logf(min_p);
        size_t m = 1;  // first token always matches
        for (; m < keep_n; m++) {
          if (work[m] < min_logit) break;
        }
        keep_n = m;
      } else {
        keep_n = 1;
      }
    }

    // 4. temperature scaling + softmax normalization
    double z = 0.0;
    if (std::isfinite(lmax)) {
      for (size_t j = 0; j < keep_n; j++) {
        const float w = expf((work[j] - lmax) / temp);
        work[j] = w;
        z += (double)w;
      }
    }
    if (z > 0.0) {
      out.ids.reserve(keep_n);
      out.pr.reserve(keep_n);
      for (size_t j = 0; j < keep_n; j++) {
        const float p = (float)((double)work[j] / z);
        if (p > 0.0f) {
          out.ids.push_back(cand[j]);
          out.pr.push_back(p);
        }
      }
      if (out.ids.empty()) {
        out.ids.push_back(cand[0]);
        out.pr.push_back(1.0f);
      }
    } else {
      out.ids.push_back(cand[0]);
      out.pr.push_back(1.0f);
    }
    cand = out.ids;
  }

  static float sdist_prob(const SDist& d, int id) {
    for (size_t j = 0; j < d.ids.size(); j++)
      if (d.ids[j] == id) return d.pr[j];
    return 0.0f;
  }

  int draw_sparse(const SDist& d, float* lp, bool add_hist) {
    double z = 0;
    for (float p : d.pr) z += p;
    double u = uniform() * z;
    size_t si = d.ids.size() - 1;
    for (size_t j = 0; j < d.ids.size(); j++) {
      u -= d.pr[j];
      if (u <= 0) { si = j; break; }
    }
    const int sel = d.ids[si];
    if (lp) *lp = (float)(log((double)d.pr[si]) - log(z));
    if (add_hist) remember(sel);
    return sel;
  }

  // Sparse residual: max(p-q, 0) renormalized. p's support suffices (d > 0
  // implies p > 0); ids are scanned in ascending order like the dense loop.
  int sample_residual_sparse(const SDist& p, const SDist& q, float* lp) {
    cand = p.ids;
    std::sort(cand.begin(), cand.end());
    work.clear();
    std::vector<int> sel_ids;
    std::vector<float> sel_w;
    double z = 0.0;
    for (int id : cand) {
      const float pv = sdist_prob(p, id);
      const float d = fmaxf(0.0f, pv - sdist_prob(q, id));
      if (d > 0.0f) {
        sel_ids.push_back(id);
        sel_w.push_back(d);
        z += d;
      }
    }
    if (sel_ids.empty() || z <= 0.0) {
      sel_ids.clear();
      sel_w.clear();
      z = 0.0;
      for (int id : cand) {
        const float pv = sdist_prob(p, id);
        if (pv > 0.0f) {
          sel_ids.push_back(id);
          sel_w.push_back(pv);
          z += pv;
        }
      }
    }
    double u = uniform() * z;
    int sel = sel_ids.back();
    for (size_t j = 0; j < sel_ids.size(); j++) {
      u -= sel_w[j];
      if (u <= 0.0) {
        sel = sel_ids[j];
        break;
      }
    }
    if (lp) {
      const float pv = sdist_prob(p, sel);
      *lp = pv > 0.0f ? logf(pv) : -INFINITY;
    }
    return sel;
  }

  // Dense residual against a 1-hot proposal q(excl) = 1: renormalized p(x) for x != excl.
  int sample_residual_onehot(const std::vector<float>& p, int excl, float* lp) {
    double z = 0.0;
    const int n = (int)p.size();
    for (int i = 0; i < n; i++)
      if (i != excl && p[i] > 0.0f) z += p[i];
    if (z <= 0.0) return draw_prepared(p, lp, false);
    double u = uniform() * z;
    int sel = -1;
    for (int i = 0; i < n; i++) {
      if (i == excl || p[i] <= 0.0f) continue;
      sel = i;
      u -= p[i];
      if (u <= 0.0) break;
    }
    if (sel < 0) return draw_prepared(p, lp, false);
    if (lp) *lp = p[sel] > 0.0f ? logf(p[sel]) : -INFINITY;
    return sel;
  }
};
