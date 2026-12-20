// Next-token sampling on the host: temperature, top-k, top-p.
// The passes over the vocabulary (maximum, candidates, exp) are AVX-512 kernels in cpu_expert.cpp:
// a scalar exp over most of 131,072 logits cost about a millisecond per sampled row.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "cpu_expert.hpp"

namespace nc {

struct SamplerParams {
    float temperature = 0.7f;   // <= 0: greedy
    float top_p = 1.0f;
    int   top_k = 0;            // 0: off
    uint64_t seed = 0;          // 0: random
};

class Sampler {
public:
    explicit Sampler(const SamplerParams & p) : p_(p), rng_(p.seed ? p.seed : std::random_device{}()) {}

    int32_t sample(const float * logits, int n) {
        if (p_.temperature <= 0.0f) return (int32_t) vec_argmax(logits, n);
        // candidates, in token order: nothing more than 40 nats below the best can matter
        const float mx = vec_max(logits, n);
        vals_.resize((size_t) n + 16); ids_.resize((size_t) n + 16);
        cnt_ = vec_select_ge(logits, n, mx - 40.0f * p_.temperature, vals_.data(), ids_.data());
        if (cnt_ <= 0) { cnt_ = 0; return (int32_t) (std::max_element(logits, logits + n) - logits); }   // (NaN logits)
        double sum = vec_exp_scaled(vals_.data(), cnt_, mx, 1.0f / p_.temperature);    // vals: probabilities, the best one is 1
        if (p_.top_k > 0 && cnt_ > p_.top_k) sum = keep_top(p_.top_k, 0.0);
        if (p_.top_p < 1.0f) sum = keep_top(0, p_.top_p * sum);
        const double r = std::uniform_real_distribution<double>(0.0, sum)(rng_);
        return ids_[vec_pick(vals_.data(), cnt_, r)];
    }
    // the candidates the last sample() drew from (tests)
    std::vector<int32_t> last_candidates() const { return std::vector<int32_t>(ids_.begin(), ids_.begin() + cnt_); }

private:
    struct C { float l; int32_t id; };
    // Keeps the k most probable candidates (k > 0), or the most probable ones until their sum
    // reaches `mass`; returns the sum of those kept. No sort of the whole vocabulary (6 ms): the
    // values are counted by power of two, every bucket above the one where the limit falls stays
    // as a whole, and only that bucket is ordered.
    double keep_top(int k, double mass) {
        int count[64]; double bsum[64];
        vec_buckets(vals_.data(), cnt_, count, bsum);
        int bb = 0, have = 0; double acc = 0;
        for (; bb < 63; ++bb) {
            if (k > 0 ? have + count[bb] >= k : acc + bsum[bb] >= mass) break;
            have += count[bb]; acc += bsum[bb];
        }
        cand_.clear();
        int m = 0;
        for (int i = 0; i < cnt_; ++i) {
            const int b = bucket_of(vals_[i]);
            if (b < bb) { vals_[m] = vals_[i]; ids_[m] = ids_[i]; ++m; }
            else if (b == bb) cand_.push_back({vals_[i], ids_[i]});
        }
        const auto by_value = [](const C & a, const C & b) { return a.l > b.l; };
        size_t take;
        if (k > 0) {
            take = std::min(cand_.size(), (size_t) (k - have));
            if (take < cand_.size()) std::nth_element(cand_.begin(), cand_.begin() + take, cand_.end(), by_value);
            for (size_t i = 0; i < take; ++i) acc += cand_[i].l;
        } else {
            std::sort(cand_.begin(), cand_.end(), by_value);
            for (take = 0; take < cand_.size() && acc < mass; ++take) acc += cand_[take].l;
        }
        for (size_t i = 0; i < take; ++i) { vals_[m] = cand_[i].l; ids_[m] = cand_[i].id; ++m; }
        cnt_ = m;
        return acc;
    }
    SamplerParams p_;
    std::mt19937_64 rng_;
    std::vector<C> cand_;
    std::vector<float> vals_;
    std::vector<int32_t> ids_;
    int cnt_ = 0;
};

} // namespace nc
