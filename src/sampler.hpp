// Next-token sampling on the host: temperature, top-k, top-p.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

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
        if (p_.temperature <= 0.0f) return (int32_t) (std::max_element(logits, logits + n) - logits);
        // candidates: nothing more than 40 nats below the best can matter
        const float mx = *std::max_element(logits, logits + n);
        const float floor = mx - 40.0f * p_.temperature;
        cand_.clear();
        for (int i = 0; i < n; ++i) if (logits[i] >= floor) cand_.push_back({logits[i], i});
        auto by_logit = [](const C & a, const C & b) { return a.l > b.l; };
        if (p_.top_k > 0 && (int) cand_.size() > p_.top_k) {
            std::nth_element(cand_.begin(), cand_.begin() + p_.top_k, cand_.end(), by_logit);
            cand_.resize(p_.top_k);
        }
        double sum = 0;
        for (C & c : cand_) { c.l = std::exp((c.l - mx) / p_.temperature); sum += c.l; }
        if (p_.top_p < 1.0f) {
            std::sort(cand_.begin(), cand_.end(), by_logit);
            double acc = 0;
            size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) {
                acc += cand_[i].l;
                if (acc >= p_.top_p * sum) { keep = i + 1; break; }
            }
            cand_.resize(keep);
            sum = acc;
        }
        double r = std::uniform_real_distribution<double>(0.0, sum)(rng_);
        for (const C & c : cand_) { r -= c.l; if (r <= 0) return c.id; }
        return cand_.back().id;
    }

private:
    struct C { float l; int32_t id; };
    SamplerParams p_;
    std::mt19937_64 rng_;
    std::vector<C> cand_;
};

} // namespace nc
