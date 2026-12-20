// the vectorized sampler against the scalar one it replaced: same token for the same seed
#include "sampler.hpp"
#include <cstdio>
#include <chrono>
struct Old {
    nc::SamplerParams p_; std::mt19937_64 rng_; struct C { float l; int32_t id; }; std::vector<C> cand_;
    explicit Old(const nc::SamplerParams & p) : p_(p), rng_(p.seed) {}
    int32_t sample(const float * logits, int n) {
        if (p_.temperature <= 0.0f) return (int32_t) (std::max_element(logits, logits + n) - logits);
        const float mx = *std::max_element(logits, logits + n);
        const float floor = mx - 40.0f * p_.temperature;
        cand_.clear();
        for (int i = 0; i < n; ++i) if (logits[i] >= floor) cand_.push_back({logits[i], i});
        auto by_logit = [](const C & a, const C & b) { return a.l > b.l; };
        if (p_.top_k > 0 && (int) cand_.size() > p_.top_k) { std::nth_element(cand_.begin(), cand_.begin() + p_.top_k, cand_.end(), by_logit); cand_.resize(p_.top_k); }
        double sum = 0;
        for (C & c : cand_) { c.l = std::exp((c.l - mx) / p_.temperature); sum += c.l; }
        if (p_.top_p < 1.0f) {
            std::sort(cand_.begin(), cand_.end(), by_logit);
            double acc = 0; size_t keep = cand_.size();
            for (size_t i = 0; i < cand_.size(); ++i) { acc += cand_[i].l; if (acc >= p_.top_p * sum) { keep = i + 1; break; } }
            cand_.resize(keep); sum = acc;
        }
        double r = std::uniform_real_distribution<double>(0.0, sum)(rng_);
        for (const C & c : cand_) { r -= c.l; if (r <= 0) return c.id; }
        return cand_.back().id;
    }
    std::vector<int32_t> last() const { std::vector<int32_t> v; for (auto & c : cand_) v.push_back(c.id); return v; }
};
int main() {
    const int V = 131072, R = 300;
    std::mt19937 g(1); std::normal_distribution<float> nd(0, 3.0f);
    std::vector<float> lg((size_t) R * V);
    for (auto & v : lg) v = nd(g);
    for (int r = 0; r < R; ++r) for (int k = 0; k < 5; ++k) lg[(size_t) r * V + (g() % V)] += 6.0f + (g() % 8);   // a few likely tokens
    struct Cfg { float t, p; int k; } cfgs[] = {{0.7f, 1, 0}, {1.0f, 1, 0}, {0.3f, 1, 0}, {0.7f, 0.95f, 0}, {0.7f, 1, 40}, {1.0f, 0.9f, 50}, {0, 1, 0}, {1.5f, 0.999f, 0}, {0.7f, 0.5f, 0}, {0.7f, 0.99f, 1000}, {0.7f, 1, 1}, {0.7f, 1e-6f, 0}};
    int bad = 0;
    for (auto c : cfgs) {
        nc::SamplerParams sp; sp.temperature = c.t; sp.top_p = c.p; sp.top_k = c.k; sp.seed = 42;
        nc::Sampler a(sp); Old b(sp);
        int diff = 0, sets = 0, sizes = 0; long kept = 0; double ta = 0, tb = 0;
        for (int r = 0; r < R; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            const int x = a.sample(lg.data() + (size_t) r * V, V);
            auto t1 = std::chrono::steady_clock::now();
            const int y = b.sample(lg.data() + (size_t) r * V, V);
            auto t2 = std::chrono::steady_clock::now();
            ta += std::chrono::duration<double, std::micro>(t1 - t0).count(); tb += std::chrono::duration<double, std::micro>(t2 - t1).count();
            if (c.t > 0) {
                auto u = a.last_candidates(), v = b.last();
                std::sort(u.begin(), u.end()); std::sort(v.begin(), v.end());
                const bool same_set = u == v;
                sets += !same_set; kept += u.size();
                // (a tie at the limit may keep another token of the same probability)
                if (!same_set && std::abs((long) u.size() - (long) v.size()) > 1) ++sizes;
            }
            diff += x != y;
        }
        const bool ordered = c.p >= 1 && c.k == 0;       // the new sampler draws in token order: the same token only then
        printf("T %.1f top_p %.3f top_k %d: tokens differ %d of %d%s, candidate sets differ %d (sizes %d), %.0f kept; new %.0f us, old %.0f us per row\n", c.t, c.p, c.k, diff, R, ordered ? "" : " (other order)", sets, sizes, (double) kept / R, ta / R, tb / R);
        bad += (ordered ? diff : 0) + sizes;
    }
    printf("%s\n", bad ? "FAILED" : "ok");
    return bad != 0;
}
