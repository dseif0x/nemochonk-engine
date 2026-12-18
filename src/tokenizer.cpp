#include "tokenizer.hpp"
#include "gguf.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>

namespace nc {

namespace {

#include "unicode_data.inc"

template <size_t N> bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}

enum : uint8_t { F_L = 1, F_N = 2, F_M = 4, F_WS = 8 };

uint8_t flags_of(uint32_t cp) {
    if (cp < 128) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return F_L;
        if (cp >= '0' && cp <= '9') return F_N;
        if ((cp >= 9 && cp <= 13) || (cp >= 0x1C && cp <= 0x20)) return F_WS;
        return 0;
    }
    uint8_t f = 0;
    if (in_ranges(k_ranges_L, cp)) f |= F_L;
    else if (in_ranges(k_ranges_N, cp)) f |= F_N;
    else if (in_ranges(k_ranges_M, cp)) f |= F_M;
    else if (in_ranges(k_ranges_WS, cp)) f |= F_WS;
    return f;
}

struct Cp { uint32_t cp; uint32_t off; uint8_t fl; };

// Valid UTF-8 only: the caller sanitizes first.
void decode_cpts(std::string_view s, std::vector<Cp> & out) {
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t c = (uint8_t) s[i];
        uint32_t cp; int n;
        if (c < 0x80) { cp = c; n = 1; }
        else if (c < 0xE0) { cp = c & 0x1F; n = 2; }
        else if (c < 0xF0) { cp = c & 0x0F; n = 3; }
        else { cp = c & 0x07; n = 4; }
        for (int k = 1; k < n; ++k) cp = (cp << 6) | ((uint8_t) s[i + k] & 0x3F);
        out.push_back({cp, (uint32_t) i, flags_of(cp)});
        i += n;
    }
}

// Invalid sequences become U+FFFD, as in llama.cpp.
std::string sanitize(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t c = (uint8_t) s[i];
        int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        bool ok = n > 0 && i + n <= s.size();
        for (int k = 1; ok && k < n; ++k) ok = ((uint8_t) s[i + k] & 0xC0) == 0x80;
        if (ok) { o.append(s.substr(i, n)); i += n; }
        else { o += "\xEF\xBF\xBD"; i += 1; }
    }
    return o;
}

void append_utf8(std::string & o, uint32_t cp) {
    if (cp < 0x80) o += (char) cp;
    else if (cp < 0x800) { o += (char) (0xC0 | (cp >> 6)); o += (char) (0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { o += (char) (0xE0 | (cp >> 12)); o += (char) (0x80 | ((cp >> 6) & 0x3F)); o += (char) (0x80 | (cp & 0x3F)); }
    else { o += (char) (0xF0 | (cp >> 18)); o += (char) (0x80 | ((cp >> 12) & 0x3F)); o += (char) (0x80 | ((cp >> 6) & 0x3F)); o += (char) (0x80 | (cp & 0x3F)); }
}

// GPT-2 byte encoding: printable bytes map to themselves, the rest to U+0100...
struct ByteMap {
    uint32_t enc[256];
    std::unordered_map<uint32_t, uint8_t> dec;
    ByteMap() {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            enc[b] = keep ? b : 256 + n++;
            dec[enc[b]] = (uint8_t) b;
        }
    }
};
const ByteMap & byte_map() { static const ByteMap m; return m; }

inline bool is_upper_cls(const Cp & c) { return (c.fl & (F_L | F_M)) && !(c.cp >= 'a' && c.cp <= 'z'); }
inline bool is_lower_cls(const Cp & c) { return (c.fl & (F_L | F_M)) && !(c.cp >= 'A' && c.cp <= 'Z'); }
inline bool is_prefix_cls(const Cp & c) { return c.cp != '\r' && c.cp != '\n' && !(c.fl & (F_L | F_N)); }
inline bool is_punct_cls(const Cp & c) { return !(c.fl & (F_WS | F_L | F_N)); }

// End of the pre-tokenizer match starting at i. The alternatives, in order:
//   P?U*L+ | P?U+L* | N{1,3}(?=(N{3})*(?!N)) | N{1,2} | ' '?X+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// P: not CR/LF/letter/number; U: letter or mark except a-z; L: letter or mark except A-Z;
// X: not whitespace/letter/number. Greedy with backtracking, like the regex.
size_t match_end(const std::vector<Cp> & c, size_t i) {
    const size_t n = c.size();
    auto upper_lower = [&](size_t j) -> size_t {      // U*L+
        size_t u = j;
        while (u < n && is_upper_cls(c[u])) ++u;
        for (size_t k = u + 1; k-- > j;) {
            size_t e = k;
            while (e < n && is_lower_cls(c[e])) ++e;
            if (e > k) return e;
        }
        return 0;
    };
    auto upper_lower2 = [&](size_t j) -> size_t {     // U+L*
        size_t u = j;
        while (u < n && is_upper_cls(c[u])) ++u;
        if (u == j) return 0;
        while (u < n && is_lower_cls(c[u])) ++u;
        return u;
    };
    const bool pre = is_prefix_cls(c[i]) && i + 1 < n;
    size_t r;
    if (pre && (r = upper_lower(i + 1))) return r;
    if ((r = upper_lower(i))) return r;
    if (pre && (r = upper_lower2(i + 1))) return r;
    if ((r = upper_lower2(i))) return r;
    if (c[i].fl & F_N) {
        size_t d = i;
        while (d < n && (c[d].fl & F_N)) ++d;
        return i + ((d - i - 1) % 3) + 1;
    }
    {
        size_t p = i + (c[i].cp == ' ' ? 1 : 0), s = p;
        while (p < n && is_punct_cls(c[p])) ++p;
        if (p > s) {
            while (p < n && (c[p].cp == '\r' || c[p].cp == '\n' || c[p].cp == '/')) ++p;
            return p;
        }
    }
    size_t w = i;
    while (w < n && (c[w].fl & F_WS)) ++w;
    if (w > i) {
        for (size_t q = w; q-- > i;) if (c[q].cp == '\r' || c[q].cp == '\n') return q + 1;
        if (w == n) return w;
        if (w - i >= 2) return w - 1;
        return w;
    }
    return i + 1;
}

} // namespace

std::vector<std::string_view> Tokenizer::split(std::string_view text) {
    std::vector<Cp> c;
    decode_cpts(text, c);
    std::vector<std::string_view> words;
    size_t i = 0;
    while (i < c.size()) {
        const size_t e = match_end(c, i);
        const size_t b0 = c[i].off, b1 = e < c.size() ? c[e].off : text.size();
        words.push_back(text.substr(b0, b1 - b0));
        i = e;
    }
    return words;
}

Tokenizer::Tokenizer(const Gguf & gg) {
    if (gg.s("tokenizer.ggml.model") != "gpt2" || gg.s("tokenizer.ggml.pre") != "tekken-num3")
        throw std::runtime_error("unsupported tokenizer (expected gpt2 / tekken-num3)");
    text_ = gg.arr_s("tokenizer.ggml.tokens");
    const auto types = gg.arr_i("tokenizer.ggml.token_type");
    type_.assign(types.begin(), types.end());
    bos_ = (int32_t) gg.u("tokenizer.ggml.bos_token_id");
    eos_ = (int32_t) gg.u("tokenizer.ggml.eos_token_id");
    const auto & bm = byte_map();
    to_id_.reserve(text_.size() * 2);
    bytes_.resize(text_.size());
    for (size_t id = 0; id < text_.size(); ++id) {
        to_id_.emplace(text_[id], (int32_t) id);
        if (type_[id] == 3) {
            specials_.emplace_back(text_[id], (int32_t) id);
            continue;
        }
        std::vector<Cp> c;
        decode_cpts(text_[id], c);
        for (const Cp & x : c) {
            auto it = bm.dec.find(x.cp);
            if (it != bm.dec.end()) bytes_[id] += (char) it->second;
        }
    }
    std::sort(specials_.begin(), specials_.end(), [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    const auto merges = gg.arr_s("tokenizer.ggml.merges");
    rank_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) rank_.emplace(merges[i], (int32_t) i);
}

int32_t Tokenizer::special(const std::string & name) const {
    auto it = to_id_.find(name);
    return it != to_id_.end() && type_[it->second] == 3 ? it->second : -1;
}

std::string Tokenizer::piece(int32_t id, bool special) const {
    if (id < 0 || id >= (int32_t) text_.size()) return {};
    if (type_[id] == 3) return special ? text_[id] : std::string();
    return bytes_[id];
}

void Tokenizer::bpe_word(std::string_view word, std::vector<int32_t> & out) const {
    // byte-encode, one symbol per byte
    const auto & bm = byte_map();
    std::string enc;
    struct Sym { int prev, next; uint32_t off, len; };
    std::vector<Sym> sym;
    sym.reserve(word.size());
    for (size_t i = 0; i < word.size(); ++i) {
        const uint32_t off = (uint32_t) enc.size();
        append_utf8(enc, bm.enc[(uint8_t) word[i]]);
        sym.push_back({(int) i - 1, i + 1 < word.size() ? (int) i + 1 : -1, off, (uint32_t) enc.size() - off});
    }
    struct Bigram { int32_t rank; int left, right; uint32_t size; };
    auto cmp = [](const Bigram & a, const Bigram & b) { return a.rank > b.rank || (a.rank == b.rank && a.left > b.left); };
    std::priority_queue<Bigram, std::vector<Bigram>, decltype(cmp)> q(cmp);
    std::string key;
    auto add = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        key.assign(enc, sym[l].off, sym[l].len);
        key += ' ';
        key.append(enc, sym[r].off, sym[r].len);
        auto it = rank_.find(key);
        if (it != rank_.end()) q.push({it->second, l, r, sym[l].len + sym[r].len});
    };
    for (int i = 1; i < (int) sym.size(); ++i) add(i - 1, i);
    while (!q.empty()) {
        const Bigram b = q.top();
        q.pop();
        Sym & l = sym[b.left];
        Sym & r = sym[b.right];
        if (l.len == 0 || r.len == 0 || l.len + r.len != b.size) continue;
        l.len += r.len;
        r.len = 0;
        l.next = r.next;
        if (r.next >= 0) sym[r.next].prev = b.left;
        add(l.prev, b.left);
        add(b.left, l.next);
    }
    for (const Sym & s : sym) {
        if (s.len == 0) continue;
        key.assign(enc, s.off, s.len);
        auto it = to_id_.find(key);
        if (it != to_id_.end()) { out.push_back(it->second); continue; }
        // unknown: fall back to the byte tokens
        std::vector<Cp> c;
        decode_cpts(key, c);
        for (const Cp & x : c) {
            std::string one;
            append_utf8(one, x.cp);
            auto jt = to_id_.find(one);
            if (jt != to_id_.end()) out.push_back(jt->second);
        }
    }
}

void Tokenizer::encode(std::string_view text, std::vector<int32_t> & out, bool parse_special) const {
    auto plain = [&](std::string_view part) {
        if (part.empty()) return;
        const std::string clean = sanitize(part);
        for (std::string_view w : split(clean)) bpe_word(w, out);
    };
    if (!parse_special) { plain(text); return; }
    size_t start = 0, i = 0;
    while (i < text.size()) {
        if (text[i] == '[' || text[i] == '<') {
            bool hit = false;
            for (const auto & sp : specials_) {
                if (text.compare(i, sp.first.size(), sp.first) == 0) {
                    plain(text.substr(start, i - start));
                    out.push_back(sp.second);
                    i += sp.first.size();
                    start = i;
                    hit = true;
                    break;
                }
            }
            if (hit) continue;
        }
        ++i;
    }
    plain(text.substr(start));
}

} // namespace nc
