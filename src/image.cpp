#include "image.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_FAILURE_USERMSG
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "stb/stb_image.h"
#pragma GCC diagnostic pop

namespace nc {

void vision_target_size(const VisionInfo & vi, int orig_w, int orig_h, int & w, int & h) {
    // as the model's processor: scale down so that the longest edge fits (rounding half to
    // even), then round each edge up to whole merged patches. Small images are not enlarged.
    w = orig_w; h = orig_h;
    const double ratio = (double) std::max(w, h) / vi.longest_edge;
    if (ratio > 1.0) {
        w = std::max(1, (int) std::nearbyint(w / ratio));
        h = std::max(1, (int) std::nearbyint(h / ratio));
    }
    const int le = std::min(vi.longest_edge, std::max(w, h));
    const float scale = std::min((float) le / w, (float) le / h);
    const int f = vi.patch * vi.merge;
    w = (int) std::ceil(w * scale / (float) f) * f;
    h = (int) std::ceil(h * scale / (float) f) * f;
}

namespace {

struct Filter { int idx[4]; float w[4]; };
// cv2.INTER_CUBIC (a = -0.75), no antialiasing, no clipping
std::vector<Filter> filters(int in, int out) {
    std::vector<Filter> r(out);
    const double scale = (double) in / out;
    constexpr float a = -0.75f;
    for (int i = 0; i < out; ++i) {
        const float pos = (float) ((i + 0.5) * scale - 0.5);
        const int base = (int) std::floor(pos);
        const float x = pos - base, y = 1.0f - x;
        Filter & f = r[i];
        for (int j = 0; j < 4; ++j) f.idx[j] = std::max(0, std::min(base + j - 1, in - 1));
        f.w[0] = a * x * y * y;
        f.w[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
        f.w[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
        f.w[3] = 1 - f.w[0] - f.w[1] - f.w[2];
    }
    return r;
}

} // namespace

Image load_image(const VisionInfo & vi, std::string_view bytes) {
    if (bytes.empty()) throw std::runtime_error("empty image");
    int sw = 0, sh = 0, ch = 0;
    if (!stbi_info_from_memory((const stbi_uc *) bytes.data(), (int) bytes.size(), &sw, &sh, &ch))
        throw std::runtime_error(std::string("cannot read the image: ") + stbi_failure_reason());
    if ((int64_t) sw * sh > (int64_t) 64 << 20) throw std::runtime_error("image too large (more than 64 megapixels)");
    stbi_uc * px = stbi_load_from_memory((const stbi_uc *) bytes.data(), (int) bytes.size(), &sw, &sh, &ch, 4);
    if (!px) throw std::runtime_error(std::string("cannot read the image: ") + stbi_failure_reason());
    // transparent pixels on white
    std::vector<float> src((size_t) sw * sh * 3);
    for (size_t i = 0, n = (size_t) sw * sh; i < n; ++i) {
        const float al = px[i * 4 + 3] / 255.0f;
        for (int c = 0; c < 3; ++c) src[i * 3 + c] = px[i * 4 + c] * al + 255.0f * (1.0f - al);
    }
    stbi_image_free(px);

    Image im;
    uint64_t hsh = 1469598103934665603ull;
    for (unsigned char c : bytes) { hsh ^= c; hsh *= 1099511628211ull; }
    im.hash = hsh;
    vision_target_size(vi, sw, sh, im.w, im.h);
    im.cols = im.w / (vi.patch * vi.merge); im.rows = im.h / (vi.patch * vi.merge);
    im.chw.resize((size_t) 3 * im.w * im.h);
    const size_t plane = (size_t) im.w * im.h;
    if (im.w == sw && im.h == sh) {
        for (size_t i = 0; i < plane; ++i)
            for (int c = 0; c < 3; ++c) im.chw[c * plane + i] = (src[i * 3 + c] / 255.0f - vi.mean[c]) / vi.std[c];
        return im;
    }
    const auto cols = filters(sw, im.w), rows = filters(sh, im.h);
    // separable: rows of the source first
    std::vector<float> tmp((size_t) sh * im.w * 3);
    for (int y = 0; y < sh; ++y)
        for (int x = 0; x < im.w; ++x) {
            const Filter & f = cols[x];
            for (int c = 0; c < 3; ++c) {
                float v = 0;
                for (int i = 0; i < 4; ++i) v += src[((size_t) y * sw + f.idx[i]) * 3 + c] * f.w[i];
                tmp[((size_t) y * im.w + x) * 3 + c] = v;
            }
        }
    for (int y = 0; y < im.h; ++y) {
        const Filter & f = rows[y];
        for (int x = 0; x < im.w; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = 0;
                for (int j = 0; j < 4; ++j) v += tmp[((size_t) f.idx[j] * im.w + x) * 3 + c] * f.w[j];
                im.chw[c * plane + (size_t) y * im.w + x] = (v / 255.0f - vi.mean[c]) / vi.std[c];
            }
    }
    return im;
}

std::string data_url_bytes(std::string_view url) {
    if (url.substr(0, 5) != "data:") throw std::runtime_error("image_url must be a data: URL (base64); the server does not fetch links");
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos || url.substr(0, comma).find(";base64") == std::string_view::npos)
        throw std::runtime_error("image_url: expected data:<type>;base64,<data>");
    std::string out;
    out.reserve((url.size() - comma) * 3 / 4);
    uint32_t acc = 0; int bits = 0;
    for (size_t i = comma + 1; i < url.size(); ++i) {
        const char c = url[i];
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        else throw std::runtime_error("image_url: invalid base64");
        acc = (acc << 6) | (uint32_t) v; bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((char) ((acc >> bits) & 0xff)); }
    }
    return out;
}

} // namespace nc
