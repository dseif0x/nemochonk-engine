// Images for the vision encoder: decoding (PNG, JPEG, ... via stb_image) and the model's
// preprocessing (longest edge, bicubic resize as cv2.INTER_CUBIC, normalization).
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace nc {

struct VisionInfo {
    int patch = 14, merge = 2, longest_edge = 1540;
    float mean[3] = {0, 0, 0}, std[3] = {1, 1, 1};
};

struct Image {
    int w = 0, h = 0;                // after preprocessing: multiples of patch * merge
    std::vector<float> chw;          // [3][h][w], normalized
    uint64_t hash = 0;               // of the file's bytes
    int cols = 0, rows = 0;          // tokens per row, rows
    int n_tokens() const { return rows * (cols + 1) - 1; }   // with one [IMG_BREAK] behind every row but the last
};

// Size the model sees an orig_w x orig_h image at.
void vision_target_size(const VisionInfo & vi, int orig_w, int orig_h, int & w, int & h);

// An image file's bytes -> preprocessed image. Throws std::runtime_error.
Image load_image(const VisionInfo & vi, std::string_view bytes);

// "data:image/png;base64,...." -> the bytes. Throws std::runtime_error for anything else.
std::string data_url_bytes(std::string_view url);

} // namespace nc
