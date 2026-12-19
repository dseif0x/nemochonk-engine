// Minimal read-only GGUF v3 loader (mmap). Only what this engine needs.
#pragma once
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc {

enum GgmlType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_BF16 = 30, T_MXFP4 = 39,
    T_FP8 = 1000,   // engine-internal: FP8 E4M3 blocks made at load time
};

struct Tensor {
    std::string name;
    uint32_t    type = 0;
    uint64_t    ne[4] = {1, 1, 1, 1};
    uint32_t    n_dims = 0;
    uint64_t    offset = 0;   // relative to the data section
    const uint8_t * data = nullptr;
    uint64_t    nbytes = 0;
    uint64_t    nelem() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

struct KV {
    uint32_t type = 0;          // gguf value type
    uint32_t arr_type = 0;      // element type for arrays
    uint64_t arr_n = 0;
    const uint8_t * p = nullptr; // points at the value (scalars/strings) or first array element
};

class Gguf {
public:
    explicit Gguf(const std::string & path);
    ~Gguf();
    Gguf(const Gguf &) = delete;

    const Tensor & tensor(const std::string & name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
        return it->second;
    }
    bool has_tensor(const std::string & name) const { return tensors_.count(name) != 0; }
    bool has(const std::string & key) const { return kv_.count(key) != 0; }

    uint64_t    u(const std::string & key) const;      // any integer / bool
    double      f(const std::string & key) const;      // any float
    std::string s(const std::string & key) const;
    std::vector<int64_t>     arr_i(const std::string & key) const;
    std::vector<float>       arr_f(const std::string & key) const;   // f32 array
    std::vector<std::string> arr_s(const std::string & key) const;

    const std::map<std::string, Tensor> & tensors() const { return tensors_; }
    const uint8_t * base() const { return map_; }
    uint64_t size() const { return size_; }

private:
    const KV & kv(const std::string & key) const {
        auto it = kv_.find(key);
        if (it == kv_.end()) throw std::runtime_error("missing key: " + key);
        return it->second;
    }
    int fd_ = -1;
    const uint8_t * map_ = nullptr;
    uint64_t size_ = 0;
    std::map<std::string, KV> kv_;
    std::map<std::string, Tensor> tensors_;
};

} // namespace nc
