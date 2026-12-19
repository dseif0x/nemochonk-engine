#include "gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nc {

namespace {
// gguf value types
enum { V_U8, V_I8, V_U16, V_I16, V_U32, V_I32, V_F32, V_BOOL, V_STR, V_ARR, V_U64, V_I64, V_F64 };

size_t scalar_size(uint32_t t) {
    switch (t) {
        case V_U8: case V_I8: case V_BOOL: return 1;
        case V_U16: case V_I16: return 2;
        case V_U32: case V_I32: case V_F32: return 4;
        case V_U64: case V_I64: case V_F64: return 8;
    }
    throw std::runtime_error("gguf: bad scalar type");
}

struct Cur {
    const uint8_t * p;
    const uint8_t * end;
    template <typename T> T rd() {
        if (p + sizeof(T) > end) throw std::runtime_error("gguf: truncated");
        T v; memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
    }
    std::string str() {
        uint64_t n = rd<uint64_t>();
        if (p + n > end) throw std::runtime_error("gguf: truncated string");
        std::string s((const char *) p, n); p += n; return s;
    }
    void skip_value(uint32_t t) {
        if (t == V_STR) { uint64_t n = rd<uint64_t>(); p += n; }
        else p += scalar_size(t);
    }
};

int64_t rd_int(uint32_t t, const uint8_t * p) {
    switch (t) {
        case V_U8: case V_BOOL: return *p;
        case V_I8:  return (int8_t) *p;
        case V_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
        case V_I16: { int16_t v;  memcpy(&v, p, 2); return v; }
        case V_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
        case V_I32: { int32_t v;  memcpy(&v, p, 4); return v; }
        case V_U64: { uint64_t v; memcpy(&v, p, 8); return (int64_t) v; }
        case V_I64: { int64_t v;  memcpy(&v, p, 8); return v; }
        case V_F32: { float v;    memcpy(&v, p, 4); return (int64_t) v; }
    }
    throw std::runtime_error("gguf: not an integer");
}

uint64_t type_row_bytes(uint32_t type, uint64_t n) {
    switch (type) {
        case T_F32:   return n * 4;
        case T_F16:
        case T_BF16:  return n * 2;
        case T_MXFP4: return n / 32 * 17;
    }
    throw std::runtime_error("gguf: unsupported tensor type " + std::to_string(type));
}
} // namespace

Gguf::Gguf(const std::string & path) {
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st;
    fstat(fd_, &st);
    size_ = st.st_size;
    void * m = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) throw std::runtime_error("mmap failed");
    map_ = (const uint8_t *) m;

    Cur c{map_, map_ + size_};
    if (c.rd<uint32_t>() != 0x46554747) throw std::runtime_error("not a GGUF file");
    uint32_t version = c.rd<uint32_t>();
    if (version != 3) throw std::runtime_error("unsupported GGUF version");
    uint64_t n_tensors = c.rd<uint64_t>();
    uint64_t n_kv = c.rd<uint64_t>();

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.str();
        KV kv;
        kv.type = c.rd<uint32_t>();
        if (kv.type == V_ARR) {
            kv.arr_type = c.rd<uint32_t>();
            kv.arr_n = c.rd<uint64_t>();
            kv.p = c.p;
            for (uint64_t j = 0; j < kv.arr_n; ++j) c.skip_value(kv.arr_type);
        } else {
            kv.p = c.p;
            c.skip_value(kv.type);
        }
        kv_[key] = kv;
    }

    std::vector<Tensor> list;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor t;
        t.name = c.str();
        t.n_dims = c.rd<uint32_t>();
        for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = c.rd<uint64_t>();
        t.type = c.rd<uint32_t>();
        t.offset = c.rd<uint64_t>();
        list.push_back(t);
    }
    uint64_t align = has("general.alignment") ? u("general.alignment") : 32;
    uint64_t data_off = (uint64_t) (c.p - map_);
    data_off = (data_off + align - 1) / align * align;
    for (auto & t : list) {
        t.data = map_ + data_off + t.offset;
        t.nbytes = type_row_bytes(t.type, t.ne[0]) * t.ne[1] * t.ne[2] * t.ne[3];
        if (t.data + t.nbytes > map_ + size_) throw std::runtime_error("gguf: tensor out of bounds: " + t.name);
        tensors_[t.name] = t;
    }
}

Gguf::~Gguf() {
    if (map_) munmap((void *) map_, size_);
    if (fd_ >= 0) close(fd_);
}

uint64_t Gguf::u(const std::string & key) const {
    const KV & v = kv(key);
    return (uint64_t) rd_int(v.type, v.p);
}

double Gguf::f(const std::string & key) const {
    const KV & v = kv(key);
    if (v.type == V_F32) { float x; memcpy(&x, v.p, 4); return x; }
    if (v.type == V_F64) { double x; memcpy(&x, v.p, 8); return x; }
    return (double) rd_int(v.type, v.p);
}

std::string Gguf::s(const std::string & key) const {
    const KV & v = kv(key);
    if (v.type != V_STR) throw std::runtime_error("gguf: not a string: " + key);
    uint64_t n; memcpy(&n, v.p, 8);
    return std::string((const char *) v.p + 8, n);
}

std::vector<int64_t> Gguf::arr_i(const std::string & key) const {
    const KV & v = kv(key);
    std::vector<int64_t> out;
    if (v.type != V_ARR) { out.push_back(rd_int(v.type, v.p)); return out; }
    size_t sz = scalar_size(v.arr_type);
    for (uint64_t i = 0; i < v.arr_n; ++i) out.push_back(rd_int(v.arr_type, v.p + i * sz));
    return out;
}

std::vector<float> Gguf::arr_f(const std::string & key) const {
    const KV & v = kv(key);
    if (v.type != V_ARR || v.arr_type != V_F32) throw std::runtime_error("gguf: not a float array: " + key);
    std::vector<float> out(v.arr_n);
    memcpy(out.data(), v.p, v.arr_n * 4);
    return out;
}

std::vector<std::string> Gguf::arr_s(const std::string & key) const {
    const KV & v = kv(key);
    if (v.type != V_ARR || v.arr_type != V_STR) throw std::runtime_error("gguf: not a string array: " + key);
    std::vector<std::string> out;
    out.reserve(v.arr_n);
    const uint8_t * p = v.p;
    for (uint64_t i = 0; i < v.arr_n; ++i) {
        uint64_t n; memcpy(&n, p, 8);
        out.emplace_back((const char *) p + 8, n);
        p += 8 + n;
    }
    return out;
}

} // namespace nc
