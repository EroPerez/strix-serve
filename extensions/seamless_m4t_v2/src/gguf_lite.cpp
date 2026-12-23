#include "gguf_lite.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <thread>

namespace seamless {

namespace {

// Lector secuencial con comprobacion de limites.
struct Cursor {
  const std::uint8_t* p;
  const std::uint8_t* end;
  bool ok = true;
  template <class T>
  T Read() {
    T v{};
    if (static_cast<std::size_t>(end - p) < sizeof(T)) {
      ok = false;
      return v;
    }
    std::memcpy(&v, p, sizeof(T));
    p += sizeof(T);
    return v;
  }
  const std::uint8_t* Skip(std::uint64_t n) {
    if (static_cast<std::uint64_t>(end - p) < n) {
      ok = false;
      return p;
    }
    const std::uint8_t* r = p;
    p += n;
    return r;
  }
  std::string String() {
    const std::uint64_t n = Read<std::uint64_t>();
    const std::uint8_t* s = Skip(n);
    return ok ? std::string(reinterpret_cast<const char*>(s), n) : std::string();
  }
};

std::uint64_t ScalarSize(std::uint32_t t) {
  switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
  }
}

}  // namespace

float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = (h >> 15) & 1u;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t man = h & 0x3FFu;
  std::uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign << 31;
    } else {
      int e = -1;
      std::uint32_t m = man;
      do {
        ++e;
        m <<= 1;
      } while ((m & 0x400u) == 0);
      bits = (sign << 31) | (static_cast<std::uint32_t>(127 - 15 - e) << 23) |
             ((m & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    bits = (sign << 31) | 0x7F800000u | (man << 13);
  } else {
    bits = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

GgufFile::~GgufFile() {
  if (base_ != nullptr) munmap(base_, size_);
}

std::unique_ptr<GgufFile> GgufFile::Open(const std::string& path,
                                         std::string* error) {
  auto fail = [&](const std::string& m) -> std::unique_ptr<GgufFile> {
    if (error != nullptr) *error = path + ": " + m;
    return nullptr;
  };
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail("cannot open");
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 24) {
    ::close(fd);
    return fail("not a GGUF file");
  }
  void* m = mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ,
                 MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (m == MAP_FAILED) return fail("mmap failed");
  std::unique_ptr<GgufFile> f(new GgufFile());
  f->base_ = static_cast<std::uint8_t*>(m);
  f->size_ = static_cast<std::size_t>(st.st_size);

  Cursor c{f->base_, f->base_ + f->size_};
  char magic[4];
  std::memcpy(magic, c.Skip(4), 4);
  if (std::memcmp(magic, "GGUF", 4) != 0) return fail("bad magic");
  const std::uint32_t version = c.Read<std::uint32_t>();
  if (version < 2 || version > 3) return fail("unsupported GGUF version");
  const std::uint64_t n_tensors = c.Read<std::uint64_t>();
  const std::uint64_t n_kv = c.Read<std::uint64_t>();
  if (!c.ok || n_tensors > (1u << 24) || n_kv > (1u << 24))
    return fail("corrupt header");

  for (std::uint64_t i = 0; i < n_kv; ++i) {
    const std::string key = c.String();
    Value v;
    v.type = c.Read<std::uint32_t>();
    if (v.type == 8) {
      v.len = c.Read<std::uint64_t>();
      v.ptr = c.Skip(v.len);
    } else if (v.type == 9) {
      v.elem_type = c.Read<std::uint32_t>();
      v.count = c.Read<std::uint64_t>();
      v.ptr = c.p;
      if (v.elem_type == 8) {
        for (std::uint64_t k = 0; k < v.count && c.ok; ++k) {
          const std::uint64_t n = c.Read<std::uint64_t>();
          c.Skip(n);
        }
      } else {
        const std::uint64_t es = ScalarSize(v.elem_type);
        if (es == 0) return fail("unsupported array type in " + key);
        c.Skip(es * v.count);
      }
    } else {
      const std::uint64_t es = ScalarSize(v.type);
      if (es == 0) return fail("unsupported value type in " + key);
      const std::uint8_t* s = c.Skip(es);
      if (c.ok) std::memcpy(&v.scalar, s, es);
    }
    if (!c.ok) return fail("truncated metadata");
    f->meta_[key] = v;
  }

  struct Pending {
    GgufTensor t;
    std::uint64_t offset;
  };
  std::vector<Pending> pending;
  for (std::uint64_t i = 0; i < n_tensors; ++i) {
    Pending p;
    p.t.name = c.String();
    const std::uint32_t nd = c.Read<std::uint32_t>();
    if (nd == 0 || nd > 4) return fail("bad tensor rank");
    p.t.elements = 1;
    for (std::uint32_t d = 0; d < nd; ++d) {
      p.t.dims.push_back(c.Read<std::uint64_t>());
      p.t.elements *= p.t.dims.back();
    }
    p.t.type = c.Read<std::uint32_t>();
    p.offset = c.Read<std::uint64_t>();
    if (!c.ok) return fail("truncated tensor table");
    pending.push_back(std::move(p));
  }
  std::uint64_t align = 32;
  if (auto it = f->meta_.find("general.alignment"); it != f->meta_.end())
    align = it->second.scalar;
  const std::uint64_t header = static_cast<std::uint64_t>(c.p - f->base_);
  const std::uint64_t data_start = (header + align - 1) / align * align;
  for (auto& p : pending) {
    p.t.data = f->base_ + data_start + p.offset;
    if (p.t.data > f->base_ + f->size_) return fail("tensor outside file");
    f->tensors_[p.t.name] = std::move(p.t);
  }
  return f;
}

const GgufTensor* GgufFile::FindTensor(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const GgufFile::Value* GgufFile::Find(const std::string& key) const {
  auto it = meta_.find(key);
  return it == meta_.end() ? nullptr : &it->second;
}

std::string GgufFile::GetString(const std::string& key,
                                const std::string& def) const {
  const Value* v = Find(key);
  if (v == nullptr || v->type != 8) return def;
  return std::string(reinterpret_cast<const char*>(v->ptr), v->len);
}

std::int64_t GgufFile::GetInt(const std::string& key, std::int64_t def) const {
  const Value* v = Find(key);
  if (v == nullptr) return def;
  switch (v->type) {
    case 0: return static_cast<std::uint8_t>(v->scalar);
    case 1: return static_cast<std::int8_t>(v->scalar);
    case 2: return static_cast<std::uint16_t>(v->scalar);
    case 3: return static_cast<std::int16_t>(v->scalar);
    case 4: return static_cast<std::uint32_t>(v->scalar);
    case 5: return static_cast<std::int32_t>(v->scalar);
    case 7: return v->scalar != 0;
    case 10: case 11: return static_cast<std::int64_t>(v->scalar);
    default: return def;
  }
}

double GgufFile::GetFloat(const std::string& key, double def) const {
  const Value* v = Find(key);
  if (v == nullptr) return def;
  if (v->type == 6) {
    float f;
    std::memcpy(&f, &v->scalar, 4);
    return f;
  }
  if (v->type == 12) {
    double d;
    std::memcpy(&d, &v->scalar, 8);
    return d;
  }
  return static_cast<double>(GetInt(key, static_cast<std::int64_t>(def)));
}

std::vector<std::string> GgufFile::GetStringArray(const std::string& key) const {
  std::vector<std::string> out;
  const Value* v = Find(key);
  if (v == nullptr || v->type != 9 || v->elem_type != 8) return out;
  out.reserve(v->count);
  const std::uint8_t* p = v->ptr;
  for (std::uint64_t i = 0; i < v->count; ++i) {
    std::uint64_t n;
    std::memcpy(&n, p, 8);
    p += 8;
    out.emplace_back(reinterpret_cast<const char*>(p), n);
    p += n;
  }
  return out;
}

std::vector<std::int64_t> GgufFile::GetIntArray(const std::string& key) const {
  std::vector<std::int64_t> out;
  const Value* v = Find(key);
  if (v == nullptr || v->type != 9) return out;
  const std::uint64_t es = ScalarSize(v->elem_type);
  if (es == 0 || v->elem_type == 6 || v->elem_type == 12) return out;
  out.reserve(v->count);
  for (std::uint64_t i = 0; i < v->count; ++i) {
    std::uint64_t raw = 0;
    std::memcpy(&raw, v->ptr + i * es, es);
    switch (v->elem_type) {
      case 0: out.push_back(static_cast<std::uint8_t>(raw)); break;
      case 1: out.push_back(static_cast<std::int8_t>(raw)); break;
      case 2: out.push_back(static_cast<std::uint16_t>(raw)); break;
      case 3: out.push_back(static_cast<std::int16_t>(raw)); break;
      case 4: out.push_back(static_cast<std::uint32_t>(raw)); break;
      case 5: out.push_back(static_cast<std::int32_t>(raw)); break;
      default: out.push_back(static_cast<std::int64_t>(raw)); break;
    }
  }
  return out;
}

std::vector<std::uint8_t> GgufFile::GetBytes(const std::string& key) const {
  const Value* v = Find(key);
  if (v == nullptr || v->type != 9 || ScalarSize(v->elem_type) != 1) return {};
  return std::vector<std::uint8_t>(v->ptr, v->ptr + v->count);
}

bool GgufFile::ToFloat(const GgufTensor& t, std::vector<float>* out,
                       std::string* error) const {
  const std::size_t n = static_cast<std::size_t>(t.elements);
  if (t.type != 0 && t.type != 1 && t.type != 8 && t.type != 30) {
    if (error != nullptr)
      *error = t.name + ": unsupported tensor type " + std::to_string(t.type);
    return false;
  }
  out->resize(n);
  const std::size_t chunks =
      n > (1u << 20) ? std::min<std::size_t>(
                           std::max(1u, std::thread::hardware_concurrency()), 32)
                     : 1;
  const std::size_t step = (n + chunks - 1) / chunks;
  const std::size_t aligned = (step + 31) / 32 * 32;  // Q8_0 trabaja por bloques
  std::vector<std::thread> pool;
  for (std::size_t c = 0; c < chunks; ++c) {
    const std::size_t b = std::min(n, c * aligned), e = std::min(n, b + aligned);
    if (b >= e) continue;
    pool.emplace_back([&, b, e] {
      const std::uint8_t* d = t.data;
      float* dst = out->data();
      switch (t.type) {
        case 0:
          std::memcpy(dst + b, d + b * 4, (e - b) * 4);
          break;
        case 1:
          for (std::size_t i = b; i < e; ++i) {
            std::uint16_t h;
            std::memcpy(&h, d + i * 2, 2);
            dst[i] = HalfToFloat(h);
          }
          break;
        case 30:
          for (std::size_t i = b; i < e; ++i) {
            std::uint16_t h;
            std::memcpy(&h, d + i * 2, 2);
            const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
            std::memcpy(&dst[i], &bits, 4);
          }
          break;
        case 8:
          for (std::size_t i = b; i < e; ++i) {
            const std::uint8_t* blk = d + (i / 32) * 34;
            std::uint16_t h;
            std::memcpy(&h, blk, 2);
            dst[i] = HalfToFloat(h) *
                     static_cast<float>(static_cast<std::int8_t>(blk[2 + i % 32]));
          }
          break;
      }
    });
  }
  for (auto& th : pool) th.join();
  return true;
}

}  // namespace seamless
