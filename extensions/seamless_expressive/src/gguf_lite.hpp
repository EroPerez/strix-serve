// Lector GGUF minimo (mmap, solo lectura), sin dependencias de Gufo.
//
// Lo usa la extension y la herramienta de pruebas tools/seamless_cli.cpp.
// Soporta GGUF v3: metadatos escalares, cadenas y arrays; tensores F32, F16,
// BF16 y Q8_0 (se convierten a float32 con ToFloat).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace seamless {

enum class GgufType : std::uint32_t { kF32 = 0, kF16 = 1, kQ8_0 = 8, kBF16 = 30 };

struct GgufTensor {
  std::string name;
  std::vector<std::uint64_t> dims;  // orden GGUF (ne0 primero = dimension rapida)
  std::uint32_t type = 0;
  const std::uint8_t* data = nullptr;
  std::uint64_t elements = 0;
};

class GgufFile {
public:
  ~GgufFile();
  static std::unique_ptr<GgufFile> Open(const std::string& path,
                                        std::string* error);

  const GgufTensor* FindTensor(const std::string& name) const;
  const std::map<std::string, GgufTensor>& tensors() const { return tensors_; }

  bool Has(const std::string& key) const { return meta_.count(key) != 0; }
  std::string GetString(const std::string& key, const std::string& def = "") const;
  std::int64_t GetInt(const std::string& key, std::int64_t def) const;
  double GetFloat(const std::string& key, double def) const;
  // Arrays
  std::vector<std::string> GetStringArray(const std::string& key) const;
  std::vector<std::int64_t> GetIntArray(const std::string& key) const;
  std::vector<std::uint8_t> GetBytes(const std::string& key) const;

  // Convierte un tensor a float32 (varios hilos). Forma en orden de torch.
  bool ToFloat(const GgufTensor& t, std::vector<float>* out,
               std::string* error) const;

private:
  struct Value {
    std::uint32_t type = 0;
    std::uint32_t elem_type = 0;  // si es array
    std::uint64_t count = 0;      // elementos del array
    std::uint64_t scalar = 0;     // entero / bits del float
    const std::uint8_t* ptr = nullptr;  // cadena o primer elemento del array
    std::uint64_t len = 0;        // longitud de la cadena
  };
  GgufFile() = default;
  const Value* Find(const std::string& key) const;

  std::uint8_t* base_ = nullptr;
  std::size_t size_ = 0;
  std::map<std::string, Value> meta_;
  std::map<std::string, GgufTensor> tensors_;
};

float HalfToFloat(std::uint16_t h);

}  // namespace seamless
