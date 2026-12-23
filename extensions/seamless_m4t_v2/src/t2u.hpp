// Texto a unidades (T2U) de SeamlessM4T v2 y vocoder HiFi-GAN de unidades.
// Sin dependencias de Gufo.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gguf_lite.hpp"
#include "tokenizer.hpp"

namespace seamless {

struct UnitConfig {
  int hidden = 1024, heads = 16, ffn = 8192;
  int enc_layers = 6, dec_layers = 6;
  int vocab = 10082, char_vocab = 10943;
  int var_hidden = 256, var_kernel = 3;
  int eos = 2, pad = 1, offset = 4;
};

class UnitModel {
public:
  ~UnitModel();
  static std::unique_ptr<UnitModel> Load(const GgufFile& gguf,
                                         const UnitConfig& config,
                                         std::string* error);

  // `sequence` es la salida del decodificador de texto ([eos, idioma, ...,
  // eos]) y `dec_hidden` los estados finales del decodificador sobre
  // sequence[:-1] ([N, hidden]). Devuelve los ids de unidad crudos (argmax),
  // con los controles de T2U sin quitar.
  bool Generate(const std::vector<int>& sequence, const float* dec_hidden,
                const Tokenizer& tokenizer, std::vector<int>* units,
                std::string* error) const;

  const UnitConfig& config() const;
  std::size_t parameter_count() const;

private:
  struct Impl;
  explicit UnitModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

struct VocoderConfig {
  int unit_vocab = 10000, unit_dim = 1280, lang_dim = 256, spkr_dim = 256;
  int num_langs = 36, num_spkrs = 200, var_kernel = 3;
  int initial_channel = 512;
  float leaky = 0.1f;
};

class Vocoder {
public:
  ~Vocoder();
  static std::unique_ptr<Vocoder> Load(const GgufFile& gguf,
                                       const VocoderConfig& config,
                                       std::string* error);

  // `units` son ids de unidad ya sin el desplazamiento (relleno = pad). `pad`
  // es el id de relleno de T2U. Devuelve la forma de onda a 16 kHz (completa
  // en `wav`) y el largo que HF conserva en `trimmed_samples`.
  bool Synthesize(const std::vector<int>& units, int pad, int lang_index,
                  int speaker, std::vector<float>* wav,
                  std::size_t* trimmed_samples, std::string* error) const;

  std::size_t parameter_count() const;

private:
  struct Impl;
  explicit Vocoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace seamless
