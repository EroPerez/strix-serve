// Codificador y decodificador de texto de SeamlessM4T v2 (NLLB, 24 + 24 capas).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gguf_lite.hpp"

namespace seamless {

struct TextConfig {
  int hidden = 1024, heads = 16, ffn = 8192;
  int enc_layers = 24, dec_layers = 24, vocab = 256102;
  int pad = 0, eos = 3;
};

class TextModel {
public:
  ~TextModel();
  // Carga shared.weight, text_decoder.* y (si need_encoder) text_encoder.*.
  static std::unique_ptr<TextModel> Load(const GgufFile& gguf,
                                         const TextConfig& config,
                                         bool need_encoder, std::string* error);

  // Codificador de texto: ids -> [S, hidden].
  bool Encode(const std::vector<int>& ids, std::vector<float>* states,
              std::string* error) const;

  // Decodificacion voraz con cache KV. `enc` son los estados del codificador
  // [S, hidden] (de texto o de voz). `prefix` es el arranque del decodificador
  // ([eos, idioma]). `out` contiene el prefijo y lo generado, con el eos final
  // si lo hubo. Para tras max_new tokens nuevos.
  bool Generate(const float* enc, int S, const std::vector<int>& prefix,
                int max_new, std::vector<int>* out, std::string* error) const;

  // Pasada completa del decodificador sobre `tokens` (sin cache): estados
  // finales [N, hidden] tras la LayerNorm. Es la entrada de T2U.
  bool DecoderHidden(const std::vector<int>& tokens, const float* enc, int S,
                     std::vector<float>* hidden, std::string* error) const;

  const TextConfig& config() const;
  std::size_t parameter_count() const;

  struct Impl;  // interno (publico solo para las funciones auxiliares)

private:
  explicit TextModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace seamless
