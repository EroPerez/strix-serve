// Modelo SeamlessM4T v2 completo (sin dependencias de Gufo): tokenizador,
// encoder de voz, codificador/decodificador de texto y, en versiones
// posteriores, T2U y vocoder. Lo usan la extension y tools/seamless_cli.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gguf_lite.hpp"
#include "speech_encoder.hpp"
#include "text_model.hpp"
#include "tokenizer.hpp"

namespace seamless {

struct TextResult {
  std::vector<int> ids;  // incluye el prefijo [eos, idioma] y el eos final
  std::string text;
  double features_ms = 0, encode_ms = 0, decode_ms = 0;
  int input_frames = 0;  // estados del encoder (voz) o tokens (texto)
};

class SeamlessModel {
public:
  static std::unique_ptr<SeamlessModel> Open(const std::string& gguf_path,
                                             std::string* error);

  // Texto -> texto. `src` y `tgt` son codigos de 3 letras (eng, spa, ...).
  bool TranslateText(const std::string& text, const std::string& src,
                     const std::string& tgt, int max_new, TextResult* out,
                     std::string* error) const;
  // Voz (16 kHz mono) -> texto en `tgt`.
  bool TranslateSpeech(const float* pcm16k, std::size_t samples,
                       const std::string& tgt, int max_new, TextResult* out,
                       std::string* error, const DumpFn& dump = nullptr) const;

  // Acepta "es", "spa", "Spanish"... y devuelve el codigo de 3 letras que usa
  // el decodificador, o "" si no se conoce.
  std::string ResolveLanguage(const std::string& lang) const;
  bool HasLanguage(const std::string& code) const;

  const Tokenizer& tokenizer() const { return *tokenizer_; }
  const GgufFile& gguf() const { return *gguf_; }
  int default_max_new_tokens() const { return max_new_tokens_; }
  std::size_t parameter_count() const;

private:
  SeamlessModel() = default;
  std::unique_ptr<GgufFile> gguf_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<SpeechEncoder> speech_;
  std::unique_ptr<TextModel> text_;
  int max_new_tokens_ = 256;
};

}  // namespace seamless
