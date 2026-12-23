// Modelo SeamlessM4T v2 completo (sin dependencias de Gufo): tokenizador,
// encoder de voz, codificador/decodificador de texto y, en versiones
// posteriores, T2U y vocoder. Lo usan la extension y tools/seamless_cli.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gguf_lite.hpp"
#include "speech_encoder.hpp"
#include "t2u.hpp"
#include "text_model.hpp"
#include "tokenizer.hpp"

namespace seamless {

struct TextResult {
  std::vector<int> ids;  // incluye el prefijo [eos, idioma] y el eos final
  std::string text;
  double features_ms = 0, encode_ms = 0, decode_ms = 0;
  int input_frames = 0;  // estados del encoder (voz) o tokens (texto)
};

struct SpeechResult {
  TextResult text;
  std::vector<int> units;       // argmax crudo de T2U (con eos/relleno y desplazamiento)
  std::vector<float> wav;       // 16 kHz mono, completo
  std::size_t trimmed_samples = 0;  // largo que conserva transformers
  double t2u_ms = 0, vocoder_ms = 0;
};

class SeamlessModel {
public:
  ~SeamlessModel();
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

  // Texto -> voz y voz -> voz. `speaker` es el id de voz del vocoder (0-199).
  bool TextToSpeech(const std::string& text, const std::string& src,
                    const std::string& tgt, int speaker, int max_new,
                    SpeechResult* out, std::string* error) const;
  bool SpeechToSpeech(const float* pcm16k, std::size_t samples,
                      const std::string& tgt, int speaker, int max_new,
                      SpeechResult* out, std::string* error) const;
  // El idioma tiene voz de salida (esta en la lista del vocoder).
  bool HasSpeechLanguage(const std::string& code) const;
  const std::vector<std::string>& SpeechLanguages() const { return vocoder_langs_; }

  // Acepta "es", "spa", "Spanish"... y devuelve el codigo de 3 letras que usa
  // el decodificador, o "" si no se conoce.
  std::string ResolveLanguage(const std::string& lang) const;
  bool HasLanguage(const std::string& code) const;

  const Tokenizer& tokenizer() const { return *tokenizer_; }
  const GgufFile& gguf() const { return *gguf_; }
  int default_max_new_tokens() const { return max_new_tokens_; }
  // Haces de la busqueda de texto (1 = voraz). Por defecto SEAMLESS_M4T_NUM_BEAMS.
  // No es seguro cambiarlo mientras otra peticion esta en curso.
  int num_beams() const { return num_beams_; }
  // Duracion maxima de un trozo de voz a texto (s; 0 = sin troceado). Por
  // defecto 7 o SEAMLESS_M4T_CHUNK_SECONDS. Los audios mas largos se parten en
  // silencios y se unen los textos.
  void set_chunk_seconds(double s) { chunk_samples_ = s > 0 ? static_cast<std::size_t>(s * 16000) : 0; }
  double chunk_seconds() const { return chunk_samples_ / 16000.0; }
  void set_num_beams(int n) { num_beams_ = n < 1 ? 1 : (n > 16 ? 16 : n); }
  std::size_t parameter_count() const;

private:
  SeamlessModel() = default;
  std::unique_ptr<GgufFile> gguf_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<SpeechEncoder> speech_;
  std::unique_ptr<TextModel> text_;
  std::unique_ptr<UnitModel> units_;
  std::unique_ptr<Vocoder> vocoder_;
  std::vector<std::string> vocoder_langs_;
  std::vector<std::int64_t> vocoder_lang_ids_;

  bool Synthesize(const std::vector<int>& sequence, const float* enc, int S,
                  const std::string& tgt, int speaker, SpeechResult* out,
                  std::string* error) const;
  int max_new_tokens_ = 256;
  int num_beams_ = 1;
  std::size_t chunk_samples_ = 7 * 16000;  // 0 = sin troceado (7 s con corte en pausas: minimo WER en Earnings-21)
  int t2u_eos_ = 2, t2u_pad_ = 1, unit_offset_ = 4;
};

}  // namespace seamless
