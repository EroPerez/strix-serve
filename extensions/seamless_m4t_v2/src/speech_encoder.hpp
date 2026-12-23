// Encoder de voz de SeamlessM4T v2 (w2v-BERT 2.0 conformer) en C++ puro.
//
// Entrada : audio mono a 16 kHz en float [-1, 1].
// Salida  : estados del encoder, [frames, 1024] a ~6.25 Hz (adaptador x8).
//
// No depende de Gufo: recibe los tensores mediante un TensorSource, de modo
// que se puede probar solo. Referencia numerica: transformers
// SeamlessM4Tv2SpeechEncoder + SeamlessM4TFeatureExtractor.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace seamless {

// Un tensor ya convertido a float32, en orden de torch (fila mayor).
struct Tensor {
  std::vector<float> data;
  std::vector<std::int64_t> shape;
  // Opcional: si el llamante pone allow_raw y el tensor es F16, la fuente puede
  // dejar `data` vacio y devolver el puntero fp16 crudo (mmap) en `h16`.
  bool allow_raw = false;
  const std::uint16_t* h16 = nullptr;
  const std::uint8_t* q8 = nullptr;  // Q8_0 crudo (bloques de 34 bytes)
  std::size_t raw_elements = 0;
};

// Entrega el tensor `name` convertido a float32; false con `error` si falta.
using TensorSource =
    std::function<bool(const std::string& name, Tensor* out, std::string* error)>;

// Recibe un resultado intermedio [rows, cols] (solo para depurar).
using DumpFn = std::function<void(const std::string& name, const float* data,
                                  int rows, int cols)>;

struct EncoderConfig {
  int hidden = 1024;
  int heads = 16;
  int layers = 24;
  int ffn = 4096;
  int conv_kernel = 31;
  int left_positions = 64;
  int right_positions = 8;
  int adapter_kernel = 8;
  int adapter_stride = 8;
  int adapter_layers = 1;
  int feature_dim = 160;
};

// Banco de filtros fbank estilo Kaldi + normalizacion por canal + apilado x2.
// `features` queda como [frames, 160]. false si el audio es demasiado corto.
bool ComputeFbank(const float* pcm16k, std::size_t samples,
                  std::vector<float>* features, int* frames,
                  std::string* error);

class SpeechEncoder {
public:
  ~SpeechEncoder();
  // Lee y convierte todos los pesos "speech_encoder.*".
  static std::unique_ptr<SpeechEncoder> Load(const TensorSource& source,
                                             const EncoderConfig& config,
                                             std::string* error);
  // features: [frames, feature_dim]. out: [out_frames, hidden].
  bool Encode(const float* features, int frames, std::vector<float>* out,
              int* out_frames, const DumpFn& dump, std::string* error) const;
  const EncoderConfig& config() const;
  // Numero de parametros cargados.
  std::size_t parameter_count() const;

private:
  struct Impl;
  explicit SpeechEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace seamless
