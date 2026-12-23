// Extension de Gufo para SeamlessM4T v2.
//
// Que hace hoy:
//   * se registra como proveedor de reconocimiento de voz ("seamless-m4t-v2");
//   * reconoce un GGUF generado con tools/seamless_to_gguf.py
//     (general.architecture == "seamless_m4t_v2");
//   * carga el encoder de voz w2v-BERT 2.0 completo (24 capas conformer +
//     adaptador) y lo ejecuta sobre el audio (src/speech_encoder.cpp).
//
// Que NO hace todavia: decodificar texto. Transcribe() ejecuta el encoder,
// informa de lo que obtuvo y devuelve un error que dice que falta el decoder.
//
// Depuracion: con SEAMLESS_M4T_DUMP_DIR=/ruta se escribe cada etapa del
// encoder como float32 crudo (fbank, proj, layer00..23, enc_norm, adapter,
// final) para compararla con la referencia de transformers.
#include <gufo/ext/asr.hpp>
#include <gufo/ext/audio.hpp>
#include <gufo/ext/generated/seamless_m4t_v2_constants.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/registry.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <variant>
#include <vector>

#include "speech_encoder.hpp"

namespace {

namespace fs = std::filesystem;
using gufo::core::GgmlType;

constexpr std::string_view kArchitecture = "seamless_m4t_v2";
constexpr std::string_view kComponents[] = {
    "speech_encoder.", "text_encoder.", "text_decoder.", "t2u_model.",
    "vocoder."};

std::unique_ptr<gufo::core::GgufReader> OpenIfSeamless(const fs::path& path,
                                                       std::string* error) {
  auto reader = gufo::core::GgufReader::OpenFile(path, error);
  if (!reader) return nullptr;
  const auto architecture = reader->GetMetadataString("general.architecture");
  if (!architecture || *architecture != kArchitecture) {
    if (error != nullptr) {
      *error = path.string() + ": general.architecture is not " +
               std::string(kArchitecture);
    }
    return nullptr;
  }
  return reader;
}

// model_root puede ser el propio .gguf o una carpeta que lo contiene.
std::unique_ptr<gufo::core::GgufReader> OpenModel(std::string_view model_root,
                                                  std::string* error) {
  const fs::path root{std::string(model_root)};
  std::error_code ec;
  std::vector<fs::path> files;
  if (fs::is_regular_file(root, ec)) {
    files.push_back(root);
  } else if (fs::is_directory(root, ec)) {
    for (const auto& entry : fs::directory_iterator(root, ec)) {
      if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf") {
        files.push_back(entry.path());
      }
    }
  }
  if (files.empty()) {
    if (error != nullptr) *error = "no .gguf file under " + root.string();
    return nullptr;
  }
  std::string last_error;
  for (const auto& file : files) {
    if (auto reader = OpenIfSeamless(file, &last_error)) return reader;
  }
  if (error != nullptr) *error = last_error;
  return nullptr;
}

bool Probe(std::string_view model_root) {
  std::string ignored;
  return OpenModel(model_root, &ignored) != nullptr;
}

bool Resolve(std::string_view model_root, std::string* error) {
  return OpenModel(model_root, error) != nullptr;
}

// ---------------------------------------------------------------------------
// GGUF -> float32
// ---------------------------------------------------------------------------
float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = (h >> 15) & 1u;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t man = h & 0x3FFu;
  std::uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign << 31;
    } else {  // subnormal: normalizar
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

// Convierte los elementos [begin, end) del tensor a float32.
bool ConvertRange(const gufo::core::GgufTensorInfo& t, std::size_t begin,
                  std::size_t end, float* dst) {
  const auto* bytes = static_cast<const std::uint8_t*>(t.data);
  switch (t.type) {
    case GgmlType::kF32:
      std::memcpy(dst, bytes + begin * 4, (end - begin) * 4);
      return true;
    case GgmlType::kF16:
      for (std::size_t i = begin; i < end; ++i) {
        std::uint16_t h;
        std::memcpy(&h, bytes + i * 2, 2);
        dst[i - begin] = HalfToFloat(h);
      }
      return true;
    case GgmlType::kBF16:
      for (std::size_t i = begin; i < end; ++i) {
        std::uint16_t h;
        std::memcpy(&h, bytes + i * 2, 2);
        const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
        std::memcpy(&dst[i - begin], &bits, 4);
      }
      return true;
    case GgmlType::kQ8_0: {
      // Bloques de 32: escala f16 + 32 enteros de 8 bits (34 bytes).
      for (std::size_t i = begin; i < end; ++i) {
        const std::size_t block = i / 32, lane = i % 32;
        const std::uint8_t* b = bytes + block * 34;
        std::uint16_t h;
        std::memcpy(&h, b, 2);
        dst[i - begin] = HalfToFloat(h) *
                         static_cast<float>(static_cast<std::int8_t>(b[2 + lane]));
      }
      return true;
    }
    default:
      return false;
  }
}

bool TensorToFloat(const gufo::core::GgufTensorInfo& t, seamless::Tensor* out,
                   std::string* error) {
  const std::size_t n = static_cast<std::size_t>(t.ElementCount());
  out->shape.clear();
  for (auto it = t.dimensions.rbegin(); it != t.dimensions.rend(); ++it)
    out->shape.push_back(static_cast<std::int64_t>(*it));  // orden de torch
  out->data.resize(n);
  const std::size_t chunks =
      n > (1u << 20) ? std::min<std::size_t>(
                           std::max(1u, std::thread::hardware_concurrency()), 32)
                     : 1;
  // Q8_0 trabaja por bloques: alinear los cortes a 32 elementos.
  const std::size_t step = (n + chunks - 1) / chunks;
  const std::size_t aligned = (step + 31) / 32 * 32;
  std::vector<std::thread> pool;
  std::vector<char> ok(chunks, 1);
  for (std::size_t c = 0; c < chunks; ++c) {
    const std::size_t b = std::min(n, c * aligned), e = std::min(n, b + aligned);
    if (b >= e) continue;
    pool.emplace_back([&, c, b, e] {
      ok[c] = ConvertRange(t, b, e, out->data.data() + b) ? 1 : 0;
    });
  }
  for (auto& th : pool) th.join();
  for (char v : ok) {
    if (!v) {
      if (error != nullptr)
        *error = std::string(t.name) + ": unsupported tensor type " +
                 std::string(gufo::core::ToString(t.type));
      return false;
    }
  }
  return true;
}

// Entero de los metadatos (con o sin signo), o `fallback`.
int MetaInt(const gufo::core::GgufReader& r, const std::string& key,
            int fallback) {
  const auto* m = r.FindMetadata("seamless_m4t_v2." + key);
  if (m == nullptr) return fallback;
  if (const auto* u = std::get_if<std::uint64_t>(&m->value))
    return static_cast<int>(*u);
  if (const auto* s = std::get_if<std::int64_t>(&m->value))
    return static_cast<int>(*s);
  return fallback;
}

seamless::EncoderConfig ConfigFromGguf(const gufo::core::GgufReader& r) {
  seamless::EncoderConfig c;
  c.hidden = MetaInt(r, "hidden_size", c.hidden);
  c.heads = MetaInt(r, "speech_encoder_attention_heads", c.heads);
  c.layers = MetaInt(r, "speech_encoder_layers", c.layers);
  c.ffn = MetaInt(r, "speech_encoder_intermediate_size", c.ffn);
  c.conv_kernel = MetaInt(r, "conv_depthwise_kernel_size", c.conv_kernel);
  c.left_positions = MetaInt(r, "left_max_position_embeddings", c.left_positions);
  c.right_positions =
      MetaInt(r, "right_max_position_embeddings", c.right_positions);
  c.adapter_kernel = MetaInt(r, "adaptor_kernel_size", c.adapter_kernel);
  c.adapter_stride = MetaInt(r, "adaptor_stride", c.adapter_stride);
  c.adapter_layers = MetaInt(r, "num_adapter_layers", c.adapter_layers);
  c.feature_dim = MetaInt(r, "feature_projection_input_dim", c.feature_dim);
  return c;
}

double NowMs() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(
             clock::now().time_since_epoch())
      .count();
}

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------
class SeamlessAsrRunner final : public gufo::ext::AsrRunner {
public:
  explicit SeamlessAsrRunner(std::unique_ptr<gufo::core::GgufReader> reader)
      : reader_(std::move(reader)) {}

  // Cuenta tensores por componente, falla si falta alguno y carga el encoder.
  bool Load(std::string* error) {
    std::size_t counts[std::size(kComponents)] = {};
    for (const auto& tensor : reader_->GetTensors()) {
      for (std::size_t i = 0; i < std::size(kComponents); ++i) {
        if (tensor.name.starts_with(kComponents[i])) ++counts[i];
      }
    }
    for (std::size_t i = 0; i < std::size(kComponents); ++i) {
      if (counts[i] == 0) {
        if (error != nullptr) {
          *error = "the GGUF has no '" + std::string(kComponents[i]) +
                   "' tensors";
        }
        return false;
      }
      summary_ += std::string(kComponents[i]) + std::to_string(counts[i]) + " ";
    }
    const double t0 = NowMs();
    const gufo::core::GgufReader* reader = reader_.get();
    seamless::TensorSource source = [reader](const std::string& name,
                                             seamless::Tensor* out,
                                             std::string* err) {
      const auto* info = reader->FindTensor(name);
      if (info == nullptr) {
        if (err != nullptr) *err = "missing tensor " + name;
        return false;
      }
      return TensorToFloat(*info, out, err);
    };
    encoder_ =
        seamless::SpeechEncoder::Load(source, ConfigFromGguf(*reader_), error);
    if (!encoder_) return false;
    load_ms_ = NowMs() - t0;
    return true;
  }

  bool Transcribe(const gufo::ext::TranscriptionRequest& request,
                  const gufo::ext::CancellationCheck& is_cancelled,
                  gufo::ext::TranscriptionResult* result,
                  std::string* error) override {
    const double t_start = NowMs();
    std::vector<float> pcm;
    if (!request.pcm16k.empty()) {
      pcm.assign(request.pcm16k.begin(), request.pcm16k.end());
    } else if (!request.wav.empty()) {
      try {
        gufo::core::AudioLimits limits;
        limits.formats = gufo::core::AudioFormats::kAll;
        limits.max_seconds = MaximumAudioSeconds();
        limits.downmix_mono = true;
        auto decoded = gufo::core::DecodeAudio(request.wav, limits);
        pcm = decoded.sample_rate == 16000
                  ? std::move(decoded.samples)
                  : gufo::core::Resample(decoded.samples, decoded.sample_rate,
                                         16000);
      } catch (const std::exception& e) {
        result->invalid_audio = true;
        if (error != nullptr)
          *error = std::string("cannot decode audio: ") + e.what();
        return false;
      }
    } else {
      result->invalid_request = true;
      if (error != nullptr) *error = "no audio supplied";
      return false;
    }
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr) *error = "cancelled";
      return false;
    }

    std::vector<float> features;
    int frames = 0;
    std::string fe_error;
    const double t_fe = NowMs();
    if (!seamless::ComputeFbank(pcm.data(), pcm.size(), &features, &frames,
                                &fe_error)) {
      result->invalid_audio = true;
      if (error != nullptr) *error = fe_error;
      return false;
    }
    const double fe_ms = NowMs() - t_fe;

    const char* dump_dir = std::getenv("SEAMLESS_M4T_DUMP_DIR");
    seamless::DumpFn dump;
    if (dump_dir != nullptr && *dump_dir != '\0') {
      const std::string dir = dump_dir;
      dump = [dir](const std::string& name, const float* data, int rows,
                   int cols) {
        std::FILE* f = std::fopen((dir + "/" + name + ".f32").c_str(), "wb");
        if (f == nullptr) return;
        std::fwrite(data, sizeof(float), static_cast<std::size_t>(rows) * cols,
                    f);
        std::fclose(f);
      };
    }

    std::vector<float> states;
    int out_frames = 0;
    std::string enc_error;
    const double t_enc = NowMs();
    if (!encoder_->Encode(features.data(), frames, &states, &out_frames, dump,
                          &enc_error)) {
      if (error != nullptr) *error = "speech encoder failed: " + enc_error;
      return false;
    }
    const double enc_ms = NowMs() - t_enc;

    double sum = 0.0, sq = 0.0;
    for (float v : states) {
      sum += v;
      sq += static_cast<double>(v) * v;
    }
    const double count = static_cast<double>(states.size());
    const double mean = sum / count;
    const double stddev = std::sqrt(std::max(0.0, sq / count - mean * mean));

    result->audio_samples = pcm.size();
    result->audio_tokens = static_cast<std::size_t>(out_frames);
    result->timings.feature_extraction_ms = fe_ms;
    result->timings.audio_encoder_ms = enc_ms;
    result->timings.total_ms = NowMs() - t_start;

    char stats[256];
    std::snprintf(stats, sizeof stats,
                  "speech encoder ok: %zu samples -> %d fbank frames -> %d "
                  "states x %d (mean %.4f, std %.4f; features %.0f ms, "
                  "encoder %.0f ms)",
                  pcm.size(), frames, out_frames, encoder_->config().hidden,
                  mean, stddev, fe_ms, enc_ms);
    if (error != nullptr) {
      *error = std::string("seamless-m4t-v2: ") + stats +
               "; the text decoder is not implemented yet, so there is no "
               "transcript";
    }
    return false;
  }

  std::string ModelId() const override { return "seamless-m4t-v2"; }
  std::uint64_t MaximumAudioSeconds() const override { return 300; }
  std::uint32_t InputSampleRate() const override { return 16000; }
  std::string BackendName() const override { return "cpu"; }

  const std::string& summary() const { return summary_; }
  double load_ms() const { return load_ms_; }

private:
  std::unique_ptr<gufo::core::GgufReader> reader_;
  std::unique_ptr<seamless::SpeechEncoder> encoder_;
  std::string summary_;
  double load_ms_ = 0.0;
};

std::unique_ptr<gufo::ext::AsrRunner> Create(const std::string& model_root,
                                             std::size_t /*maximum_context*/,
                                             std::string* error) {
  auto reader = OpenModel(model_root, error);
  if (!reader) return nullptr;
  auto runner = std::make_unique<SeamlessAsrRunner>(std::move(reader));
  if (!runner->Load(error)) return nullptr;
  return runner;
}

}  // namespace

// Entrada de la extension: no hay nada comun que registrar.
void seamless_m4t_v2_register(gufo::ext::Registry&) {}

// Entrada del proveedor: metadatos generados desde extension.json + fabrica.
void seamless_m4t_v2_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_seamless_m4t_v2::kProvider_seamless_m4t_v2);
  registry.AddAsrProvider({
      .id = "seamless-m4t-v2",
      .probe = &Probe,
      .resolve = &Resolve,
      .create = &Create,
  });
}
