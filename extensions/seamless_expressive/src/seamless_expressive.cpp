// Extension de Gufo para SeamlessM4T v2.
//
// Que hace hoy:
//   * se registra como proveedor de reconocimiento de voz ("seamless-expressive");
//   * reconoce un GGUF generado con tools/seamless_to_gguf.py
//     (general.architecture == "seamless_expressive");
//   * voz -> texto: encoder w2v-BERT 2.0 (24 capas conformer + adaptador) y
//     decodificador de texto NLLB de 24 capas con busqueda voraz;
//   * el idioma de la peticion ("language") es el idioma de SALIDA: si es el
//     mismo que el hablado es una transcripcion (ASR); si es otro, una
//     traduccion de voz a texto (S2TT). Sin idioma se usa
//     SEAMLESS_M4T_DEFAULT_LANGUAGE o "eng".
//
// La logica del modelo vive en src/seamless_model.cpp y no depende de Gufo.
//
// Depuracion: con SEAMLESS_M4T_DUMP_DIR=/ruta se escribe cada etapa del
// encoder como float32 crudo para compararla con la referencia de transformers.
#include <gufo/ext/asr.hpp>
#include <gufo/ext/audio.hpp>
#include <gufo/ext/generated/seamless_expressive_constants.hpp>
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

#include "seamless_model.hpp"

namespace {

namespace fs = std::filesystem;
using gufo::core::GgmlType;

constexpr std::string_view kArchitecture = "seamless_expressive";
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

// model_root puede ser el propio .gguf o una carpeta que lo contiene. Devuelve
// el lector y la ruta del archivo elegido.
std::unique_ptr<gufo::core::GgufReader> OpenModel(std::string_view model_root,
                                                  std::string* error,
                                                  fs::path* chosen = nullptr) {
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
    if (auto reader = OpenIfSeamless(file, &last_error)) {
      if (chosen != nullptr) *chosen = file;
      return reader;
    }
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
  explicit SeamlessAsrRunner(std::unique_ptr<seamless::SeamlessModel> model)
      : model_(std::move(model)) {}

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

    // Idioma de salida.
    std::string wanted;
    if (request.language && !request.language->empty()) {
      wanted = *request.language;
    } else if (const char* env = std::getenv("SEAMLESS_M4T_DEFAULT_LANGUAGE")) {
      wanted = env;
    } else {
      wanted = "eng";
    }
    const std::string lang = model_->ResolveLanguage(wanted);
    if (lang.empty()) {
      result->invalid_request = true;
      if (error != nullptr) *error = "unsupported language: " + wanted;
      return false;
    }
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr) *error = "cancelled";
      return false;
    }

    seamless::DumpFn dump;
    if (const char* dir = std::getenv("SEAMLESS_M4T_DUMP_DIR");
        dir != nullptr && *dir != '\0') {
      const std::string d = dir;
      dump = [d](const std::string& name, const float* data, int rows, int cols) {
        std::FILE* f = std::fopen((d + "/" + name + ".f32").c_str(), "wb");
        if (f == nullptr) return;
        std::fwrite(data, sizeof(float), static_cast<std::size_t>(rows) * cols, f);
        std::fclose(f);
      };
    }

    seamless::TextResult text;
    std::string run_error;
    const int max_new = request.max_new_tokens > 0
                            ? static_cast<int>(request.max_new_tokens)
                            : 0;
    if (!model_->TranslateSpeech(pcm.data(), pcm.size(), lang, max_new, &text,
                                 &run_error, dump)) {
      if (run_error.find("shorter") != std::string::npos ||
          run_error.find("too short") != std::string::npos)
        result->invalid_audio = true;
      if (error != nullptr) *error = "seamless-expressive: " + run_error;
      return false;
    }
    result->language = lang;
    result->text = text.text;
    result->decoded = text.text;
    result->audio_samples = pcm.size();
    result->audio_tokens = static_cast<std::size_t>(text.input_frames);
    result->prompt_tokens = 2;
    for (std::size_t i = 2; i < text.ids.size(); ++i)
      result->generated_ids.push_back(static_cast<std::uint32_t>(text.ids[i]));
    result->timings.feature_extraction_ms = text.features_ms;
    result->timings.audio_encoder_ms = text.encode_ms;
    result->timings.text_decoder_ms = text.decode_ms;
    result->timings.total_ms = NowMs() - t_start;
    if (request.on_text) request.on_text(result->text);
    return true;
  }

  std::string ModelId() const override { return "seamless-expressive"; }
  std::uint64_t MaximumAudioSeconds() const override { return 300; }
  std::uint32_t InputSampleRate() const override { return 16000; }
  std::string BackendName() const override { return "cpu"; }

private:
  std::unique_ptr<seamless::SeamlessModel> model_;
};

std::unique_ptr<gufo::ext::AsrRunner> Create(const std::string& model_root,
                                             std::size_t /*maximum_context*/,
                                             std::string* error) {
  fs::path file;
  auto reader = OpenModel(model_root, error, &file);
  if (!reader) return nullptr;
  reader.reset();
  auto model = seamless::SeamlessModel::Open(file.string(), error);
  if (!model) return nullptr;
  return std::make_unique<SeamlessAsrRunner>(std::move(model));
}

}  // namespace

// Entrada de la extension: no hay nada comun que registrar.
void seamless_expressive_register(gufo::ext::Registry&) {}

// Entrada del proveedor: metadatos generados desde extension.json + fabrica.
void seamless_expressive_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_seamless_expressive::kProvider_seamless_expressive);
  registry.AddAsrProvider({
      .id = "seamless-expressive",
      .probe = &Probe,
      .resolve = &Resolve,
      .create = &Create,
  });
}
