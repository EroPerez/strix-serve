// Esqueleto de la extension de Gufo para SeamlessM4T v2.
//
// Que hace hoy:
//   * se registra como proveedor de reconocimiento de voz ("seamless-m4t-v2");
//   * reconoce un GGUF generado con tools/seamless_to_gguf.py
//     (general.architecture == "seamless_m4t_v2");
//   * lo abre, comprueba que tiene los cinco componentes del modelo y crea un
//     runner que informa de lo que ha cargado.
//
// Que NO hace todavia: inferencia. Transcribe() devuelve un error claro.
#include <gufo/ext/asr.hpp>
#include <gufo/ext/generated/seamless_m4t_v2_constants.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/registry.hpp>

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;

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

class SeamlessAsrRunner final : public gufo::ext::AsrRunner {
public:
  explicit SeamlessAsrRunner(std::unique_ptr<gufo::core::GgufReader> reader)
      : reader_(std::move(reader)) {}

  // Cuenta tensores por componente y falla si falta alguno.
  bool Validate(std::string* error) {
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
    return true;
  }

  const std::string& summary() const { return summary_; }

  bool Transcribe(const gufo::ext::TranscriptionRequest&,
                  const gufo::ext::CancellationCheck&,
                  gufo::ext::TranscriptionResult*,
                  std::string* error) override {
    if (error != nullptr) {
      *error =
          "seamless-m4t-v2: the GGUF loaded and validated (" + summary_ +
          "tensors), but inference is not implemented yet";
    }
    return false;
  }

  std::string ModelId() const override { return "seamless-m4t-v2"; }
  std::uint64_t MaximumAudioSeconds() const override { return 600; }
  std::uint32_t InputSampleRate() const override { return 16000; }
  std::string BackendName() const override { return "none"; }

private:
  std::unique_ptr<gufo::core::GgufReader> reader_;
  std::string summary_;
};

std::unique_ptr<gufo::ext::AsrRunner> Create(const std::string& model_root,
                                             std::size_t /*maximum_context*/,
                                             std::string* error) {
  auto reader = OpenModel(model_root, error);
  if (!reader) return nullptr;
  auto runner = std::make_unique<SeamlessAsrRunner>(std::move(reader));
  if (!runner->Validate(error)) return nullptr;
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
