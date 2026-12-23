// Herramienta de pruebas de SeamlessM4T v2, independiente de Gufo.
//
//   seamless_cli tokenize MODELO.gguf < textos_separados_por_NUL
//   seamless_cli decode   MODELO.gguf < ids_por_linea
//
// Se compila con el g++ de la imagen de Gufo (ver tools/build_cli.sh).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "../src/gguf_lite.hpp"
#include "../src/gpu.hpp"
#include "../src/seamless_model.hpp"
#include "../src/text_model.hpp"
#include "../src/tokenizer.hpp"

using namespace seamless;

static std::vector<std::string> SplitNul(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == '\0') {
      out.push_back(cur);
      cur.clear();
    } else {
      cur += c;
    }
  }
  out.push_back(cur);
  return out;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: seamless_cli <command> MODEL.gguf [args]\n");
    return 2;
  }
  const std::string cmd = argv[1];
  std::string error;
  auto gguf = GgufFile::Open(argv[2], &error);
  if (!gguf) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  if (cmd == "tensors") {
    for (const auto& [name, t] : gguf->tensors()) {
      std::printf("%s [", name.c_str());
      for (std::size_t i = 0; i < t.dims.size(); ++i)
        std::printf(i ? ",%llu" : "%llu", (unsigned long long)t.dims[i]);
      std::printf("] type=%u\n", t.type);
    }
    return 0;
  }
  if (cmd == "tokenize" || cmd == "decode" || cmd == "normalize") {
    auto tk = Tokenizer::FromGguf(*gguf, &error);
    if (!tk) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    std::string input((std::istreambuf_iterator<char>(std::cin)),
                      std::istreambuf_iterator<char>());
    if (cmd == "tokenize") {
      for (const auto& text : SplitNul(input)) {
        const auto ids = tk->Encode(text);
        for (std::size_t i = 0; i < ids.size(); ++i)
          std::printf(i ? " %d" : "%d", ids[i]);
        std::printf("\n");
      }
    } else if (cmd == "normalize") {
      for (const auto& text : SplitNul(input)) std::printf("%s\n", tk->Normalize(text).c_str());
    } else {
      std::istringstream lines(input);
      std::string line;
      while (std::getline(lines, line)) {
        std::istringstream ls(line);
        std::vector<int> ids;
        int v;
        while (ls >> v) ids.push_back(v);
        std::printf("%s\n", tk->Decode(ids).c_str());
      }
    }
    return 0;
  }
  if (cmd == "t2tt") {  // stdin: "origen\tdestino\ttexto" por linea
    auto tk = Tokenizer::FromGguf(*gguf, &error);
    if (!tk) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
    auto t0 = std::chrono::steady_clock::now();
    auto model = TextModel::Load(*gguf, TextConfig{}, true, &error);
    if (!model) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
    std::fprintf(stderr, "load %.1fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto a = line.find('\t'), b = line.find('\t', a + 1);
      if (a == std::string::npos || b == std::string::npos) continue;
      const std::string src = line.substr(0, a), tgt = line.substr(a + 1, b - a - 1), text = line.substr(b + 1);
      const int sl = tk->TextLangId(src), tl = tk->TextLangId(tgt);
      if (sl < 0 || tl < 0) { std::printf("ERR lang\n"); continue; }
      std::vector<int> in{sl};
      for (int id : tk->Encode(text)) in.push_back(id);
      in.push_back(Tokenizer::kEos);
      auto t1 = std::chrono::steady_clock::now();
      std::vector<float> enc;
      std::vector<int> ids;
      if (!model->Encode(in, &enc, &error) ||
          !model->Generate(enc.data(), static_cast<int>(in.size()), {Tokenizer::kEos, tl}, 256, &ids, &error,
                            std::getenv("SEAMLESS_M4T_NUM_BEAMS") ? std::max(1, std::atoi(std::getenv("SEAMLESS_M4T_NUM_BEAMS"))) : 1)) {
        std::printf("ERR %s\n", error.c_str());
        continue;
      }
      std::fprintf(stderr, "%zu tokens in %.2fs\n", ids.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
      for (std::size_t i = 0; i < ids.size(); ++i) std::printf(i ? " %d" : "%d", ids[i]);
      std::printf("\t%s\n", tk->Decode(ids).c_str());
    }
    return 0;
  }
  if (cmd == "s2tt") {  // argv: s2tt MODELO IDIOMA audio.wav... (WAV PCM16 16 kHz mono)
    if (argc < 5) { std::fprintf(stderr, "usage: s2tt MODEL LANG WAV...\n"); return 2; }
    auto model = SeamlessModel::Open(argv[2], &error);
    if (!model) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
    for (int a = 4; a < argc; ++a) {
      std::FILE* f = std::fopen(argv[a], "rb");
      if (!f) { std::printf("ERR cannot open %s\n", argv[a]); continue; }
      std::vector<unsigned char> raw;
      unsigned char buf[65536];
      std::size_t n;
      while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) raw.insert(raw.end(), buf, buf + n);
      std::fclose(f);
      std::vector<float> pcm;
      std::size_t pos = 12, data_at = 0, data_len = 0;  // busca el chunk "data"
      while (pos + 8 <= raw.size()) {
        const std::size_t len = raw[pos + 4] | (raw[pos + 5] << 8) | (raw[pos + 6] << 16) |
                                (static_cast<std::size_t>(raw[pos + 7]) << 24);
        if (std::string(raw.begin() + pos, raw.begin() + pos + 4) == "data") {
          data_at = pos + 8;
          data_len = std::min(len, raw.size() - data_at);
          break;
        }
        pos += 8 + len + (len & 1);
      }
      for (std::size_t i = data_at; i + 1 < data_at + data_len; i += 2)
        pcm.push_back(static_cast<std::int16_t>(raw[i] | (raw[i + 1] << 8)) / 32768.0f);
      TextResult r;
      if (!model->TranslateSpeech(pcm.data(), pcm.size(), argv[3], 0, &r, &error)) {
        std::printf("ERR %s\n", error.c_str());
        continue;
      }
      std::fprintf(stderr, "fbank %.0f ms, encoder %.0f ms, decoder %.0f ms (%zu tokens)\n",
                   r.features_ms, r.encode_ms, r.decode_ms, r.ids.size());
      for (std::size_t i = 0; i < r.ids.size(); ++i) std::printf(i ? " %d" : "%d", r.ids[i]);
      std::printf("\t%s\n", r.text.c_str());
    }
    return 0;
  }
  if (cmd == "t2st" || cmd == "s2st") {
    // t2st MODELO SALIDA_DIR  (stdin: origen\tdestino\ttexto)
    // s2st MODELO SALIDA_DIR DESTINO WAV...
    if (argc < 4) { std::fprintf(stderr, "usage: %s MODEL OUTDIR ...\n", cmd.c_str()); return 2; }
    auto model = SeamlessModel::Open(argv[2], &error);
    if (!model) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
    const std::string outdir = argv[3];
    int index = 0;
    auto emit = [&](const SpeechResult& r) {
      std::fprintf(stderr, "t2u %.0f ms, vocoder %.0f ms, %zu units, %zu samples (trim %zu)\n",
                   r.t2u_ms, r.vocoder_ms, r.units.size(), r.wav.size(), r.trimmed_samples);
      for (std::size_t i = 0; i < r.text.ids.size(); ++i) std::printf(i ? " %d" : "%d", r.text.ids[i]);
      std::printf("\t");
      for (std::size_t i = 0; i < r.units.size(); ++i) std::printf(i ? " %d" : "%d", r.units[i]);
      std::printf("\t%zu\t%zu\t%s\n", r.wav.size(), r.trimmed_samples, r.text.text.c_str());
      std::FILE* f = std::fopen((outdir + "/out_" + std::to_string(index) + ".f32").c_str(), "wb");
      if (f) { std::fwrite(r.wav.data(), 4, r.wav.size(), f); std::fclose(f); }
      ++index;
    };
    if (cmd == "t2st") {
      std::string line;
      while (std::getline(std::cin, line)) {
        const auto a = line.find('\t'), b = line.find('\t', a + 1);
        if (a == std::string::npos || b == std::string::npos) continue;
        SpeechResult r;
        if (!model->TextToSpeech(line.substr(b + 1), line.substr(0, a), line.substr(a + 1, b - a - 1), 0, 0, &r, &error)) {
          std::printf("ERR %s\n", error.c_str());
          continue;
        }
        emit(r);
      }
    } else {
      for (int a = 5; a < argc; ++a) {
        std::FILE* f = std::fopen(argv[a], "rb");
        if (!f) { std::printf("ERR cannot open %s\n", argv[a]); continue; }
        std::vector<unsigned char> raw;
        unsigned char buf[65536];
        std::size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) raw.insert(raw.end(), buf, buf + n);
        std::fclose(f);
        std::vector<float> pcm;
        std::size_t pos = 12, data_at = 0, data_len = 0;
        while (pos + 8 <= raw.size()) {
          const std::size_t len = raw[pos + 4] | (raw[pos + 5] << 8) | (raw[pos + 6] << 16) | (static_cast<std::size_t>(raw[pos + 7]) << 24);
          if (std::string(raw.begin() + pos, raw.begin() + pos + 4) == "data") { data_at = pos + 8; data_len = std::min(len, raw.size() - data_at); break; }
          pos += 8 + len + (len & 1);
        }
        for (std::size_t i = data_at; i + 1 < data_at + data_len; i += 2)
          pcm.push_back(static_cast<std::int16_t>(raw[i] | (raw[i + 1] << 8)) / 32768.0f);
        SpeechResult r;
        if (!model->SpeechToSpeech(pcm.data(), pcm.size(), argv[4], 0, 0, &r, &error)) {
          std::printf("ERR %s\n", error.c_str());
          continue;
        }
        emit(r);
      }
    }
    return 0;
  }
  std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 2;
}
