// Tokenizador de SeamlessM4T v2 en C++ puro: SentencePiece BPE con la
// normalizacion nmt_nfkc de la tabla precompilada del propio modelo.
//
// Todo sale del GGUF: el modelo .spm (bytes), la lista final de piezas y los
// tokens de idioma. Los ids son los de fairseq/HF (id de sentencepiece + 1).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf_lite.hpp"

namespace seamless {

class Tokenizer {
public:
  static std::unique_ptr<Tokenizer> FromGguf(const GgufFile& gguf,
                                             std::string* error);

  // Normaliza y trocea; sin tokens especiales.
  std::vector<int> Encode(const std::string& text) const;
  // Une las piezas; omite especiales (ids 0..3 y tokens de idioma).
  std::string Decode(const std::vector<int>& ids) const;
  // Texto normalizado (para depurar).
  std::string Normalize(const std::string& text) const;

  // Id del token de idioma ("eng" -> id de __eng__), o -1.
  int TextLangId(const std::string& lang) const;
  const std::string& Piece(int id) const { return pieces_[id]; }
  int vocab_size() const { return static_cast<int>(pieces_.size()); }

  static constexpr int kPad = 0, kUnk = 1, kBos = 2, kEos = 3;

private:
  struct SpmPiece {
    std::string text;
    float score = 0;
    int type = 1;
  };
  bool Parse(const std::vector<std::uint8_t>& model, std::string* error);

  std::vector<SpmPiece> spm_;
  std::unordered_map<std::string, int> spm_index_;  // pieza -> id spm
  std::vector<std::string> pieces_;                 // id final -> texto
  std::unordered_map<std::string, int> lang_ids_;
  int first_lang_id_ = 1 << 30;

  // Normalizador
  std::vector<std::uint32_t> trie_;
  std::string pool_;
  bool add_dummy_prefix_ = true, remove_extra_ws_ = true, escape_ws_ = true;
};

}  // namespace seamless
