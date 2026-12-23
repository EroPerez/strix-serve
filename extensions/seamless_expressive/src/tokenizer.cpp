#include "tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <queue>

namespace seamless {

namespace {

// ---- protobuf minimo ------------------------------------------------------
struct Pb {
  const std::uint8_t* p;
  const std::uint8_t* end;
  bool ok = true;
  bool Done() const { return p >= end; }
  std::uint64_t Varint() {
    std::uint64_t v = 0;
    int shift = 0;
    while (p < end) {
      const std::uint8_t b = *p++;
      v |= static_cast<std::uint64_t>(b & 0x7F) << shift;
      if ((b & 0x80) == 0) return v;
      shift += 7;
      if (shift > 63) break;
    }
    ok = false;
    return 0;
  }
  // Devuelve (campo, tipo de cable).
  bool Tag(std::uint32_t* field, std::uint32_t* wire) {
    if (Done()) return false;
    const std::uint64_t t = Varint();
    *field = static_cast<std::uint32_t>(t >> 3);
    *wire = static_cast<std::uint32_t>(t & 7);
    return ok;
  }
  // Campo de longitud variable.
  bool Bytes(const std::uint8_t** data, std::size_t* len) {
    const std::uint64_t n = Varint();
    if (!ok || static_cast<std::uint64_t>(end - p) < n) return ok = false;
    *data = p;
    *len = static_cast<std::size_t>(n);
    p += n;
    return true;
  }
  void SkipValue(std::uint32_t wire) {
    switch (wire) {
      case 0: Varint(); break;
      case 1: p += 8; break;
      case 2: {
        const std::uint8_t* d = nullptr;
        std::size_t n = 0;
        Bytes(&d, &n);
        break;
      }
      case 5: p += 4; break;
      default: ok = false;
    }
    if (p > end) ok = false;
  }
};

inline int Utf8Len(std::uint8_t lead) {
  if (lead < 0x80) return 1;
  if (lead >= 0xC0 && lead < 0xE0) return 2;
  if (lead >= 0xE0 && lead < 0xF0) return 3;
  if (lead >= 0xF0 && lead < 0xF8) return 4;
  return 1;
}

// Longitud de un caracter UTF-8 valido en `s` (con continuaciones correctas),
// o 0 si es invalido.
int ValidUtf8Len(const std::uint8_t* s, std::size_t remaining) {
  const int n = Utf8Len(s[0]);
  if (n == 1) return s[0] < 0x80 ? 1 : 0;
  if (static_cast<std::size_t>(n) > remaining) return 0;
  for (int i = 1; i < n; ++i)
    if ((s[i] & 0xC0) != 0x80) return 0;
  return n;
}

constexpr const char* kSpace = "\xE2\x96\x81";  // U+2581 "▁"

// ---- trie double-array (darts-clone) --------------------------------------
inline std::uint32_t DaOffset(std::uint32_t u) {
  return (u >> 10) << ((u & (1u << 9)) >> 6);
}
inline std::uint32_t DaLabel(std::uint32_t u) { return u & ((1u << 31) | 0xFF); }
inline bool DaLeaf(std::uint32_t u) { return ((u >> 8) & 1u) != 0; }
inline std::uint32_t DaValue(std::uint32_t u) { return u & ((1u << 31) - 1); }

// Mayor prefijo de `key` presente en el trie; false si no hay ninguno.
bool LongestPrefix(const std::vector<std::uint32_t>& da, const std::uint8_t* key,
                   std::size_t len, std::size_t* out_len,
                   std::uint32_t* out_value) {
  if (da.empty()) return false;
  std::size_t node = 0;
  std::uint32_t unit = da[node];
  node ^= DaOffset(unit);
  bool found = false;
  for (std::size_t i = 0; i < len; ++i) {
    const std::uint8_t k = key[i];
    node ^= k;
    if (node >= da.size()) break;
    unit = da[node];
    if (DaLabel(unit) != k) break;
    node ^= DaOffset(unit);
    if (DaLeaf(unit)) {
      if (node >= da.size()) break;
      *out_len = i + 1;
      *out_value = DaValue(da[node]);
      found = true;
    }
  }
  return found;
}

}  // namespace

bool Tokenizer::Parse(const std::vector<std::uint8_t>& model,
                      std::string* error) {
  Pb top{model.data(), model.data() + model.size()};
  std::uint32_t field, wire;
  while (top.Tag(&field, &wire)) {
    if (field == 1 && wire == 2) {  // SentencePiece
      const std::uint8_t* d = nullptr;
      std::size_t n = 0;
      if (!top.Bytes(&d, &n)) break;
      Pb in{d, d + n};
      SpmPiece piece;
      std::uint32_t f, w;
      while (in.Tag(&f, &w)) {
        if (f == 1 && w == 2) {
          const std::uint8_t* s = nullptr;
          std::size_t sl = 0;
          in.Bytes(&s, &sl);
          piece.text.assign(reinterpret_cast<const char*>(s), sl);
        } else if (f == 2 && w == 5) {
          std::memcpy(&piece.score, in.p, 4);
          in.p += 4;
        } else if (f == 3 && w == 0) {
          piece.type = static_cast<int>(in.Varint());
        } else {
          in.SkipValue(w);
        }
        if (!in.ok) break;
      }
      spm_.push_back(std::move(piece));
    } else if (field == 3 && wire == 2) {  // NormalizerSpec
      const std::uint8_t* d = nullptr;
      std::size_t n = 0;
      if (!top.Bytes(&d, &n)) break;
      Pb in{d, d + n};
      std::uint32_t f, w;
      while (in.Tag(&f, &w)) {
        if (f == 2 && w == 2) {
          const std::uint8_t* s = nullptr;
          std::size_t sl = 0;
          in.Bytes(&s, &sl);
          if (sl >= 4) {
            std::uint32_t trie_bytes;
            std::memcpy(&trie_bytes, s, 4);
            if (4 + static_cast<std::size_t>(trie_bytes) <= sl) {
              trie_.resize(trie_bytes / 4);
              std::memcpy(trie_.data(), s + 4, trie_.size() * 4);
              pool_.assign(reinterpret_cast<const char*>(s) + 4 + trie_bytes,
                           sl - 4 - trie_bytes);
            }
          }
        } else if (f == 3 && w == 0) {
          add_dummy_prefix_ = in.Varint() != 0;
        } else if (f == 4 && w == 0) {
          remove_extra_ws_ = in.Varint() != 0;
        } else if (f == 5 && w == 0) {
          escape_ws_ = in.Varint() != 0;
        } else {
          in.SkipValue(w);
        }
        if (!in.ok) break;
      }
    } else {
      top.SkipValue(wire);
    }
    if (!top.ok) break;
  }
  if (!top.ok || spm_.empty()) {
    if (error != nullptr) *error = "cannot parse the sentencepiece model";
    return false;
  }
  for (std::size_t i = 0; i < spm_.size(); ++i)
    if (spm_[i].type == 1 || spm_[i].type == 4)  // normal o definida por el usuario
      spm_index_.emplace(spm_[i].text, static_cast<int>(i));
  return true;
}

std::unique_ptr<Tokenizer> Tokenizer::FromGguf(const GgufFile& gguf,
                                               std::string* error) {
  const std::string p = "seamless_m4t_v2.";
  auto tk = std::unique_ptr<Tokenizer>(new Tokenizer());
  const auto model = gguf.GetBytes(p + "tokenizer.text.spm_model");
  if (model.empty()) {
    if (error != nullptr) *error = "the GGUF has no tokenizer.text.spm_model";
    return nullptr;
  }
  if (!tk->Parse(model, error)) return nullptr;
  tk->pieces_ = gguf.GetStringArray(p + "tokenizer.text.tokens");
  if (tk->pieces_.size() < tk->spm_.size() + 1) {
    if (error != nullptr) *error = "token list is shorter than the spm model";
    return nullptr;
  }
  // Los ids finales son los de sentencepiece + 1 (convencion de fairseq).
  for (std::size_t i = 3; i < tk->spm_.size(); i += 997) {
    if (tk->pieces_[i + 1] != tk->spm_[i].text) {
      if (error != nullptr) *error = "token list does not match the spm model";
      return nullptr;
    }
  }
  const auto names = gguf.GetStringArray(p + "lang.text_decoder.names");
  const auto ids = gguf.GetIntArray(p + "lang.text_decoder.ids");
  for (std::size_t i = 0; i < names.size() && i < ids.size(); ++i) {
    tk->lang_ids_[names[i]] = static_cast<int>(ids[i]);
    tk->first_lang_id_ = std::min(tk->first_lang_id_, static_cast<int>(ids[i]));
  }
  return tk;
}

int Tokenizer::TextLangId(const std::string& lang) const {
  auto it = lang_ids_.find(lang);
  return it == lang_ids_.end() ? -1 : it->second;
}

std::string Tokenizer::Normalize(const std::string& text) const {
  const auto* in = reinterpret_cast<const std::uint8_t*>(text.data());
  const std::size_t n = text.size();
  // Normaliza un prefijo: devuelve la cadena resultante y los bytes consumidos.
  auto prefix = [&](std::size_t pos, std::string* out) -> std::size_t {
    std::size_t len = 0;
    std::uint32_t value = 0;
    if (LongestPrefix(trie_, in + pos, n - pos, &len, &value) && len > 0 &&
        value < pool_.size()) {
      out->assign(pool_.c_str() + value);  // cadena terminada en NUL
      return len;
    }
    const int cl = ValidUtf8Len(in + pos, n - pos);
    if (cl == 0) {
      *out = "\xEF\xBF\xBD";  // caracter de reemplazo
      return 1;
    }
    out->assign(reinterpret_cast<const char*>(in + pos), cl);
    return static_cast<std::size_t>(cl);
  };

  std::size_t pos = 0;
  std::string tmp;
  if (remove_extra_ws_) {  // ignora los espacios iniciales
    while (pos < n) {
      const std::size_t used = prefix(pos, &tmp);
      if (tmp != " ") break;
      pos += used;
    }
  }
  if (pos >= n) return "";
  std::string out;
  auto add_space = [&] { out += escape_ws_ ? kSpace : " "; };
  if (add_dummy_prefix_) add_space();
  bool prev_space = remove_extra_ws_;
  while (pos < n) {
    const std::size_t used = prefix(pos, &tmp);
    std::size_t i = 0;
    while (i < tmp.size()) {
      const int cl = std::max(1, Utf8Len(static_cast<std::uint8_t>(tmp[i])));
      const std::size_t take = std::min<std::size_t>(cl, tmp.size() - i);
      if (tmp[i] == ' ') {
        if (!(prev_space && remove_extra_ws_)) add_space();
        prev_space = true;
      } else {
        out.append(tmp, i, take);
        prev_space = false;
      }
      i += take;
    }
    pos += used;
  }
  if (remove_extra_ws_) {  // espacios finales
    const std::string ws = escape_ws_ ? std::string(kSpace) : " ";
    while (out.size() >= ws.size() &&
           out.compare(out.size() - ws.size(), ws.size(), ws) == 0)
      out.resize(out.size() - ws.size());
  }
  return out;
}

std::vector<int> Tokenizer::Encode(const std::string& text) const {
  const std::string norm = Normalize(text);
  struct Sym {
    std::size_t begin = 0, len = 0;
    int prev = -1, next = -1;
  };
  std::vector<Sym> syms;
  for (std::size_t i = 0; i < norm.size();) {
    const int cl = std::max(1, Utf8Len(static_cast<std::uint8_t>(norm[i])));
    const std::size_t take = std::min<std::size_t>(cl, norm.size() - i);
    Sym s;
    s.begin = i;
    s.len = take;
    s.prev = static_cast<int>(syms.size()) - 1;
    s.next = static_cast<int>(syms.size()) + 1;
    syms.push_back(s);
    i += take;
  }
  if (syms.empty()) return {};
  syms.back().next = -1;

  struct Cand {
    int left, right;
    float score;
    std::size_t size;
  };
  struct Less {  // mayor puntuacion primero; a igualdad, el mas a la izquierda
    bool operator()(const Cand& a, const Cand& b) const {
      return a.score < b.score || (a.score == b.score && a.left > b.left);
    }
  };
  std::priority_queue<Cand, std::vector<Cand>, Less> agenda;
  auto try_pair = [&](int l, int r) {
    if (l < 0 || r < 0) return;
    const std::string piece =
        norm.substr(syms[l].begin, syms[l].len + syms[r].len);
    auto it = spm_index_.find(piece);
    if (it == spm_index_.end()) return;
    agenda.push({l, r, spm_[it->second].score, piece.size()});
  };
  for (std::size_t i = 1; i < syms.size(); ++i)
    try_pair(static_cast<int>(i) - 1, static_cast<int>(i));
  while (!agenda.empty()) {
    const Cand c = agenda.top();
    agenda.pop();
    Sym& L = syms[c.left];
    Sym& R = syms[c.right];
    if (L.len == 0 || R.len == 0 || L.len + R.len != c.size) continue;  // obsoleto
    L.len += R.len;
    R.len = 0;
    L.next = R.next;
    if (R.next >= 0) syms[R.next].prev = c.left;
    try_pair(L.prev, c.left);
    try_pair(c.left, L.next);
  }
  std::vector<int> ids;
  for (int i = 0; i >= 0; i = syms[i].next) {
    if (syms[i].len == 0) continue;
    auto it = spm_index_.find(norm.substr(syms[i].begin, syms[i].len));
    const int id = it == spm_index_.end() ? kUnk : it->second + 1;
    // Los caracteres desconocidos consecutivos forman un solo <unk>.
    if (id == kUnk && !ids.empty() && ids.back() == kUnk) continue;
    ids.push_back(id);
  }
  return ids;
}

std::string Tokenizer::Decode(const std::vector<int>& ids) const {
  std::string out;
  for (int id : ids) {
    if (id < 4 || id >= first_lang_id_ || id >= static_cast<int>(pieces_.size()))
      continue;
    out += pieces_[id];
  }
  // "▁" -> espacio y se quita el espacio inicial del prefijo ficticio.
  std::string text;
  const std::string ws = kSpace;
  for (std::size_t i = 0; i < out.size();) {
    if (out.compare(i, ws.size(), ws) == 0) {
      text += ' ';
      i += ws.size();
    } else {
      text += out[i++];
    }
  }
  if (!text.empty() && text[0] == ' ') text.erase(0, 1);
  return text;
}

}  // namespace seamless
