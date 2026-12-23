#pragma GCC optimize("O3")
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "kernels.hpp"
#include "t2u.hpp"
#include "transformer.hpp"

namespace seamless {

namespace {

// ---- Unicode minimo (str.isalpha / isnumeric de Python para 1 caracter) ----
std::vector<std::uint32_t> Utf8Codepoints(const std::string& s) {
  std::vector<std::uint32_t> out;
  for (std::size_t i = 0; i < s.size();) {
    const std::uint8_t c = static_cast<std::uint8_t>(s[i]);
    int n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    std::uint32_t cp = n == 1 ? c : c & (0xFF >> (n + 1));
    for (int k = 1; k < n && i + k < s.size(); ++k)
      cp = (cp << 6) | (static_cast<std::uint8_t>(s[i + k]) & 0x3F);
    out.push_back(cp);
    i += n;
  }
  return out;
}

bool InRange(std::uint32_t c, std::uint32_t a, std::uint32_t b) { return c >= a && c <= b; }

bool IsAlphaCp(std::uint32_t c) {
  if (c < 0x80) return (c | 0x20) >= 'a' && (c | 0x20) <= 'z';
  if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
  if (InRange(c, 0xC0, 0x24F)) return c != 0xD7 && c != 0xF7;
  if (InRange(c, 0x250, 0x2C1)) return true;
  if (InRange(c, 0x370, 0x3FF))
    return !(c == 0x375 || c == 0x37E || c == 0x384 || c == 0x385 || c == 0x387 || c == 0x3F6);
  if (InRange(c, 0x400, 0x481) || InRange(c, 0x48A, 0x52F)) return true;
  if (InRange(c, 0x531, 0x556) || InRange(c, 0x561, 0x587)) return true;
  if (InRange(c, 0x5D0, 0x5EA)) return true;
  if (InRange(c, 0x620, 0x64A) || InRange(c, 0x671, 0x6D3)) return true;
  if (InRange(c, 0x904, 0x939) || InRange(c, 0x958, 0x961)) return true;      // devanagari
  if (InRange(c, 0x985, 0x9B9) || InRange(c, 0xA05, 0xA39) ||
      InRange(c, 0xA85, 0xAB9) || InRange(c, 0xB05, 0xB39) ||
      InRange(c, 0xB85, 0xBB9) || InRange(c, 0xC05, 0xC39) ||
      InRange(c, 0xC85, 0xCB9) || InRange(c, 0xD05, 0xD3A))                  // indicas
    return true;
  if (InRange(c, 0xE01, 0xE30) || InRange(c, 0xE81, 0xEB0)) return true;       // tai, lao
  if (InRange(c, 0x1000, 0x102A)) return true;                                // birmano
  if (InRange(c, 0x10A0, 0x10FF) || InRange(c, 0x1100, 0x11FF)) return true;
  if (InRange(c, 0x1E00, 0x1FFF)) return true;
  if (InRange(c, 0x3041, 0x3096) || InRange(c, 0x30A1, 0x30FA)) return true;  // kana
  if (InRange(c, 0x3400, 0x4DBF) || InRange(c, 0x4E00, 0x9FFF)) return true;  // CJK
  if (InRange(c, 0xAC00, 0xD7A3) || InRange(c, 0xF900, 0xFAFF)) return true;
  if (InRange(c, 0xFF21, 0xFF3A) || InRange(c, 0xFF41, 0xFF5A) ||
      InRange(c, 0xFF66, 0xFF9D))
    return true;
  if (InRange(c, 0x20000, 0x2FFFF)) return true;
  return false;
}

bool IsNumericCp(std::uint32_t c) {
  if (InRange(c, '0', '9')) return true;
  if (c == 0xB2 || c == 0xB3 || c == 0xB9 || InRange(c, 0xBC, 0xBE)) return true;
  if (InRange(c, 0x660, 0x669) || InRange(c, 0x6F0, 0x6F9)) return true;
  for (std::uint32_t base : {0x966u, 0x9E6u, 0xA66u, 0xAE6u, 0xB66u, 0xBE6u,
                             0xC66u, 0xCE6u, 0xD66u, 0xE50u, 0xED0u})
    if (InRange(c, base, base + 9)) return true;
  if (InRange(c, 0x2070, 0x2079) || InRange(c, 0x2080, 0x2089) ||
      InRange(c, 0x2150, 0x2189) || InRange(c, 0x2460, 0x249B) ||
      InRange(c, 0xFF10, 0xFF19) || c == 0x3007 || InRange(c, 0x3021, 0x3029))
    return true;
  return false;
}

// Equivalente a `_count_character_length_in_subword` (sin fusion de espacios
// con el subword previo).
std::vector<int> CharCounts(const std::vector<int>& ids,
                            const std::vector<std::string>& subwords) {
  const std::string space = "\xE2\x96\x81";
  const int n = static_cast<int>(ids.size());
  std::vector<std::size_t> len(n);
  std::vector<char> next_space(n, 0), is_punc(n, 0);
  for (int i = 0; i < n; ++i) len[i] = Utf8Codepoints(subwords[i]).size();
  for (int i = 0; i < n; ++i) {
    next_space[i] = i < n - 1 && len[i + 1] > 1 &&
                    subwords[i + 1].compare(0, space.size(), space) == 0;
    if (len[i] == 1 && subwords[i] != space) {
      const std::uint32_t cp = Utf8Codepoints(subwords[i])[0];
      is_punc[i] = !IsAlphaCp(cp) && !IsNumericCp(cp);
    }
  }
  std::vector<int> counts(n, 0);
  for (int i = 0; i < n; ++i) {
    if (ids[i] == 0) break;
    int c;
    if (ids[i] == 1) {
      c = 1;
    } else {
      c = static_cast<int>(len[i]);
      if (is_punc[i] && next_space[i]) c += 1;
      else if (i > 0 && is_punc[i - 1] && next_space[i - 1]) c -= 1;
    }
    counts[i] = c;
  }
  return counts;
}

struct T2uDecLayer {
  LayerNorm sa_ln;
  Mha sa;
  Linear conv1, conv2;
  LayerNorm conv_ln;
};

}  // namespace

struct UnitModel::Impl {
  UnitConfig cfg;
  std::vector<EncLayer> enc;
  LayerNorm enc_ln;
  Linear embed_char, embed_tokens;  // [char_vocab, H], [vocab, H] (cabeza LM)
  float alpha_char = 1.0f, alpha = 1.0f;
  VariancePredictor dur;
  std::vector<T2uDecLayer> dec;
  LayerNorm dec_ln;
  std::unordered_map<std::string, int> char_to_id;
  std::size_t params = 0;
};

UnitModel::UnitModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
UnitModel::~UnitModel() = default;
const UnitConfig& UnitModel::config() const { return impl_->cfg; }
std::size_t UnitModel::parameter_count() const { return impl_->params; }

std::unique_ptr<UnitModel> UnitModel::Load(const GgufFile& g,
                                           const UnitConfig& cfg,
                                           std::string* error) {
  auto m = std::make_unique<Impl>();
  m->cfg = cfg;
  const int H = cfg.hidden;
  WeightLoader ld(g, error);
  const std::string e = "t2u_model.model.encoder.", d = "t2u_model.model.decoder.";
  m->enc.resize(cfg.enc_layers);
  for (int i = 0; i < cfg.enc_layers && ld.ok(); ++i)
    LoadEncLayer(ld, e + "layers." + std::to_string(i), H, cfg.ffn, &m->enc[i]);
  ld.Ln(e + "layer_norm", H, &m->enc_ln);
  ld.Lin(d + "embed_char", cfg.char_vocab, H, false, &m->embed_char);
  ld.Lin(d + "embed_tokens", cfg.vocab, H, false, &m->embed_tokens);
  std::vector<float> a;
  if (ld.Fetch(d + "pos_emb_alpha_char", 1, &a)) m->alpha_char = a[0];
  if (ld.Fetch(d + "pos_emb_alpha", 1, &a)) m->alpha = a[0];
  LoadVariancePredictor(ld, d + "duration_predictor", H, cfg.var_hidden,
                        cfg.var_kernel, &m->dur);
  m->dec.resize(cfg.dec_layers);
  for (int i = 0; i < cfg.dec_layers && ld.ok(); ++i) {
    const std::string p = d + "layers." + std::to_string(i);
    T2uDecLayer& L = m->dec[i];
    ld.Ln(p + ".self_attn_layer_norm", H, &L.sa_ln);
    LoadMha(ld, p + ".self_attn", H, &L.sa);
    ld.Lin(p + ".conv1", H, H * 7, true, &L.conv1);
    ld.Lin(p + ".conv2", H, H * 7, true, &L.conv2);
    ld.Ln(p + ".conv_layer_norm", H, &L.conv_ln);
  }
  ld.Ln(d + "layer_norm", H, &m->dec_ln);
  if (!ld.ok()) return nullptr;
  const auto chars = g.GetStringArray("seamless_m4t_v2.tokenizer.char.tokens");
  const auto ids = g.GetIntArray("seamless_m4t_v2.tokenizer.char.ids");
  if (chars.empty() || chars.size() != ids.size()) {
    if (error != nullptr) *error = "the GGUF has no character vocabulary for T2U";
    return nullptr;
  }
  for (std::size_t i = 0; i < chars.size(); ++i)
    m->char_to_id[chars[i]] = static_cast<int>(ids[i]);
  m->params = ld.params();
  return std::unique_ptr<UnitModel>(new UnitModel(std::move(m)));
}

bool UnitModel::Generate(const std::vector<int>& seq, const float* dec_hidden,
                         const Tokenizer& tk, std::vector<int>* units,
                         std::string* error) const {
  const Impl& m = *impl_;
  const int H = m.cfg.hidden, heads = m.cfg.heads, hd = H / heads;
  const int L = static_cast<int>(seq.size());
  if (L < 3) {
    if (error != nullptr) *error = "text sequence too short for T2U";
    return false;
  }
  const int N = L - 1;  // posiciones del codificador (sin el eos final)

  // 1) codificador T2U sobre los estados del decodificador de texto
  Buf enc(N, H);
  std::memcpy(enc.get(), dec_hidden, static_cast<std::size_t>(N) * H * sizeof(float));
  bool enc_done = false;
  if (gpu::Enabled() && hd == 64 &&
      !(std::getenv("SEAMLESS_M4T_GPU_T2U") != nullptr && std::getenv("SEAMLESS_M4T_GPU_T2U")[0] == '0')) {
    auto E = [](const Linear& l) {
      return gpu::EncLin{l.AsGpu(), l.b.empty() ? nullptr : l.b.data(), l.out, l.in};
    };
    std::vector<gpu::T2uEncLayerRef> refs;
    for (const EncLayer& L : m.enc) {
      gpu::T2uEncLayerRef r;
      r.sa.q = E(L.sa.q); r.sa.k = E(L.sa.k); r.sa.v = E(L.sa.v); r.sa.o = E(L.sa.o);
      r.ffn.up = E(L.fc1); r.ffn.down = E(L.fc2);
      r.sa_g = L.sa_ln.gamma.data(); r.sa_b = L.sa_ln.beta.data();
      r.ffn_g = L.ffn_ln.gamma.data(); r.ffn_b = L.ffn_ln.beta.data();
      refs.push_back(r);
    }
    enc_done = gpu::RunT2uEncoder(refs, m.enc_ln.gamma.data(), m.enc_ln.beta.data(), H, heads,
                                  m.cfg.ffn, enc.get(), N);
  }
  if (!enc_done) RunEncoder(m.enc, m.enc_ln, enc.get(), N, H, heads, m.cfg.ffn);

  // 2) caracteres por subword y ids de caracter
  std::vector<int> sub_ids(seq.begin() + 2, seq.end() - 1);
  std::vector<std::string> subwords;
  for (int id : sub_ids) subwords.push_back(tk.Piece(id));
  std::vector<int> counts = CharCounts(sub_ids, subwords);
  counts.insert(counts.begin(), 0);
  counts.push_back(0);
  std::vector<int> char_ids;
  for (std::size_t i = 0; i < sub_ids.size(); ++i) {
    if (sub_ids[i] == 0) break;
    if (sub_ids[i] == 1) {
      char_ids.push_back(1);
      continue;
    }
    for (std::uint32_t cp : Utf8Codepoints(subwords[i])) {
      std::string ch;
      if (cp < 0x80) ch += static_cast<char>(cp);
      else if (cp < 0x800) { ch += static_cast<char>(0xC0 | (cp >> 6)); ch += static_cast<char>(0x80 | (cp & 0x3F)); }
      else if (cp < 0x10000) { ch += static_cast<char>(0xE0 | (cp >> 12)); ch += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); ch += static_cast<char>(0x80 | (cp & 0x3F)); }
      else { ch += static_cast<char>(0xF0 | (cp >> 18)); ch += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); ch += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); ch += static_cast<char>(0x80 | (cp & 0x3F)); }
      auto it = m.char_to_id.find(ch);
      char_ids.push_back(it == m.char_to_id.end() ? 1 : it->second);
    }
  }
  int C = 0;
  for (int c : counts) C += c;
  if (C <= 0) {
    if (error != nullptr) *error = "no characters to synthesize";
    return false;
  }
  char_ids.resize(static_cast<std::size_t>(C), m.cfg.pad);

  // 3) estados por caracter = codificador repetido + embedding + posiciones
  Buf ch(C, H);
  {
    int row = 0;
    for (int i = 0; i < N; ++i)
      for (int k = 0; k < counts[i]; ++k, ++row)
        std::memcpy(ch.get() + static_cast<std::size_t>(row) * H,
                    enc.get() + static_cast<std::size_t>(i) * H, H * sizeof(float));
  }
  const float scale = std::sqrt(static_cast<float>(H));
  std::vector<float> rowtmp(static_cast<std::size_t>(H));
  std::vector<float> pos(static_cast<std::size_t>(C) * H, 0.0f);
  AddSinusoidal(pos.data(), C, H, m.cfg.pad + 1);
  for (int r = 0; r < C; ++r) {
    const float* e = m.embed_char.Row(char_ids[r], rowtmp.data());
    float* x = ch.get() + static_cast<std::size_t>(r) * H;
    const float* p = pos.data() + static_cast<std::size_t>(r) * H;
    for (int c = 0; c < H; ++c) x[c] = e[c] * scale + m.alpha_char * p[c] + x[c];
  }

  // 4) duraciones y repeticion
  std::vector<int> dur;
  PredictDurations(m.dur, ch.get(), C, &dur);
  int T = 0;
  for (int d : dur) T += d;
  Buf h(T, H);
  {
    int row = 0;
    for (int i = 0; i < C; ++i)
      for (int k = 0; k < dur[i]; ++k, ++row)
        std::memcpy(h.get() + static_cast<std::size_t>(row) * H,
                    ch.get() + static_cast<std::size_t>(i) * H, H * sizeof(float));
  }
  std::vector<float>().swap(pos);
  pos.assign(static_cast<std::size_t>(T) * H, 0.0f);
  AddSinusoidal(pos.data(), T, H, m.cfg.pad + 1);
  AddScaled(h.get(), pos.data(), T, H, m.alpha);

  // 5) capas del decodificador (post-LN, bidireccional, conv en vez de FFN)
  if (gpu::Enabled() && hd == 64 && !(std::getenv("SEAMLESS_M4T_GPU_T2U") != nullptr && std::getenv("SEAMLESS_M4T_GPU_T2U")[0] == '0')) {
    auto E = [](const Linear& l) {
      return gpu::EncLin{l.AsGpu(), l.b.empty() ? nullptr : l.b.data(), l.out, l.in};
    };
    gpu::T2uRef ref;
    ref.hidden = H; ref.heads = heads; ref.vocab = m.cfg.vocab;
    ref.ln_g = m.dec_ln.gamma.data(); ref.ln_b = m.dec_ln.beta.data();
    ref.lm = gpu::EncLin{m.embed_tokens.AsGpu(), nullptr, m.embed_tokens.out, m.embed_tokens.in};
    for (const T2uDecLayer& Ly : m.dec) {
      gpu::T2uLayerRef lr;
      lr.sa.q = E(Ly.sa.q); lr.sa.k = E(Ly.sa.k); lr.sa.v = E(Ly.sa.v); lr.sa.o = E(Ly.sa.o);
      lr.sa_g = Ly.sa_ln.gamma.data(); lr.sa_b = Ly.sa_ln.beta.data();
      lr.conv1 = E(Ly.conv1); lr.conv2 = E(Ly.conv2);
      lr.cn_g = Ly.conv_ln.gamma.data(); lr.cn_b = Ly.conv_ln.beta.data();
      ref.layers.push_back(lr);
    }
    if (gpu::RunT2uDecoder(ref, h.get(), T, units)) {
      return true;
    }
  }
  Buf q(T, H), k(T, H), v(T, H), ctx(T, H), tmp(T, H);
  std::vector<float> a, b;
  for (const T2uDecLayer& Ly : m.dec) {
    Forward(h.get(), T, Ly.sa.q, q.get());
    Forward(h.get(), T, Ly.sa.k, k.get());
    Forward(h.get(), T, Ly.sa.v, v.get());
    Attention(q.get(), T, k.get(), v.get(), T, heads, hd, false, 0, nullptr, 0, 0, ctx.get());
    Forward(ctx.get(), T, Ly.sa.o, tmp.get());
    AddScaled(tmp.get(), h.get(), T, H, 1.0f);
    ApplyLayerNorm(tmp.get(), T, H, Ly.sa_ln, h.get());
    Conv1d(h.get(), T, H, Ly.conv1, 7, 1, 3, 1, &a);
    Relu(a.data(), T, H);
    Conv1d(a.data(), T, H, Ly.conv2, 7, 1, 3, 1, &b);
    AddScaled(b.data(), h.get(), T, H, 1.0f);
    ApplyLayerNorm(b.data(), T, H, Ly.conv_ln, h.get());
  }
  ApplyLayerNorm(h.get(), T, H, m.dec_ln, tmp.get());

  // 6) logits de unidad y argmax
  std::vector<float> logits(static_cast<std::size_t>(Pad4(T)) * m.cfg.vocab, 0.0f);
  Forward(tmp.get(), T, m.embed_tokens, logits.data());
  units->assign(static_cast<std::size_t>(T), 0);
  ParallelFor(T, [&](std::int64_t lo, std::int64_t hi) {
    for (std::int64_t t = lo; t < hi; ++t) {
      const float* r = logits.data() + t * m.cfg.vocab;
      int best = 0;
      for (int i = 1; i < m.cfg.vocab; ++i)
        if (r[i] > r[best]) best = i;
      (*units)[t] = best;
    }
  });
  return true;
}

}  // namespace seamless
