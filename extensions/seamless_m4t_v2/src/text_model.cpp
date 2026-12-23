#pragma GCC optimize("O3")
#include "text_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "gpu.hpp"
#include "kernels.hpp"
#include "transformer.hpp"

namespace seamless {

struct TextModel::Impl {
  TextConfig cfg;
  Linear shared;  // [vocab, hidden]: embeddings y proyeccion de salida
  std::vector<EncLayer> enc;
  LayerNorm enc_ln;
  std::vector<DecLayer> dec;
  LayerNorm dec_ln;
  std::size_t params = 0;
};

namespace {

// Estado de una decodificacion: cache de autoatencion y K/V cruzados.
struct DecState {
  std::vector<std::vector<float>> sk, sv, ck, cv;
  int len = 0, S = 0, cap = 0;
};

void AddRows(float* dst, const float* src, int rows, int dim) {
  AddScaled(dst, src, rows, dim, 1.0f);
}

}  // namespace

TextModel::TextModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
TextModel::~TextModel() = default;
const TextConfig& TextModel::config() const { return impl_->cfg; }
std::size_t TextModel::parameter_count() const { return impl_->params; }

std::unique_ptr<TextModel> TextModel::Load(const GgufFile& gguf,
                                           const TextConfig& config,
                                           bool need_encoder,
                                           std::string* error) {
  auto impl = std::make_unique<Impl>();
  impl->cfg = config;
  const int H = config.hidden;
  WeightLoader ld(gguf, error);
  impl->shared.out = config.vocab;
  impl->shared.in = H;
  ld.Fetch("shared.weight", static_cast<std::size_t>(config.vocab) * H,
           &impl->shared.w);
  if (need_encoder) {
    impl->enc.resize(config.enc_layers);
    for (int i = 0; i < config.enc_layers && ld.ok(); ++i)
      LoadEncLayer(ld, "text_encoder.layers." + std::to_string(i), H,
                   config.ffn, &impl->enc[i]);
    ld.Ln("text_encoder.layer_norm", H, &impl->enc_ln);
  }
  impl->dec.resize(config.dec_layers);
  for (int i = 0; i < config.dec_layers && ld.ok(); ++i)
    LoadDecLayer(ld, "text_decoder.layers." + std::to_string(i), H, config.ffn,
                 &impl->dec[i]);
  ld.Ln("text_decoder.layer_norm", H, &impl->dec_ln);
  if (!ld.ok()) return nullptr;
  impl->params = ld.params();
  return std::unique_ptr<TextModel>(new TextModel(std::move(impl)));
}

bool TextModel::Encode(const std::vector<int>& ids, std::vector<float>* states,
                       std::string* error) const {
  const Impl& m = *impl_;
  const int N = static_cast<int>(ids.size());
  const int H = m.cfg.hidden;
  if (N == 0) {
    if (error != nullptr) *error = "empty input";
    return false;
  }
  Buf h(N, H);
  const float scale = std::sqrt(static_cast<float>(H));
  for (int r = 0; r < N; ++r) {
    if (ids[r] < 0 || ids[r] >= m.cfg.vocab) {
      if (error != nullptr) *error = "token id out of range";
      return false;
    }
    const float* e = m.shared.w.data() + static_cast<std::size_t>(ids[r]) * H;
    for (int c = 0; c < H; ++c) h.get()[static_cast<std::size_t>(r) * H + c] = e[c] * scale;
  }
  AddSinusoidal(h.get(), N, H, 1);
  RunEncoder(m.enc, m.enc_ln, h.get(), N, H, m.cfg.heads, m.cfg.ffn);
  states->assign(h.get(), h.get() + static_cast<std::size_t>(N) * H);
  return true;
}

namespace {

// Ejecuta N tokens nuevos por el decodificador, ampliando la cache. Devuelve
// los N estados finales (tras la LayerNorm) en `out` si no es nulo.
void RunDecoder(const TextModel::Impl& m, DecState& st, const int* tokens, int N,
                std::vector<float>* out) {
  const int H = m.cfg.hidden, heads = m.cfg.heads, hd = H / heads;
  const int ffn = m.cfg.ffn;
  Buf h(N, H), tmp(N, H), tmp2(N, H), q(N, H), ctx(N, H), mid(N, ffn);
  const float scale = std::sqrt(static_cast<float>(H));
  for (int r = 0; r < N; ++r) {
    const float* e = m.shared.w.data() + static_cast<std::size_t>(tokens[r]) * H;
    for (int c = 0; c < H; ++c) h.get()[static_cast<std::size_t>(r) * H + c] = e[c] * scale;
  }
  AddSinusoidal(h.get(), N, H, st.len + 1);
  for (std::size_t l = 0; l < m.dec.size(); ++l) {
    const DecLayer& L = m.dec[l];
    float* kc = st.sk[l].data() + static_cast<std::size_t>(st.len) * H;
    float* vc = st.sv[l].data() + static_cast<std::size_t>(st.len) * H;
    ApplyLayerNorm(h.get(), N, H, L.sa_ln, tmp.get());
    Forward(tmp.get(), N, L.sa.q, q.get());
    Forward(tmp.get(), N, L.sa.k, kc);
    Forward(tmp.get(), N, L.sa.v, vc);
    Attention(q.get(), N, st.sk[l].data(), st.sv[l].data(), st.len + N, heads,
              hd, true, st.len, nullptr, 0, 0, ctx.get());
    Forward(ctx.get(), N, L.sa.o, tmp2.get());
    AddRows(h.get(), tmp2.get(), N, H);

    ApplyLayerNorm(h.get(), N, H, L.ca_ln, tmp.get());
    Forward(tmp.get(), N, L.ca.q, q.get());
    Attention(q.get(), N, st.ck[l].data(), st.cv[l].data(), st.S, heads, hd,
              false, 0, nullptr, 0, 0, ctx.get());
    Forward(ctx.get(), N, L.ca.o, tmp2.get());
    AddRows(h.get(), tmp2.get(), N, H);

    ApplyLayerNorm(h.get(), N, H, L.ffn_ln, tmp.get());
    Forward(tmp.get(), N, L.fc1, mid.get());
    Relu(mid.get(), N, ffn);
    Forward(mid.get(), N, L.fc2, tmp2.get());
    AddRows(h.get(), tmp2.get(), N, H);
  }
  st.len += N;
  if (out != nullptr) {
    out->assign(static_cast<std::size_t>(N) * H, 0.0f);
    ApplyLayerNorm(h.get(), N, H, m.dec_ln, out->data());
  }
}

// Reserva las caches y calcula K/V de la atencion cruzada.
void InitState(const TextModel::Impl& m, DecState* st, const float* enc, int S,
               int capacity) {
  const int H = m.cfg.hidden;
  const std::size_t layers = m.dec.size();
  st->len = 0;
  st->S = S;
  st->cap = capacity;
  st->sk.assign(layers, {});
  st->sv.assign(layers, {});
  st->ck.assign(layers, {});
  st->cv.assign(layers, {});
  Buf e(S, H);
  std::memcpy(e.get(), enc, static_cast<std::size_t>(S) * H * sizeof(float));
  for (std::size_t l = 0; l < layers; ++l) {
    st->sk[l].assign(static_cast<std::size_t>(capacity + 4) * H, 0.0f);
    st->sv[l].assign(static_cast<std::size_t>(capacity + 4) * H, 0.0f);
    st->ck[l].assign(static_cast<std::size_t>(Pad4(S)) * H, 0.0f);
    st->cv[l].assign(static_cast<std::size_t>(Pad4(S)) * H, 0.0f);
    Forward(e.get(), S, m.dec[l].ca.k, st->ck[l].data());
    Forward(e.get(), S, m.dec[l].ca.v, st->cv[l].data());
  }
}

}  // namespace

bool TextModel::DecoderHidden(const std::vector<int>& tokens, const float* enc,
                              int S, std::vector<float>* hidden,
                              std::string* error) const {
  const Impl& m = *impl_;
  const int N = static_cast<int>(tokens.size());
  if (N == 0 || S <= 0) {
    if (error != nullptr) *error = "empty decoder input";
    return false;
  }
  DecState st;
  InitState(m, &st, enc, S, N);
  RunDecoder(m, st, tokens.data(), N, hidden);
  return true;
}

bool TextModel::Generate(const float* enc, int S, const std::vector<int>& prefix,
                         int max_new, std::vector<int>* out,
                         std::string* error) const {
  const Impl& m = *impl_;
  if (prefix.empty() || S <= 0) {
    if (error != nullptr) *error = "empty decoder prefix";
    return false;
  }
  const int H = m.cfg.hidden;
  const int N0 = static_cast<int>(prefix.size());
  DecState st;
  InitState(m, &st, enc, S, N0 + max_new);
  *out = prefix;
  // Decodificador residente en la GPU (si hay): cada paso es una sola cola de
  // kernels y solo vuelve el id del token.
  bool use_gpu = gpu::Enabled();
  if (const char* e = std::getenv("SEAMLESS_M4T_GPU_DECODER")) use_gpu = use_gpu && e[0] != '0';
  if (use_gpu) {
    std::vector<gpu::DecoderLayerRef> refs(m.dec.size());
    std::vector<const float*> cks, cvs;
    for (std::size_t l = 0; l < m.dec.size(); ++l) {
      const DecLayer& L = m.dec[l];
      refs[l] = {L.sa_ln.gamma.data(), L.sa_ln.beta.data(),
                 L.sa.q.w.data(), L.sa.q.b.data(), L.sa.k.w.data(), L.sa.k.b.data(),
                 L.sa.v.w.data(), L.sa.v.b.data(), L.sa.o.w.data(), L.sa.o.b.data(),
                 L.ca_ln.gamma.data(), L.ca_ln.beta.data(),
                 L.ca.q.w.data(), L.ca.q.b.data(), L.ca.o.w.data(), L.ca.o.b.data(),
                 L.ffn_ln.gamma.data(), L.ffn_ln.beta.data(),
                 L.fc1.w.data(), L.fc1.b.data(), L.fc2.w.data(), L.fc2.b.data()};
      cks.push_back(st.ck[l].data());
      cvs.push_back(st.cv[l].data());
    }
    gpu::DecoderRef ref;
    ref.layers = static_cast<int>(m.dec.size());
    ref.hidden = H;
    ref.heads = m.cfg.heads;
    ref.ffn = m.cfg.ffn;
    ref.vocab = m.cfg.vocab;
    ref.layer = refs.data();
    ref.embed = m.shared.w.data();
    ref.final_ln_g = m.dec_ln.gamma.data();
    ref.final_ln_b = m.dec_ln.beta.data();
    if (auto session = gpu::CreateDecodeSession(ref, S, N0 + max_new, cks, cvs)) {
      int next = 0;
      bool ok = true;
      for (int i = 0; i < N0 && ok; ++i)
        ok = session->Step(prefix[i], i, i == N0 - 1, &next);
      for (int step = 0; ok && step < max_new; ++step) {
        out->push_back(next);
        if (next == m.cfg.eos) return true;
        if (step + 1 < max_new) ok = session->Step(next, N0 + step, true, &next);
      }
      if (ok) return true;
      *out = prefix;  // fallo de HIP: se repite en la CPU
    }
  }
  std::vector<float> hidden, logits(static_cast<std::size_t>(m.cfg.vocab));
  RunDecoder(m, st, prefix.data(), N0, &hidden);
  for (int step = 0; step < max_new; ++step) {
    const float* last = hidden.data() + static_cast<std::size_t>(hidden.size() / H - 1) * H;
    Forward(last, 1, m.shared, logits.data());
    int best = 0;
    for (int i = 1; i < m.cfg.vocab; ++i)
      if (logits[i] > logits[best]) best = i;
    out->push_back(best);
    if (best == m.cfg.eos) break;
    if (step + 1 < max_new) RunDecoder(m, st, &best, 1, &hidden);
  }
  return true;
}

}  // namespace seamless
