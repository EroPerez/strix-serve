#pragma GCC optimize("O3")
#include "text_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
    ld.Lin("shared", config.vocab, H, false, &impl->shared);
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
  std::vector<float> rowtmp(static_cast<std::size_t>(H));
  const float scale = std::sqrt(static_cast<float>(H));
  for (int r = 0; r < N; ++r) {
    if (ids[r] < 0 || ids[r] >= m.cfg.vocab) {
      if (error != nullptr) *error = "token id out of range";
      return false;
    }
    const float* e = m.shared.Row(ids[r], rowtmp.data());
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
  std::vector<float> rowtmp(static_cast<std::size_t>(H));
  for (int r = 0; r < N; ++r) {
    const float* e = m.shared.Row(tokens[r], rowtmp.data());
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

namespace {

// Referencias de pesos para el decodificador residente de la GPU.
struct GpuRefs {
  std::vector<gpu::DecoderLayerRef> layers;
  std::vector<const float*> cks, cvs;
  gpu::DecoderRef ref;
};

void MakeGpuRefs(const TextModel::Impl& m, const DecState& st, GpuRefs* g) {
  g->layers.resize(m.dec.size());
  auto W = [](const Linear& x) { return x.AsGpu(); };
  for (std::size_t l = 0; l < m.dec.size(); ++l) {
    const DecLayer& L = m.dec[l];
    g->layers[l] = {L.sa_ln.gamma.data(), L.sa_ln.beta.data(),
                    W(L.sa.q), L.sa.q.b.data(), W(L.sa.k), L.sa.k.b.data(),
                    W(L.sa.v), L.sa.v.b.data(), W(L.sa.o), L.sa.o.b.data(),
                    L.ca_ln.gamma.data(), L.ca_ln.beta.data(),
                    W(L.ca.q), L.ca.q.b.data(), W(L.ca.o), L.ca.o.b.data(),
                    L.ffn_ln.gamma.data(), L.ffn_ln.beta.data(),
                    W(L.fc1), L.fc1.b.data(), W(L.fc2), L.fc2.b.data()};
    g->layers[l].ckw = W(L.ca.k); g->layers[l].ckb = L.ca.k.b.data();
    g->layers[l].cvw = W(L.ca.v); g->layers[l].cvb = L.ca.v.b.data();
    g->cks.push_back(st.ck[l].data());
    g->cvs.push_back(st.cv[l].data());
  }
  g->ref.layers = static_cast<int>(m.dec.size());
  g->ref.hidden = m.cfg.hidden;
  g->ref.heads = m.cfg.heads;
  g->ref.ffn = m.cfg.ffn;
  g->ref.vocab = m.cfg.vocab;
  g->ref.layer = g->layers.data();
  g->ref.embed = m.shared.AsGpu();
  g->ref.final_ln_g = m.dec_ln.gamma.data();
  g->ref.final_ln_b = m.dec_ln.beta.data();
}

// ---- Busqueda con haz -----------------------------------------------------
// Replica _beam_search de transformers 5.x (length_penalty = 1, early_stopping
// = False, sin muestreo): K = 2 * num_beams candidatas por paso.
// K mejores (log-prob, id) de un haz, ordenadas (empates: indice menor primero).
struct Top { std::vector<float> lp; std::vector<int> id; };

// log-softmax y K mayores de un vector de logits [vocab].
void HostTop(const float* lg, int vocab, int K, Top* out) {
  float mx = lg[0];
  for (int i = 1; i < vocab; ++i) mx = std::max(mx, lg[i]);
  double sum = 0.0;
  for (int i = 0; i < vocab; ++i) sum += std::exp(static_cast<double>(lg[i] - mx));
  const float lse = mx + static_cast<float>(std::log(sum));
  std::vector<std::pair<float, int>> top;
  top.reserve(static_cast<std::size_t>(K) + 1);
  float floor_v = -INFINITY;
  for (int i = 0; i < vocab; ++i) {
    const float v = lg[i];
    if (static_cast<int>(top.size()) == K && v <= floor_v) continue;
    auto it = top.end();
    while (it != top.begin() && (it - 1)->first < v) --it;
    top.insert(it, {v, i});
    if (static_cast<int>(top.size()) > K) top.pop_back();
    if (static_cast<int>(top.size()) == K) floor_v = top.back().first;
  }
  out->lp.resize(K); out->id.resize(K);
  for (int k = 0; k < K; ++k) { out->lp[k] = top[k].first - lse; out->id[k] = top[k].second; }
}

class BeamRunner {
public:
  virtual ~BeamRunner() = default;
  // Procesa el prefijo y deja en *top las K mejores (log-prob, id) del haz 0.
  virtual bool Start(const std::vector<int>& prefix, int K, Top* top) = 0;
  // Nuevo haz i = copia del haz `parent[i]` + token[i] en la posicion `pos`.
  // Rellena top[i] para los haces con active[i].
  virtual bool Advance(const std::vector<int>& parent, const std::vector<int>& token,
                       const std::vector<char>& active, int pos, int K,
                       std::vector<Top>* top) = 0;
};

class GpuBeams final : public BeamRunner {
public:
  GpuBeams(std::unique_ptr<gpu::BatchDecodeSession> s, int n) : s_(std::move(s)), n_(n) {}
  bool Start(const std::vector<int>& prefix, int K, Top* top) override {
    // Todos los haces procesan el prefijo igual (caches identicas); el haz 0 da el resultado.
    std::vector<int> tok(n_);
    for (std::size_t i = 0; i < prefix.size(); ++i) {
      std::fill(tok.begin(), tok.end(), prefix[i]);
      if (!s_->Step(tok.data(), nullptr, static_cast<int>(i), K, &lp_, &id_)) return false;
    }
    top->lp.assign(lp_.begin(), lp_.begin() + K);
    top->id.assign(id_.begin(), id_.begin() + K);
    return true;
  }
  bool Advance(const std::vector<int>& parent, const std::vector<int>& token,
               const std::vector<char>& active, int pos, int K, std::vector<Top>* top) override {
    std::vector<int> par(parent), tok(token);
    for (int i = 0; i < n_; ++i)
      if (!active[i]) { par[i] = 0; tok[i] = 0; }
    if (!s_->Step(tok.data(), par.data(), pos, K, &lp_, &id_)) return false;
    for (int i = 0; i < n_; ++i)
      if (active[i]) {
        (*top)[i].lp.assign(lp_.begin() + i * K, lp_.begin() + (i + 1) * K);
        (*top)[i].id.assign(id_.begin() + i * K, id_.begin() + (i + 1) * K);
      }
    return true;
  }
private:
  std::unique_ptr<gpu::BatchDecodeSession> s_;
  int n_;
  std::vector<float> lp_;
  std::vector<int> id_;
};

class CpuBeams final : public BeamRunner {
public:
  CpuBeams(const TextModel::Impl& m, const DecState& base, int n)
      : m_(m), cur_(n, base), nxt_(n, base) {}
  bool Start(const std::vector<int>& prefix, int K, Top* top) override {
    std::vector<float> hidden;
    RunDecoder(m_, cur_[0], prefix.data(), static_cast<int>(prefix.size()), &hidden);
    std::vector<float> lg(static_cast<std::size_t>(m_.cfg.vocab));
    Last(hidden, lg.data());
    HostTop(lg.data(), m_.cfg.vocab, K, top);
    return true;
  }
  bool Advance(const std::vector<int>& parent, const std::vector<int>& token,
               const std::vector<char>& active, int pos, int K, std::vector<Top>* top) override {
    (void)pos;
    std::vector<float> lg(static_cast<std::size_t>(m_.cfg.vocab));
    for (std::size_t i = 0; i < cur_.size(); ++i) {
      if (!active[i]) continue;
      nxt_[i] = cur_[parent[i]];
      std::vector<float> hidden;
      RunDecoder(m_, nxt_[i], &token[i], 1, &hidden);
      Last(hidden, lg.data());
      HostTop(lg.data(), m_.cfg.vocab, K, &(*top)[i]);
    }
    cur_.swap(nxt_);
    return true;
  }
private:
  bool Last(const std::vector<float>& hidden, float* logits) {
    const int H = m_.cfg.hidden;
    Forward(hidden.data() + static_cast<std::size_t>(hidden.size() / H - 1) * H, 1, m_.shared, logits);
    return true;
  }
  const TextModel::Impl& m_;
  std::vector<DecState> cur_, nxt_;
};

bool BeamSearch(BeamRunner& run, const std::vector<int>& prefix, int max_new, int n, int vocab,
                int eos, std::vector<int>* out) {
  const int P = static_cast<int>(prefix.size());
  const int max_length = P + max_new;
  const int K = 2 * n;  // beams_to_keep
  const float kNeg = -1.0e9f;
  struct Cand { float score; int beam, id; };
  std::vector<std::vector<int>> seq(n, prefix);
  std::vector<float> run_score(n, kNeg);
  run_score[0] = 0.0f;
  std::vector<std::vector<int>> fin_seq(n);
  std::vector<float> fin_score(n, kNeg);
  std::vector<char> fin_flag(n, 0);
  bool unsat = true;
  std::vector<Top> tops(n);
  if (!run.Start(prefix, K, &tops[0])) return false;
  std::vector<char> active(n, 0);
  active[0] = 1;
  int cur_len = P;
  for (;;) {
    // b-c. log-softmax, acumulado, top-K global (K mejores de cada haz bastan).
    std::vector<Cand> cand;
    for (int b = 0; b < n; ++b) {
      if (!active[b]) continue;
      for (int k = 0; k < K; ++k)
        cand.push_back({tops[b].lp[k] + run_score[b], b, tops[b].id[k]});
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& c) {
      if (a.score != c.score) return a.score > c.score;
      if (a.beam != c.beam) return a.beam < c.beam;
      return a.id < c.id;
    });
    cand.resize(K);
    // d. criterios de parada por candidata
    std::vector<char> hits(K);
    bool all_hit = true;
    for (int k = 0; k < K; ++k) {
      hits[k] = cand[k].id == eos || cur_len + 1 >= max_length;
      all_hit = all_hit && hits[k];
    }
    // e. siguientes haces en curso: top-n de (puntuacion + hits * -1e9)
    std::vector<std::pair<float, int>> run_pick;
    for (int k = 0; k < K; ++k) run_pick.emplace_back(cand[k].score + (hits[k] ? kNeg : 0.0f), k);
    std::stable_sort(run_pick.begin(), run_pick.end(),
                     [](const auto& a, const auto& c) { return a.first > c.first; });
    // f. terminadas
    std::vector<float> m_score;
    std::vector<std::vector<int>> m_seq;
    std::vector<char> m_flag;
    for (int i = 0; i < n; ++i) { m_score.push_back(fin_score[i]); m_seq.push_back(fin_seq[i]); m_flag.push_back(fin_flag[i]); }
    for (int k = 0; k < K; ++k) {
      const bool did_top = hits[k] && k < n;
      float s = cand[k].score / std::pow(static_cast<float>(cur_len + 1 - P), 1.0f);
      if (!unsat) s += kNeg;
      if (!did_top) s += kNeg;
      std::vector<int> sq = seq[cand[k].beam];
      sq.push_back(cand[k].id);
      m_score.push_back(s); m_seq.push_back(std::move(sq)); m_flag.push_back(did_top);
    }
    std::vector<int> order(m_score.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int c) { return m_score[a] > m_score[c]; });
    for (int i = 0; i < n; ++i) {
      fin_score[i] = m_score[order[i]];
      fin_seq[i] = m_seq[order[i]];
      fin_flag[i] = m_flag[order[i]];
    }
    // g. avanzar los haces
    std::vector<int> parent(n), token(n);
    std::vector<std::vector<int>> nseq(n);
    std::vector<float> nscore(n);
    for (int i = 0; i < n; ++i) {
      const int k = run_pick[i].second;
      parent[i] = cand[k].beam;
      token[i] = cand[k].id;
      nscore[i] = run_pick[i].first;
      nseq[i] = seq[parent[i]];
      nseq[i].push_back(token[i]);
      active[i] = nscore[i] > -5.0e8f;
    }
    seq.swap(nseq);
    run_score = nscore;
    cur_len += 1;
    // heuristica de parada temprana
    const float best_possible = run_score[0] / std::pow(static_cast<float>(cur_len - P), 1.0f);
    bool all_fin = true;
    float min_fin = fin_score[0];
    for (int i = 0; i < n; ++i) { all_fin = all_fin && fin_flag[i]; min_fin = std::min(min_fin, fin_score[i]); }
    bool any_better = false;
    for (int i = 0; i < n; ++i) any_better = any_better || best_possible > (fin_flag[i] ? min_fin : kNeg);
    unsat = unsat && any_better;
    (void)all_fin;
    if (std::getenv("SEAMLESS_M4T_BEAM_DEBUG")) {
      std::fprintf(stderr, "[beam] len %d unsat %d all_hit %d best_possible %.4f run0 %.4f fin:", cur_len, unsat, all_hit, best_possible, run_score[0]);
      for (int i = 0; i < n; ++i) std::fprintf(stderr, " %.4f(%zu)", fin_score[i], fin_seq[i].size());
      std::fprintf(stderr, "\n");
    }
    if (!(unsat && !all_hit)) break;
    if (!run.Advance(parent, token, active, cur_len - 1, K, &tops)) return false;
  }
  *out = fin_seq[0];
  return true;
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
  if (gpu::Enabled()) {
    DecState empty;  // MakeGpuRefs solo necesita los punteros de las cruzadas (no se usan aqui)
    empty.ck.assign(m.dec.size(), {});
    empty.cv.assign(m.dec.size(), {});
    GpuRefs g;
    MakeGpuRefs(m, empty, &g);
    if (gpu::DecoderPrefill(g.ref, S, enc, tokens.data(), N, hidden)) return true;
  }
  DecState st;
  InitState(m, &st, enc, S, N);
  RunDecoder(m, st, tokens.data(), N, hidden);
  return true;
}

bool TextModel::Generate(const float* enc, int S, const std::vector<int>& prefix,
                         int max_new, std::vector<int>* out,
                         std::string* error, int num_beams) const {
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
  if (num_beams > 1) {
    std::unique_ptr<BeamRunner> run;
    bool use_gpu_b = gpu::Enabled();
    if (const char* e = std::getenv("SEAMLESS_M4T_GPU_DECODER")) use_gpu_b = use_gpu_b && e[0] != '0';
    if (use_gpu_b) {
      GpuRefs g;
      MakeGpuRefs(m, st, &g);
      auto sess = gpu::CreateBatchSession(g.ref, S, N0 + max_new, num_beams, g.cks, g.cvs);
      if (sess) run = std::make_unique<GpuBeams>(std::move(sess), num_beams);
    }
    if (!run) run = std::make_unique<CpuBeams>(m, st, num_beams);
    if (!BeamSearch(*run, prefix, max_new, num_beams, m.cfg.vocab, m.cfg.eos, out)) {
      if (error != nullptr) *error = "beam search failed";
      return false;
    }
    return true;
  }
  // Decodificador residente en la GPU (si hay): cada paso es una sola cola de
  // kernels y solo vuelve el id del token.
  bool use_gpu = gpu::Enabled();
  if (const char* e = std::getenv("SEAMLESS_M4T_GPU_DECODER")) use_gpu = use_gpu && e[0] != '0';
  if (use_gpu) {
    std::vector<gpu::DecoderLayerRef> refs(m.dec.size());
    std::vector<const float*> cks, cvs;
    for (std::size_t l = 0; l < m.dec.size(); ++l) {
      const DecLayer& L = m.dec[l];
      auto W = [](const Linear& x) { return x.AsGpu(); };
      refs[l] = {L.sa_ln.gamma.data(), L.sa_ln.beta.data(),
                 W(L.sa.q), L.sa.q.b.data(), W(L.sa.k), L.sa.k.b.data(),
                 W(L.sa.v), L.sa.v.b.data(), W(L.sa.o), L.sa.o.b.data(),
                 L.ca_ln.gamma.data(), L.ca_ln.beta.data(),
                 W(L.ca.q), L.ca.q.b.data(), W(L.ca.o), L.ca.o.b.data(),
                 L.ffn_ln.gamma.data(), L.ffn_ln.beta.data(),
                 W(L.fc1), L.fc1.b.data(), W(L.fc2), L.fc2.b.data()};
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
    ref.embed = m.shared.AsGpu();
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
