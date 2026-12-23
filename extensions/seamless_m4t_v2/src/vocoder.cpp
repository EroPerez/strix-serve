#pragma GCC optimize("O3")
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "gpu.hpp"
#include "kernels.hpp"
#include "t2u.hpp"
#include "transformer.hpp"

namespace seamless {

namespace {

constexpr int kRates[5] = {5, 4, 4, 2, 2};
constexpr int kUpKernels[5] = {11, 8, 8, 4, 4};
constexpr int kResKernels[3] = {3, 7, 11};
constexpr int kResDilations[3] = {1, 3, 5};

struct UpLayer {
  Linear w;  // [cout * K, cin]
  std::vector<float> bias;
  int cin = 0, cout = 0, K = 0, stride = 0;
};
struct ResBlock {
  Linear c1[3], c2[3];
  int channels = 0, K = 0;
};

void LeakyRelu(float* x, std::int64_t n, float slope) {
  ParallelFor(n / 8192 + 1, [&](std::int64_t b, std::int64_t e) {
    const std::int64_t lo = b * 8192, hi = std::min(n, e * 8192);
    for (std::int64_t i = lo; i < hi; ++i) x[i] = x[i] > 0.0f ? x[i] : x[i] * slope;
  });
}

}  // namespace

struct Vocoder::Impl {
  VocoderConfig cfg;
  VariancePredictor dur;
  std::vector<float> unit_emb, spkr_emb, lang_emb;
  Linear conv_pre, conv_post;
  UpLayer up[5];
  std::vector<ResBlock> res;  // 15
  std::size_t params = 0;
};

Vocoder::Vocoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Vocoder::~Vocoder() = default;
std::size_t Vocoder::parameter_count() const { return impl_->params; }

std::unique_ptr<Vocoder> Vocoder::Load(const GgufFile& g, const VocoderConfig& cfg,
                                       std::string* error) {
  auto m = std::make_unique<Impl>();
  m->cfg = cfg;
  WeightLoader ld(g, error);
  LoadVariancePredictor(ld, "vocoder.dur_predictor", cfg.unit_dim, cfg.unit_dim,
                        cfg.var_kernel, &m->dur);
  ld.Fetch("vocoder.unit_embedding.weight",
           static_cast<std::size_t>(cfg.unit_vocab) * cfg.unit_dim, &m->unit_emb);
  ld.Fetch("vocoder.speaker_embedding.weight",
           static_cast<std::size_t>(cfg.num_spkrs) * cfg.spkr_dim, &m->spkr_emb);
  ld.Fetch("vocoder.language_embedding.weight",
           static_cast<std::size_t>(cfg.num_langs) * cfg.lang_dim, &m->lang_emb);
  const int in_dim = cfg.unit_dim + cfg.lang_dim + cfg.spkr_dim;
  ld.Lin("vocoder.hifi_gan.conv_pre", cfg.initial_channel, in_dim * 7, true,
         &m->conv_pre);
  int ch = cfg.initial_channel;
  for (int i = 0; i < 5; ++i) {
    UpLayer& u = m->up[i];
    u.cin = ch;
    u.cout = ch / 2;
    u.K = kUpKernels[i];
    u.stride = kRates[i];
    // Peso torch [cin, cout, K] -> Linear [cout * K, cin].
    std::vector<float> raw;
    const std::string p = "vocoder.hifi_gan.upsampler." + std::to_string(i);
    ld.Fetch(p + ".weight", static_cast<std::size_t>(u.cin) * u.cout * u.K, &raw);
    ld.Fetch(p + ".bias", u.cout, &u.bias);
    if (ld.ok()) {
      u.w.out = u.cout * u.K;
      u.w.in = u.cin;
      u.w.w.assign(static_cast<std::size_t>(u.w.out) * u.w.in, 0.0f);
      for (int ci = 0; ci < u.cin; ++ci)
        for (int co = 0; co < u.cout; ++co)
          for (int k = 0; k < u.K; ++k)
            u.w.w[(static_cast<std::size_t>(co) * u.K + k) * u.cin + ci] =
                raw[(static_cast<std::size_t>(ci) * u.cout + co) * u.K + k];
    }
    ch /= 2;
  }
  m->res.resize(15);
  for (int i = 0; i < 5 && ld.ok(); ++i) {
    const int channels = cfg.initial_channel >> (i + 1);
    for (int j = 0; j < 3; ++j) {
      ResBlock& r = m->res[i * 3 + j];
      r.channels = channels;
      r.K = kResKernels[j];
      const std::string p = "vocoder.hifi_gan.resblocks." + std::to_string(i * 3 + j);
      for (int d = 0; d < 3; ++d) {
        ld.Lin(p + ".convs1." + std::to_string(d), channels, channels * r.K, true, &r.c1[d]);
        ld.Lin(p + ".convs2." + std::to_string(d), channels, channels * r.K, true, &r.c2[d]);
      }
    }
  }
  ld.Lin("vocoder.hifi_gan.conv_post", 1, (cfg.initial_channel >> 5) * 7, true,
         &m->conv_post);
  if (!ld.ok()) return nullptr;
  m->params = ld.params();
  return std::unique_ptr<Vocoder>(new Vocoder(std::move(m)));
}

bool Vocoder::Synthesize(const std::vector<int>& units, int pad, int lang_index,
                         int speaker, std::vector<float>* wav,
                         std::size_t* trimmed, std::string* error) const {
  const Impl& m = *impl_;
  const VocoderConfig& c = m.cfg;
  const int N = static_cast<int>(units.size());
  if (N == 0) {
    if (error != nullptr) *error = "no units to synthesize";
    return false;
  }
  if (lang_index < 0 || lang_index >= c.num_langs || speaker < 0 ||
      speaker >= c.num_spkrs) {
    if (error != nullptr) *error = "language or speaker out of range for the vocoder";
    return false;
  }
  for (int u : units)
    if (u < 0 || u >= c.unit_vocab) {
      if (error != nullptr) *error = "unit id out of range";
      return false;
    }
  // Embeddings de unidad y duraciones.
  Buf emb(N, c.unit_dim);
  for (int i = 0; i < N; ++i)
    std::memcpy(emb.get() + static_cast<std::size_t>(i) * c.unit_dim,
                m.unit_emb.data() + static_cast<std::size_t>(units[i]) * c.unit_dim,
                c.unit_dim * sizeof(float));
  std::vector<int> dur;
  PredictDurations(m.dur, emb.get(), N, &dur);
  int T = 0;
  for (int d : dur) T += d;
  const int in_dim = c.lang_dim + c.unit_dim + c.spkr_dim;
  std::vector<float> x0(static_cast<std::size_t>(Pad4(T)) * in_dim, 0.0f);
  {
    int row = 0;
    for (int i = 0; i < N; ++i)
      for (int k = 0; k < dur[i]; ++k, ++row) {
        float* r = x0.data() + static_cast<std::size_t>(row) * in_dim;
        std::memcpy(r, m.lang_emb.data() + static_cast<std::size_t>(lang_index) * c.lang_dim,
                    c.lang_dim * sizeof(float));
        std::memcpy(r + c.lang_dim, emb.get() + static_cast<std::size_t>(i) * c.unit_dim,
                    c.unit_dim * sizeof(float));
        std::memcpy(r + c.lang_dim + c.unit_dim,
                    m.spkr_emb.data() + static_cast<std::size_t>(speaker) * c.spkr_dim,
                    c.spkr_dim * sizeof(float));
      }
  }
  std::vector<float> out;
  int wl = 0;
  bool done = false;
  if (!(std::getenv("SEAMLESS_M4T_GPU_VOCODER") && std::getenv("SEAMLESS_M4T_GPU_VOCODER")[0] == '0') &&
      gpu::Enabled()) {
    gpu::VocoderRef ref;
    auto conv = [](const Linear& l, int cin, int K) {
      return gpu::ConvRef{l.Host(), l.b.data(), l.out, cin, K};
    };
    ref.pre = conv(m.conv_pre, in_dim, 7);
    ref.post = conv(m.conv_post, m.up[4].cout, 7);
    for (int s = 0; s < 5; ++s)
      ref.up[s] = {m.up[s].w.Host(), m.up[s].bias.data(), m.up[s].cin, m.up[s].cout, m.up[s].K,
                   m.up[s].stride};
    for (int i = 0; i < 15; ++i) {
      ref.res[i].channels = m.res[i].channels;
      ref.res[i].K = m.res[i].K;
      for (int d = 0; d < 3; ++d) {
        ref.res[i].c1[d] = conv(m.res[i].c1[d], m.res[i].channels, m.res[i].K);
        ref.res[i].c2[d] = conv(m.res[i].c2[d], m.res[i].channels, m.res[i].K);
      }
    }
    ref.leaky = c.leaky;
    done = gpu::RunVocoder(ref, x0.data(), T, wav);
    if (done) wl = static_cast<int>(wav->size());
  }
  if (!done) {
  std::vector<float> x;
  int len = Conv1d(x0.data(), T, in_dim, m.conv_pre, 7, 1, 3, 1, &x);
  std::vector<float> up, acc, y, t1, t2;
  for (int s = 0; s < 5; ++s) {
    const UpLayer& u = m.up[s];
    LeakyRelu(x.data(), static_cast<std::int64_t>(len) * u.cin, c.leaky);
    const int olen = ConvTranspose1d(x.data(), len, u.cin, u.w, u.bias, u.cout,
                                     u.K, u.stride, (u.K - u.stride) / 2, &up);
    const std::int64_t n = static_cast<std::int64_t>(olen) * u.cout;
    acc.assign(static_cast<std::size_t>(Pad4(olen)) * u.cout, 0.0f);
    for (int j = 0; j < 3; ++j) {
      const ResBlock& r = m.res[s * 3 + j];
      y.assign(up.begin(), up.begin() + n);
      for (int d = 0; d < 3; ++d) {
        t1.assign(y.begin(), y.begin() + n);
        LeakyRelu(t1.data(), n, c.leaky);
        Conv1d(t1.data(), olen, r.channels, r.c1[d], r.K, 1,
               kResDilations[d] * (r.K - 1) / 2, kResDilations[d], &t2);
        LeakyRelu(t2.data(), n, c.leaky);
        Conv1d(t2.data(), olen, r.channels, r.c2[d], r.K, 1, (r.K - 1) / 2, 1, &t1);
        AddScaled(t1.data(), y.data(), olen, r.channels, 1.0f);
        std::copy(t1.begin(), t1.begin() + n, y.begin());
      }
      AddScaled(acc.data(), y.data(), olen, r.channels, 1.0f);
    }
    for (std::int64_t i = 0; i < n; ++i) acc[i] *= 1.0f / 3.0f;
    x.swap(acc);
    len = olen;
  }
  LeakyRelu(x.data(), static_cast<std::int64_t>(len) * m.up[4].cout, 0.01f);
  wl = Conv1d(x.data(), len, m.up[4].cout, m.conv_post, 7, 1, 3, 1, &out);
  wav->assign(static_cast<std::size_t>(wl), 0.0f);
  for (int i = 0; i < wl; ++i) (*wav)[i] = std::tanh(out[i]);
  }

  // Largo que conserva transformers: suma de duraciones hasta el indice
  // (#unidades distintas de relleno), con tope en N-1.
  int nonpad = 0;
  for (int u : units) nonpad += u != pad;
  const int idx = std::clamp(nonpad, 0, N - 1);
  long long cum = 0;
  for (int i = 0; i <= idx; ++i) cum += dur[i];
  long long l = cum;  // conv_pre conserva el largo
  for (int s = 0; s < 5; ++s)
    l = (l - 1) * kRates[s] - 2 * ((kUpKernels[s] - kRates[s]) / 2) + (kUpKernels[s] - 1) + 1;
  if (trimmed != nullptr)
    *trimmed = static_cast<std::size_t>(std::min<long long>(l, wl));
  return true;
}

}  // namespace seamless
