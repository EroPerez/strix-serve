#pragma GCC optimize("O3")
#include "speech_encoder.hpp"

#include "gpu.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <complex>
#include <cstring>
#include <thread>

namespace seamless {
namespace {

struct Ffn {
  Linear up, down;
};

struct AttnWeights {
  Linear q, k, v, o;
  std::vector<float> dist;  // [P, head] o vacio
};

struct ConformerLayer {
  LayerNorm ffn1_ln;
  Ffn ffn1;
  LayerNorm attn_ln;
  AttnWeights attn;
  LayerNorm conv_ln;
  Linear pw1;                 // [2H, H] sin bias
  std::vector<float> dw;      // [K, H] (transpuesto desde [H, 1, K])
  LayerNorm dw_ln;
  Linear pw2;                 // [H, H] sin bias
  LayerNorm ffn2_ln;
  Ffn ffn2;
  LayerNorm final_ln;
};

struct AdapterLayer {
  LayerNorm residual_ln;
  Linear residual_conv;       // [2H, H*K]
  LayerNorm attn_ln;
  Linear attn_conv;           // [2H, H*K]
  AttnWeights attn;
  LayerNorm ffn_ln;
  Ffn ffn;
};

}  // namespace

// ---------------------------------------------------------------------------
// Extraccion de caracteristicas fbank (estilo Kaldi, igual que transformers)
// ---------------------------------------------------------------------------
namespace {

double HzToMelKaldi(double f) { return 1127.0 * std::log(1.0 + f / 700.0); }

// [257][80]: filtros triangulares en escala mel, 20 Hz a 8 kHz.
const std::vector<double>& MelFilters() {
  static const std::vector<double> filters = [] {
    constexpr int bins = 257, mels = 80;
    const double mel_min = HzToMelKaldi(20.0), mel_max = HzToMelKaldi(8000.0);
    std::vector<double> centers(mels + 2);
    for (int i = 0; i < mels + 2; ++i)
      centers[i] = mel_min + (mel_max - mel_min) * i / (mels + 1);
    std::vector<double> f(static_cast<std::size_t>(bins) * mels);
    const double bin_width = 16000.0 / ((bins - 1) * 2);
    for (int i = 0; i < bins; ++i) {
      const double fft_mel = HzToMelKaldi(bin_width * i);
      for (int m = 0; m < mels; ++m) {
        const double down = (fft_mel - centers[m]) / (centers[m + 1] - centers[m]);
        const double up = (centers[m + 2] - fft_mel) / (centers[m + 2] - centers[m + 1]);
        f[static_cast<std::size_t>(i) * mels + m] = std::max(0.0, std::min(down, up));
      }
    }
    return f;
  }();
  return filters;
}

// Ventana de Povey: hanning simetrica de 400 puntos elevada a 0.85.
const std::vector<double>& PoveyWindow() {
  static const std::vector<double> window = [] {
    std::vector<double> w(400);
    for (int n = 0; n < 400; ++n)
      w[n] = std::pow(0.5 - 0.5 * std::cos(2.0 * M_PI * n / 399.0), 0.85);
    return w;
  }();
  return window;
}

// FFT radix-2 iterativa de 512 puntos, en el sitio.
void Fft512(std::complex<double>* a) {
  constexpr int N = 512;
  static const std::vector<std::complex<double>> twiddle = [] {
    std::vector<std::complex<double>> t(N / 2);
    for (int i = 0; i < N / 2; ++i)
      t[i] = std::polar(1.0, -2.0 * M_PI * i / N);
    return t;
  }();
  for (int i = 1, j = 0; i < N; ++i) {
    int bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (int len = 2; len <= N; len <<= 1) {
    const int step = N / len;
    for (int i = 0; i < N; i += len) {
      for (int k = 0; k < len / 2; ++k) {
        const std::complex<double> u = a[i + k];
        const std::complex<double> v = a[i + k + len / 2] * twiddle[k * step];
        a[i + k] = u + v;
        a[i + k + len / 2] = u - v;
      }
    }
  }
}

}  // namespace

bool ComputeFbank(const float* pcm16k, std::size_t samples,
                  std::vector<float>* features, int* frames,
                  std::string* error) {
  constexpr int kFrame = 400, kHop = 160, kBins = 257, kMels = 80;
  if (samples < static_cast<std::size_t>(kFrame)) {
    if (error != nullptr) *error = "audio shorter than 25 ms";
    return false;
  }
  const int n = static_cast<int>(1 + (samples - kFrame) / kHop);
  const auto& window = PoveyWindow();
  const auto& mel = MelFilters();
  std::vector<float> fbank(static_cast<std::size_t>(n) * kMels);

  ParallelFor(n, [&](std::int64_t b, std::int64_t e) {
    std::vector<std::complex<double>> buf(512);
    std::vector<double> power(kBins);
    double frame[kFrame];
    for (std::int64_t t = b; t < e; ++t) {
      // La forma de onda se escala a enteros de 16 bits como en Kaldi.
      for (int i = 0; i < kFrame; ++i)
        frame[i] = static_cast<double>(pcm16k[t * kHop + i] * 32768.0f);
      double mean = 0.0;
      for (int i = 0; i < kFrame; ++i) mean += frame[i];
      mean /= kFrame;
      for (int i = 0; i < kFrame; ++i) frame[i] -= mean;
      for (int i = kFrame - 1; i >= 1; --i) frame[i] -= 0.97 * frame[i - 1];
      frame[0] *= 1.0 - 0.97;
      for (int i = 0; i < 512; ++i)
        buf[i] = i < kFrame ? std::complex<double>(frame[i] * window[i], 0.0)
                            : std::complex<double>(0.0, 0.0);
      Fft512(buf.data());
      for (int i = 0; i < kBins; ++i) {
        // transformers guarda el espectro en complex64.
        const double re = static_cast<float>(buf[i].real());
        const double im = static_cast<float>(buf[i].imag());
        power[i] = re * re + im * im;
      }
      for (int m = 0; m < kMels; ++m) {
        double s = 0.0;
        for (int i = 0; i < kBins; ++i)
          s += mel[static_cast<std::size_t>(i) * kMels + m] * power[i];
        s = std::max(1.192092955078125e-07, s);
        fbank[static_cast<std::size_t>(t) * kMels + m] =
            static_cast<float>(std::log(s));
      }
    }
  });

  // Normalizacion por canal mel sobre todos los frames (varianza ddof=1).
  for (int m = 0; m < kMels; ++m) {
    double mean = 0.0;
    for (int t = 0; t < n; ++t) mean += fbank[static_cast<std::size_t>(t) * kMels + m];
    mean /= n;
    double var = 0.0;
    for (int t = 0; t < n; ++t) {
      const double d = fbank[static_cast<std::size_t>(t) * kMels + m] - mean;
      var += d * d;
    }
    var = n > 1 ? var / (n - 1) : 0.0;
    const double inv = 1.0 / std::sqrt(var + 1e-7);
    for (int t = 0; t < n; ++t) {
      float& v = fbank[static_cast<std::size_t>(t) * kMels + m];
      v = static_cast<float>((v - mean) * inv);
    }
  }

  // Apilado x2: un frame impar final se descarta (transformers lo enmascara).
  const int stacked = n / 2;
  if (stacked == 0) {
    if (error != nullptr) *error = "audio shorter than 45 ms";
    return false;
  }
  features->assign(fbank.begin(),
                   fbank.begin() + static_cast<std::size_t>(stacked) * 2 * kMels);
  *frames = stacked;
  return true;
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------
struct SpeechEncoder::Impl {
  EncoderConfig cfg;
  LayerNorm proj_ln;
  Linear proj;
  std::vector<ConformerLayer> layers;
  LayerNorm enc_ln;
  Ffn inter_ffn;
  std::vector<AdapterLayer> adapter;
  LayerNorm inner_ln;
  std::size_t params = 0;
};

SpeechEncoder::SpeechEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
SpeechEncoder::~SpeechEncoder() = default;
const EncoderConfig& SpeechEncoder::config() const { return impl_->cfg; }
std::size_t SpeechEncoder::parameter_count() const { return impl_->params; }

namespace {

struct Loader {
  const TensorSource& source;
  std::string* error;
  std::size_t params = 0;
  bool ok = true;

  bool Fetch(const std::string& name, std::size_t expect,
             std::vector<float>* dst) {
    if (!ok) return false;
    Tensor t;
    if (!source(name, &t, error)) return ok = false;
    if (t.data.size() != expect) {
      if (error != nullptr)
        *error = name + ": expected " + std::to_string(expect) +
                 " values, found " + std::to_string(t.data.size());
      return ok = false;
    }
    params += expect;
    *dst = std::move(t.data);
    return true;
  }
  void Ln(const std::string& p, int dim, LayerNorm* ln) {
    Fetch(p + ".weight", dim, &ln->gamma);
    Fetch(p + ".bias", dim, &ln->beta);
  }
  void Lin(const std::string& p, int out, int in, bool bias, Linear* l) {
    l->out = out;
    l->in = in;
    const std::size_t n = static_cast<std::size_t>(out) * in;
    Tensor t;
    t.allow_raw = UseLazyWeights();
    if (!ok) return;
    if (!source(p + ".weight", &t, error)) { ok = false; return; }
    if (t.h16 != nullptr) {
      if (t.raw_elements != n) { ok = false; if (error) *error = p + ".weight: unexpected size"; return; }
      l->h16 = t.h16;
      params += n;
    } else {
      if (t.data.size() != n) { ok = false; if (error) *error = p + ".weight: unexpected size"; return; }
      params += n;
      l->w = std::move(t.data);
    }
    if (bias) Fetch(p + ".bias", out, &l->b);
  }
  void FfnW(const std::string& p, int hidden, int inner, Ffn* f) {
    Lin(p + ".intermediate_dense", inner, hidden, true, &f->up);
    Lin(p + ".output_dense", hidden, inner, true, &f->down);
  }
  void Attn(const std::string& p, const EncoderConfig& c, bool positions,
            AttnWeights* a) {
    Lin(p + ".linear_q", c.hidden, c.hidden, true, &a->q);
    Lin(p + ".linear_k", c.hidden, c.hidden, true, &a->k);
    Lin(p + ".linear_v", c.hidden, c.hidden, true, &a->v);
    Lin(p + ".linear_out", c.hidden, c.hidden, true, &a->o);
    if (positions) {
      const int P = c.left_positions + c.right_positions + 1;
      Fetch(p + ".distance_embedding.weight",
            static_cast<std::size_t>(P) * (c.hidden / c.heads), &a->dist);
    }
  }
};

}  // namespace

std::unique_ptr<SpeechEncoder> SpeechEncoder::Load(const TensorSource& source,
                                                   const EncoderConfig& c,
                                                   std::string* error) {
  auto impl = std::make_unique<Impl>();
  impl->cfg = c;
  Loader ld{source, error};
  const std::string root = "speech_encoder.";
  ld.Ln(root + "feature_projection.layer_norm", c.feature_dim, &impl->proj_ln);
  ld.Lin(root + "feature_projection.projection", c.hidden, c.feature_dim, true,
         &impl->proj);

  impl->layers.resize(static_cast<std::size_t>(c.layers));
  for (int i = 0; i < c.layers && ld.ok; ++i) {
    auto& L = impl->layers[static_cast<std::size_t>(i)];
    const std::string p = root + "encoder.layers." + std::to_string(i) + ".";
    ld.Ln(p + "ffn1_layer_norm", c.hidden, &L.ffn1_ln);
    ld.FfnW(p + "ffn1", c.hidden, c.ffn, &L.ffn1);
    ld.Ln(p + "self_attn_layer_norm", c.hidden, &L.attn_ln);
    ld.Attn(p + "self_attn", c, true, &L.attn);
    ld.Ln(p + "conv_module.layer_norm", c.hidden, &L.conv_ln);
    ld.Lin(p + "conv_module.pointwise_conv1", 2 * c.hidden, c.hidden, false,
           &L.pw1);
    // depthwise_conv.weight llega como [H, 1, K]; se guarda como [K, H].
    std::vector<float> dw;
    ld.Fetch(p + "conv_module.depthwise_conv.weight",
             static_cast<std::size_t>(c.hidden) * c.conv_kernel, &dw);
    if (ld.ok) {
      L.dw.resize(dw.size());
      for (int ch = 0; ch < c.hidden; ++ch)
        for (int k = 0; k < c.conv_kernel; ++k)
          L.dw[static_cast<std::size_t>(k) * c.hidden + ch] =
              dw[static_cast<std::size_t>(ch) * c.conv_kernel + k];
    }
    ld.Ln(p + "conv_module.depthwise_layer_norm", c.hidden, &L.dw_ln);
    ld.Lin(p + "conv_module.pointwise_conv2", c.hidden, c.hidden, false,
           &L.pw2);
    ld.Ln(p + "ffn2_layer_norm", c.hidden, &L.ffn2_ln);
    ld.FfnW(p + "ffn2", c.hidden, c.ffn, &L.ffn2);
    ld.Ln(p + "final_layer_norm", c.hidden, &L.final_ln);
  }
  ld.Ln(root + "encoder.layer_norm", c.hidden, &impl->enc_ln);
  ld.FfnW(root + "intermediate_ffn", c.hidden, c.ffn, &impl->inter_ffn);

  impl->adapter.resize(static_cast<std::size_t>(c.adapter_layers));
  for (int i = 0; i < c.adapter_layers && ld.ok; ++i) {
    auto& A = impl->adapter[static_cast<std::size_t>(i)];
    const std::string p = root + "adapter.layers." + std::to_string(i) + ".";
    const int kin = c.hidden * c.adapter_kernel;
    ld.Ln(p + "residual_layer_norm", c.hidden, &A.residual_ln);
    ld.Lin(p + "residual_conv", 2 * c.hidden, kin, true, &A.residual_conv);
    ld.Ln(p + "self_attn_layer_norm", c.hidden, &A.attn_ln);
    ld.Lin(p + "self_attn_conv", 2 * c.hidden, kin, true, &A.attn_conv);
    ld.Attn(p + "self_attn", c, false, &A.attn);
    ld.Ln(p + "ffn_layer_norm", c.hidden, &A.ffn_ln);
    ld.FfnW(p + "ffn", c.hidden, c.ffn, &A.ffn);
  }
  ld.Ln(root + "inner_layer_norm", c.hidden, &impl->inner_ln);
  if (!ld.ok) return nullptr;
  impl->params = ld.params;
  return std::unique_ptr<SpeechEncoder>(new SpeechEncoder(std::move(impl)));
}

namespace {

void RunFfn(const Ffn& f, const float* x, int T, int hidden, int inner,
            bool relu, Buf* mid, float* y) {
  Forward(x, T, f.up, mid->get());
  if (relu)
    Relu(mid->get(), T, inner);
  else
    Silu(mid->get(), T, inner);
  Forward(mid->get(), T, f.down, y);
  (void)hidden;
}

}  // namespace

bool SpeechEncoder::Encode(const float* features, int T,
                           std::vector<float>* out, int* out_frames,
                           const DumpFn& dump, std::string* error) const {
  const EncoderConfig& c = impl_->cfg;
  const int H = c.hidden, hd = H / c.heads;
  if (T <= 0) {
    if (error != nullptr) *error = "no frames";
    return false;
  }
  if (dump) dump("fbank", features, T, c.feature_dim);

  // Encoder completo en la GPU (sin volcados intermedios).
  const char* gpu_enc = std::getenv("SEAMLESS_M4T_GPU_ENCODER");
  const bool force_gpu = gpu_enc != nullptr && gpu_enc[0] == 'f';  // "force": volcar solo "final"
  if ((!dump || force_gpu) && hd == 64 && gpu::Enabled() &&
      !(std::getenv("SEAMLESS_M4T_GPU_ENCODER") && std::getenv("SEAMLESS_M4T_GPU_ENCODER")[0] == '0')) {
    auto el = [](const Linear& l) {
      return gpu::EncLin{gpu::Weight{l.h16 != nullptr ? nullptr : l.w.data(), l.h16},
                         l.b.empty() ? nullptr : l.b.data(), l.out, l.in};
    };
    auto ef = [&](const Ffn& f) { return gpu::EncFfn{el(f.up), el(f.down)}; };
    auto ea = [&](const AttnWeights& a) {
      return gpu::EncAttn{el(a.q), el(a.k), el(a.v), el(a.o),
                          a.dist.empty() ? nullptr : a.dist.data()};
    };
    gpu::SpeechEncRef ref;
    ref.hidden = H; ref.heads = c.heads; ref.ffn = c.ffn; ref.conv_kernel = c.conv_kernel;
    ref.left = c.left_positions; ref.right = c.right_positions;
    ref.adapter_kernel = c.adapter_kernel; ref.adapter_stride = c.adapter_stride;
    ref.feature_dim = c.feature_dim;
    ref.proj_g = impl_->proj_ln.gamma.data(); ref.proj_b = impl_->proj_ln.beta.data();
    ref.proj = el(impl_->proj);
    for (const ConformerLayer& L : impl_->layers)
      ref.layers.push_back({L.ffn1_ln.gamma.data(), L.ffn1_ln.beta.data(), ef(L.ffn1),
                            L.attn_ln.gamma.data(), L.attn_ln.beta.data(), ea(L.attn),
                            L.conv_ln.gamma.data(), L.conv_ln.beta.data(), el(L.pw1), L.dw.data(),
                            L.dw_ln.gamma.data(), L.dw_ln.beta.data(), el(L.pw2),
                            L.ffn2_ln.gamma.data(), L.ffn2_ln.beta.data(), ef(L.ffn2),
                            L.final_ln.gamma.data(), L.final_ln.beta.data()});
    ref.enc_g = impl_->enc_ln.gamma.data(); ref.enc_b = impl_->enc_ln.beta.data();
    ref.inter = ef(impl_->inter_ffn);
    for (const AdapterLayer& A : impl_->adapter)
      ref.adapter.push_back({A.residual_ln.gamma.data(), A.residual_ln.beta.data(),
                             el(A.residual_conv), A.attn_ln.gamma.data(), A.attn_ln.beta.data(),
                             el(A.attn_conv), ea(A.attn), A.ffn_ln.gamma.data(),
                             A.ffn_ln.beta.data(), ef(A.ffn)});
    ref.inner_g = impl_->inner_ln.gamma.data(); ref.inner_b = impl_->inner_ln.beta.data();
    if (gpu::RunSpeechEncoder(ref, features, T, out, out_frames)) {
      if (dump) dump("final", out->data(), *out_frames, H);
      return true;
    }
  }

  // Proyeccion de entrada: LayerNorm(160) -> Linear(160 -> 1024).
  Buf feat(T, c.feature_dim), normed(T, c.feature_dim);
  std::memcpy(feat.get(), features,
              static_cast<std::size_t>(T) * c.feature_dim * sizeof(float));
  ApplyLayerNorm(feat.get(), T, c.feature_dim, impl_->proj_ln, normed.get());
  Buf h(T, H);
  Forward(normed.get(), T, impl_->proj, h.get());
  if (dump) dump("proj", h.get(), T, H);

  Buf tmp(T, H), tmp2(T, H), q(T, H), k(T, H), v(T, H), ctx(T, H);
  Buf mid(T, c.ffn), glu_in(T, 2 * H), glu_out(T, H);

  for (int li = 0; li < c.layers; ++li) {
    const ConformerLayer& L = impl_->layers[static_cast<std::size_t>(li)];
    // 1. Feed-forward 1 (media residual)
    ApplyLayerNorm(h.get(), T, H, L.ffn1_ln, tmp.get());
    RunFfn(L.ffn1, tmp.get(), T, H, c.ffn, false, &mid, tmp2.get());
    AddScaled(h.get(), tmp2.get(), T, H, 0.5f);
    // 2. Auto-atencion con sesgo de posicion relativa
    ApplyLayerNorm(h.get(), T, H, L.attn_ln, tmp.get());
    Forward(tmp.get(), T, L.attn.q, q.get());
    Forward(tmp.get(), T, L.attn.k, k.get());
    Forward(tmp.get(), T, L.attn.v, v.get());
    Attention(q.get(), T, k.get(), v.get(), T, c.heads, hd, false, 0,
              L.attn.dist.data(), c.left_positions, c.right_positions, ctx.get());
    Forward(ctx.get(), T, L.attn.o, tmp2.get());
    AddScaled(h.get(), tmp2.get(), T, H, 1.0f);
    // 3. Modulo de convolucion (depthwise causal, kernel 31)
    ApplyLayerNorm(h.get(), T, H, L.conv_ln, tmp.get());
    Forward(tmp.get(), T, L.pw1, glu_in.get());
    Glu(glu_in.get(), T, H, glu_out.get());
    {
      Timed timed(&GlobalProfile().conv);
      const float* g = glu_out.get();
      float* d = tmp.get();
      ParallelFor(T, [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t t = b; t < e; ++t) {
          float* dr = d + t * H;
          for (int ch = 0; ch < H; ++ch) dr[ch] = 0.0f;
          for (int kk = 0; kk < c.conv_kernel; ++kk) {
            const std::int64_t src = t + kk - (c.conv_kernel - 1);
            if (src < 0) continue;
            const float* gr = g + src * H;
            const float* wk = L.dw.data() + static_cast<std::size_t>(kk) * H;
            for (int ch = 0; ch < H; ++ch) dr[ch] += wk[ch] * gr[ch];
          }
        }
      });
    }
    ApplyLayerNorm(tmp.get(), T, H, L.dw_ln, tmp2.get());
    Silu(tmp2.get(), T, H);
    Forward(tmp2.get(), T, L.pw2, tmp.get());
    AddScaled(h.get(), tmp.get(), T, H, 1.0f);
    // 4. Feed-forward 2 (media residual) + LayerNorm final
    ApplyLayerNorm(h.get(), T, H, L.ffn2_ln, tmp.get());
    RunFfn(L.ffn2, tmp.get(), T, H, c.ffn, false, &mid, tmp2.get());
    AddScaled(h.get(), tmp2.get(), T, H, 0.5f);
    ApplyLayerNorm(h.get(), T, H, L.final_ln, tmp.get());
    std::memcpy(h.get(), tmp.get(),
                static_cast<std::size_t>(T) * H * sizeof(float));
    if (dump) {
      char name[32];
      std::snprintf(name, sizeof name, "layer%02d", li);
      dump(name, h.get(), T, H);
    }
  }

  ApplyLayerNorm(h.get(), T, H, impl_->enc_ln, tmp.get());
  std::memcpy(h.get(), tmp.get(),
              static_cast<std::size_t>(T) * H * sizeof(float));
  if (dump) dump("enc_norm", h.get(), T, H);

  // FFN intermedio (ReLU): h = h + 0.5 * ffn(h), sin LayerNorm previa.
  RunFfn(impl_->inter_ffn, h.get(), T, H, c.ffn, true, &mid, tmp2.get());
  AddScaled(h.get(), tmp2.get(), T, H, 0.5f);

  // Adaptador: reduce la longitud por el stride (8).
  int cur = T;
  for (const AdapterLayer& A : impl_->adapter) {
    const int K = c.adapter_kernel, S = c.adapter_stride, pad = S / 2;
    const int U = (cur + 2 * pad - K) / S + 1;
    const int kin = H * K;
    Buf cols(U, kin), conv_out(U, 2 * H), residual(U, H), hs(U, H);
    Buf n1(cur, H);
    auto Subsample = [&](const LayerNorm& ln, const Linear& conv, Buf* dst) {
      ApplyLayerNorm(h.get(), cur, H, ln, n1.get());
      // im2col: cols[u][c*K + k] = n1[u*S - pad + k][c] (cero fuera de rango)
      ParallelFor(U, [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t u = b; u < e; ++u) {
          float* cr = cols.get() + u * kin;
          for (int ch = 0; ch < H; ++ch)
            for (int kk = 0; kk < K; ++kk) {
              const std::int64_t p = u * S - pad + kk;
              cr[static_cast<std::size_t>(ch) * K + kk] =
                  (p >= 0 && p < cur) ? n1.get()[p * H + ch] : 0.0f;
            }
        }
      });
      Forward(cols.get(), U, conv, conv_out.get());
      Glu(conv_out.get(), U, H, dst->get());
    };
    Subsample(A.residual_ln, A.residual_conv, &residual);
    Subsample(A.attn_ln, A.attn_conv, &hs);

    Buf aq(U, H), ak(U, H), av(U, H), actx(U, H), at(U, H), amid(U, c.ffn),
        an(U, H), ay(U, H);
    Forward(hs.get(), U, A.attn.q, aq.get());
    Forward(hs.get(), U, A.attn.k, ak.get());
    Forward(hs.get(), U, A.attn.v, av.get());
    Attention(aq.get(), U, ak.get(), av.get(), U, c.heads, hd, false, 0,
              nullptr, 0, 0, actx.get());
    Forward(actx.get(), U, A.attn.o, at.get());
    // hs = atencion + residual
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(U) * H; ++i)
      hs.get()[i] = at.get()[i] + residual.get()[i];
    ApplyLayerNorm(hs.get(), U, H, A.ffn_ln, an.get());
    RunFfn(A.ffn, an.get(), U, H, c.ffn, true, &amid, ay.get());
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(U) * H; ++i)
      hs.get()[i] += ay.get()[i];
    h.v.assign(static_cast<std::size_t>(Pad4(U)) * H, 0.0f);
    std::memcpy(h.get(), hs.get(), static_cast<std::size_t>(U) * H * sizeof(float));
    cur = U;
  }
  if (dump) dump("adapter", h.get(), cur, H);

  Buf fin(cur, H);
  ApplyLayerNorm(h.get(), cur, H, impl_->inner_ln, fin.get());
  if (dump) dump("final", fin.get(), cur, H);
  out->assign(fin.get(), fin.get() + static_cast<std::size_t>(cur) * H);
  *out_frames = cur;
  if (std::getenv("SEAMLESS_M4T_PROFILE") != nullptr) {
    std::fprintf(stderr,
                 "[seamless profile] T=%d gemm %.0f ms, attention %.0f ms, "
                 "depthwise %.0f ms, layernorm %.0f ms\n",
                 T, GlobalProfile().gemm, GlobalProfile().attn, GlobalProfile().conv,
                 GlobalProfile().norm);
    GlobalProfile() = Profile{};
  }
  return true;
}

}  // namespace seamless
