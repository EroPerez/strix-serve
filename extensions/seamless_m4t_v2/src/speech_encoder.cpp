#pragma GCC optimize("O3")
#include "speech_encoder.hpp"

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

// ---------------------------------------------------------------------------
// Paralelismo sencillo: reparte [0, n) en bloques contiguos entre hilos.
// ---------------------------------------------------------------------------
// Hilos de calculo: los nucleos fisicos (SMT no ayuda en GEMM). Se puede
// forzar con SEAMLESS_M4T_THREADS.
int NumThreads() {
  static const int n = [] {
    if (const char* env = std::getenv("SEAMLESS_M4T_THREADS")) {
      const int v = std::atoi(env);
      if (v > 0) return std::min(v, 256);
    }
    int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    // Con SMT activo cpu0 comparte nucleo con otro hilo ("0,16" o "0-1").
    if (std::FILE* f = std::fopen(
            "/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r")) {
      char buf[64] = {};
      if (std::fgets(buf, sizeof buf, f) != nullptr &&
          (std::strchr(buf, ',') != nullptr || std::strchr(buf, '-') != nullptr))
        hw = std::max(1, hw / 2);
      std::fclose(f);
    }
    return std::min(hw, 64);
  }();
  return n;
}

template <class F>
void ParallelFor(std::int64_t n, F&& fn) {
  const std::int64_t threads = std::min<std::int64_t>(NumThreads(), n);
  if (threads <= 1) {
    if (n > 0) fn(std::int64_t{0}, n);
    return;
  }
  const std::int64_t chunk = (n + threads - 1) / threads;
  std::vector<std::thread> pool;
  pool.reserve(static_cast<std::size_t>(threads) - 1);
  for (std::int64_t i = 1; i < threads; ++i) {
    const std::int64_t b = i * chunk;
    const std::int64_t e = std::min(n, b + chunk);
    if (b < e) pool.emplace_back([&fn, b, e] { fn(b, e); });
  }
  fn(std::int64_t{0}, std::min(n, chunk));
  for (auto& t : pool) t.join();
}

// ---------------------------------------------------------------------------
// Bloques de calculo
// ---------------------------------------------------------------------------
struct LayerNorm {
  std::vector<float> gamma, beta;
};

struct Linear {
  std::vector<float> w;  // [out, in]
  std::vector<float> b;  // [out] o vacio
  int out = 0, in = 0;
};

int Pad4(int rows) { return (rows + 3) & ~3; }

// Perfil por categoria (solo informativo; se imprime con SEAMLESS_M4T_PROFILE).
struct Profile {
  double gemm = 0, attn = 0, conv = 0, norm = 0, other = 0;
};
thread_local Profile g_profile;
double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
struct Timed {
  double* sink;
  double t0 = NowMs();
  explicit Timed(double* s) : sink(s) {}
  ~Timed() { *sink += NowMs() - t0; }
};

// Vector de 16 floats (64 bytes): un registro zmm con AVX-512, dos ymm con
// AVX2, cuatro xmm en el codigo generico.
typedef float V16 __attribute__((vector_size(64), aligned(4)));

// y[rows, out] = x[rows, in] * w^T + b. rows y out multiplos de 4.
// Cada paso calcula 4x4 productos punto con 16 acumuladores vectoriales.
__attribute__((target_clones("avx512f", "avx2", "default"))) void
GemmBlocks(const float* __restrict x, int rows, int in,
           const float* __restrict w, int jb0, int jb1,
           const float* __restrict bias, float* __restrict y, int out) {
  constexpr int V = 16;
  const int kvec = in & ~(V - 1);
  for (int jb = jb0; jb < jb1; ++jb) {
    const float* w0 = w + static_cast<std::size_t>(jb) * 4 * in;
    for (int t = 0; t < rows; t += 4) {
      V16 acc[4][4];
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) acc[a][b] = V16{};
      const float* xr[4];
      const float* wr[4];
      for (int a = 0; a < 4; ++a) xr[a] = x + static_cast<std::size_t>(t + a) * in;
      for (int b = 0; b < 4; ++b) wr[b] = w0 + static_cast<std::size_t>(b) * in;
      for (int k = 0; k < kvec; k += V) {
        V16 xv[4], wv[4];
        for (int a = 0; a < 4; ++a) xv[a] = *reinterpret_cast<const V16*>(xr[a] + k);
        for (int b = 0; b < 4; ++b) wv[b] = *reinterpret_cast<const V16*>(wr[b] + k);
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b) acc[a][b] += xv[a] * wv[b];
      }
      for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
          float s = 0.0f;
          for (int l = 0; l < V; ++l) s += acc[a][b][l];
          for (int k = kvec; k < in; ++k) s += xr[a][k] * wr[b][k];
          const int j = jb * 4 + b;
          y[static_cast<std::size_t>(t + a) * out + j] =
              s + (bias != nullptr ? bias[j] : 0.0f);
        }
      }
    }
  }
}

void Forward(const float* x, int rows, const Linear& l, float* y) {
  Timed timed(&g_profile.gemm);
  const int rp = Pad4(rows);
  const float* bias = l.b.empty() ? nullptr : l.b.data();
  // Bloques de filas de ~256 KB: la activacion se queda en la cache L2 mientras
  // se recorren los pesos de este hilo.
  const int chunk = std::max(4, ((256 * 1024) / (l.in * 4)) & ~3);
  ParallelFor(l.out / 4, [&](std::int64_t b, std::int64_t e) {
    for (int t0 = 0; t0 < rp; t0 += chunk) {
      GemmBlocks(x + static_cast<std::size_t>(t0) * l.in,
                 std::min(chunk, rp - t0), l.in, l.w.data(),
                 static_cast<int>(b), static_cast<int>(e), bias,
                 y + static_cast<std::size_t>(t0) * l.out, l.out);
    }
  });
}

void ApplyLayerNorm(const float* x, int rows, int dim, const LayerNorm& ln,
                    float* y) {
  Timed timed(&g_profile.norm);
  ParallelFor(rows, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t r = b; r < e; ++r) {
      const float* xr = x + r * dim;
      float* yr = y + r * dim;
      double mean = 0.0;
      for (int i = 0; i < dim; ++i) mean += xr[i];
      mean /= dim;
      double var = 0.0;
      for (int i = 0; i < dim; ++i) {
        const double d = xr[i] - mean;
        var += d * d;
      }
      var /= dim;
      const float rstd = static_cast<float>(1.0 / std::sqrt(var + 1e-5));
      const float m = static_cast<float>(mean);
      for (int i = 0; i < dim; ++i)
        yr[i] = (xr[i] - m) * rstd * ln.gamma[i] + ln.beta[i];
    }
  });
}

inline float Sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

void Silu(float* x, int rows, int dim) {
  ParallelFor(rows, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t r = b; r < e; ++r) {
      float* xr = x + r * dim;
      for (int i = 0; i < dim; ++i) xr[i] = xr[i] * Sigmoid(xr[i]);
    }
  });
}

void Relu(float* x, int rows, int dim) {
  for (std::int64_t i = 0; i < static_cast<std::int64_t>(rows) * dim; ++i)
    x[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

// dst += scale * src sobre rows*dim valores.
void AddScaled(float* dst, const float* src, int rows, int dim, float scale) {
  const std::int64_t n = static_cast<std::int64_t>(rows) * dim;
  ParallelFor(n / 1024 + 1, [&](std::int64_t b, std::int64_t e) {
    const std::int64_t lo = b * 1024, hi = std::min(n, e * 1024);
    for (std::int64_t i = lo; i < hi; ++i) dst[i] += scale * src[i];
  });
}

// y[r, c] = a[r, c] * sigmoid(a[r, half + c]) con a:[rows, 2*half].
void Glu(const float* a, int rows, int half, float* y) {
  ParallelFor(rows, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t r = b; r < e; ++r) {
      const float* ar = a + r * 2 * half;
      float* yr = y + r * half;
      for (int c = 0; c < half; ++c) yr[c] = ar[c] * Sigmoid(ar[half + c]);
    }
  });
}

// Producto punto con 16 acumuladores independientes (vectorizable sin
// -ffast-math).
inline float Dot(const float* __restrict a, const float* __restrict b, int n) {
  float acc[16] = {};
  int d = 0;
  for (; d + 16 <= n; d += 16)
    for (int l = 0; l < 16; ++l) acc[l] += a[d + l] * b[d + l];
  float s = 0.0f;
  for (int l = 0; l < 16; ++l) s += acc[l];
  for (; d < n; ++d) s += a[d] * b[d];
  return s;
}

// Atencion de la cabeza `h` para las consultas [t0, t1). Todas las consultas
// de un bloque reutilizan K y V de esa cabeza, que caben en la cache L2.
__attribute__((target_clones("avx512f", "avx2", "default"))) void
AttentionHead(const float* __restrict q, const float* __restrict k,
              const float* __restrict v, int T, int width, int hd, int h,
              int t0, int t1, const float* __restrict dist, int left,
              int right, float* __restrict out) {
  const int P = left + right + 1;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  std::vector<float> scores(static_cast<std::size_t>(T));
  std::vector<float> qp(static_cast<std::size_t>(P));
  for (int t = t0; t < t1; ++t) {
    const float* qh = q + static_cast<std::int64_t>(t) * width + h * hd;
    if (dist != nullptr)
      for (int p = 0; p < P; ++p)
        qp[p] = Dot(qh, dist + static_cast<std::size_t>(p) * hd, hd);
    float maxv = -INFINITY;
    for (int r = 0; r < T; ++r) {
      float s = Dot(qh, k + static_cast<std::int64_t>(r) * width + h * hd, hd) *
                scale;
      if (dist != nullptr) s += qp[std::clamp(r - t, -left, right) + left] * scale;
      scores[r] = s;
      maxv = std::max(maxv, s);
    }
    float sum = 0.0f;
    for (int r = 0; r < T; ++r) {
      scores[r] = std::exp(scores[r] - maxv);
      sum += scores[r];
    }
    const float inv = 1.0f / sum;
    float* oh = out + static_cast<std::int64_t>(t) * width + h * hd;
    for (int d = 0; d < hd; ++d) oh[d] = 0.0f;
    for (int r = 0; r < T; ++r) {
      const float* vh = v + static_cast<std::int64_t>(r) * width + h * hd;
      const float pr = scores[r] * inv;
      for (int d = 0; d < hd; ++d) oh[d] += pr * vh[d];
    }
  }
}

// Atencion multi-cabeza. q,k,v: [rows, H*hd]. `dist` ([P, hd], P = left +
// right + 1) activa el sesgo "relative_key"; nullptr lo desactiva.
void Attention(const float* q, const float* k, const float* v, int T, int H,
               int hd, const float* dist, int left, int right, float* out) {
  Timed timed(&g_profile.attn);
  const int width = H * hd;
  // Unidades de trabajo: (cabeza, bloque de consultas).
  const int blocks = std::max(1, std::min(T, (2 * NumThreads() + H - 1) / H));
  const int per = (T + blocks - 1) / blocks;
  ParallelFor(static_cast<std::int64_t>(H) * blocks,
              [&](std::int64_t b, std::int64_t e) {
                for (std::int64_t u = b; u < e; ++u) {
                  const int h = static_cast<int>(u / blocks);
                  const int t0 = static_cast<int>(u % blocks) * per;
                  const int t1 = std::min(T, t0 + per);
                  if (t0 < t1)
                    AttentionHead(q, k, v, T, width, hd, h, t0, t1, dist,
                                  left, right, out);
                }
              });
}

// ---------------------------------------------------------------------------
// Pesos
// ---------------------------------------------------------------------------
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
    Fetch(p + ".weight", static_cast<std::size_t>(out) * in, &l->w);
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

// Un buffer de activaciones con filas multiplo de 4 (relleno a cero).
struct Buf {
  std::vector<float> v;
  Buf(int rows, int cols)
      : v(static_cast<std::size_t>(Pad4(rows)) * cols, 0.0f) {}
  float* get() { return v.data(); }
};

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
    Attention(q.get(), k.get(), v.get(), T, c.heads, hd, L.attn.dist.data(),
              c.left_positions, c.right_positions, ctx.get());
    Forward(ctx.get(), T, L.attn.o, tmp2.get());
    AddScaled(h.get(), tmp2.get(), T, H, 1.0f);
    // 3. Modulo de convolucion (depthwise causal, kernel 31)
    ApplyLayerNorm(h.get(), T, H, L.conv_ln, tmp.get());
    Forward(tmp.get(), T, L.pw1, glu_in.get());
    Glu(glu_in.get(), T, H, glu_out.get());
    {
      Timed timed(&g_profile.conv);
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
    Attention(aq.get(), ak.get(), av.get(), U, c.heads, hd, nullptr, 0, 0,
              actx.get());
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
                 T, g_profile.gemm, g_profile.attn, g_profile.conv,
                 g_profile.norm);
    g_profile = Profile{};
  }
  return true;
}

}  // namespace seamless
