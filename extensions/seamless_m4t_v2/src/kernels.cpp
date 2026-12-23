#pragma GCC optimize("O3")
#include "kernels.hpp"

#include "gguf_lite.hpp"
#include "gpu.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace seamless {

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

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

Profile& GlobalProfile() {
  static thread_local Profile p;
  return p;
}

namespace {

// Vector de 16 floats (64 bytes): un registro zmm con AVX-512, dos ymm con
// AVX2, cuatro xmm en el codigo generico.
typedef float V16 __attribute__((vector_size(64), aligned(4)));

// y[rows, out] = x[rows, in] * w^T + b para los bloques de 4 salidas
// [jb0, jb1). rows multiplo de 4. 16 acumuladores vectoriales por paso.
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

// Una fila de x contra las filas de w [j0, j1): producto matriz-vector.
__attribute__((target_clones("avx512f", "avx2", "default"))) void
GemvRows(const float* __restrict x, int in, const float* __restrict w, int j0,
         int j1, const float* __restrict bias, float* __restrict y) {
  constexpr int V = 16;
  const int kvec = in & ~(V - 1);
  int j = j0;
  for (; j + 4 <= j1; j += 4) {
    const float* wr[4];
    for (int b = 0; b < 4; ++b) wr[b] = w + static_cast<std::size_t>(j + b) * in;
    V16 acc[4];
    for (int b = 0; b < 4; ++b) acc[b] = V16{};
    for (int k = 0; k < kvec; k += V) {
      const V16 xv = *reinterpret_cast<const V16*>(x + k);
      for (int b = 0; b < 4; ++b) acc[b] += xv * *reinterpret_cast<const V16*>(wr[b] + k);
    }
    for (int b = 0; b < 4; ++b) {
      float s = 0.0f;
      for (int l = 0; l < V; ++l) s += acc[b][l];
      for (int k = kvec; k < in; ++k) s += x[k] * wr[b][k];
      y[j + b] = s + (bias != nullptr ? bias[j + b] : 0.0f);
    }
  }
  for (; j < j1; ++j) {
    const float* wr = w + static_cast<std::size_t>(j) * in;
    V16 acc = V16{};
    for (int k = 0; k < kvec; k += V)
      acc += *reinterpret_cast<const V16*>(x + k) * *reinterpret_cast<const V16*>(wr + k);
    float s = 0.0f;
    for (int l = 0; l < V; ++l) s += acc[l];
    for (int k = kvec; k < in; ++k) s += x[k] * wr[k];
    y[j] = s + (bias != nullptr ? bias[j] : 0.0f);
  }
}

}  // namespace

bool UseLazyWeights() {
  static const bool v = [] {
    if (const char* e = std::getenv("SEAMLESS_M4T_LAZY_WEIGHTS"); e != nullptr && e[0] == '0')
      return false;
    return gpu::Enabled();
  }();
  return v;
}

float Linear::LazyAt(std::size_t i) const {
  if (h16 != nullptr) return HalfToFloat(h16[i]);
  const std::uint8_t* blk = q8 + (i / 32) * 34;
  std::uint16_t hs;
  std::memcpy(&hs, blk, 2);
  return HalfToFloat(hs) * static_cast<float>(static_cast<std::int8_t>(blk[2 + i % 32]));
}

const float* Linear::Host() const {
  if (w.empty() && Lazy()) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (w.empty()) {
      std::vector<float> tmp(static_cast<std::size_t>(out) * in);
      ParallelFor(static_cast<std::int64_t>(tmp.size()), [&](std::int64_t b, std::int64_t e) {
        for (std::int64_t i = b; i < e; ++i) tmp[i] = LazyAt(static_cast<std::size_t>(i));
      });
      w = std::move(tmp);
    }
  }
  return w.data();
}

const float* Linear::Row(int r, float* tmp) const {
  if (!w.empty() || !Lazy()) return w.data() + static_cast<std::size_t>(r) * in;
  const std::size_t base = static_cast<std::size_t>(r) * in;
  for (int i = 0; i < in; ++i) tmp[i] = LazyAt(base + i);
  return tmp;
}

void Forward(const float* x, int rows, const Linear& l, float* y) {
  Timed timed(&GlobalProfile().gemm);
  const float* bias = l.b.empty() ? nullptr : l.b.data();
  // GPU para trabajos grandes; los pequenos se quedan en la CPU.
  if (l.out >= 16 && static_cast<long long>(rows) * l.out * l.in >= (1ll << 20) &&
      gpu::Enabled() && gpu::Linear(x, rows, l.AsGpu(), bias, l.out, l.in, y))
    return;
  if (rows == 1) {  // decodificacion: producto matriz-vector sin relleno
    ParallelFor(l.out / 4 + 1, [&](std::int64_t b, std::int64_t e) {
      const int j0 = static_cast<int>(b) * 4;
      const int j1 = std::min(l.out, static_cast<int>(e) * 4);
      if (j0 < j1) GemvRows(x, l.in, l.Host(), j0, j1, bias, y);
    });
    return;
  }
  const int rp = Pad4(rows);
  const int blocks = l.out / 4;
  const int chunk = std::max(4, ((256 * 1024) / (std::max(1, l.in) * 4)) & ~3);
  if (blocks >= 2 * NumThreads()) {
    // Muchas salidas: se reparten bloques de 4 salidas entre hilos.
    ParallelFor(blocks, [&](std::int64_t b, std::int64_t e) {
      for (int t0 = 0; t0 < rp; t0 += chunk) {
        GemmBlocks(x + static_cast<std::size_t>(t0) * l.in,
                   std::min(chunk, rp - t0), l.in, l.Host(),
                   static_cast<int>(b), static_cast<int>(e), bias,
                   y + static_cast<std::size_t>(t0) * l.out, l.out);
      }
    });
  } else if (blocks > 0) {
    // Pocas salidas (p. ej. convoluciones del vocoder): se reparten filas.
    const int groups = rp / 4;
    ParallelFor(groups, [&](std::int64_t b, std::int64_t e) {
      GemmBlocks(x + static_cast<std::size_t>(b) * 4 * l.in,
                 static_cast<int>(e - b) * 4, l.in, l.Host(), 0, blocks, bias,
                 y + static_cast<std::size_t>(b) * 4 * l.out, l.out);
    });
  }
  // Salidas sobrantes (out no multiplo de 4): producto punto escalar.
  const int done = blocks * 4;
  if (done < l.out) {
    for (int t = 0; t < rows; ++t)
      GemvRows(x + static_cast<std::size_t>(t) * l.in, l.in, l.Host(), done,
               l.out, bias, y + static_cast<std::size_t>(t) * l.out);
  }
}

void ApplyLayerNorm(const float* x, int rows, int dim, const LayerNorm& ln,
                    float* y, float eps) {
  Timed timed(&GlobalProfile().norm);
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
      const float rstd = static_cast<float>(1.0 / std::sqrt(var + eps));
      const float m = static_cast<float>(mean);
      for (int i = 0; i < dim; ++i)
        yr[i] = (xr[i] - m) * rstd * ln.gamma[i] + ln.beta[i];
    }
  });
}

namespace {
inline float Sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }
}  // namespace

void Silu(float* x, int rows, int dim) {
  ParallelFor(rows, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t r = b; r < e; ++r) {
      float* xr = x + r * dim;
      for (int i = 0; i < dim; ++i) xr[i] = xr[i] * Sigmoid(xr[i]);
    }
  });
}

void Relu(float* x, int rows, int dim) {
  const std::int64_t n = static_cast<std::int64_t>(rows) * dim;
  ParallelFor(n / 4096 + 1, [&](std::int64_t b, std::int64_t e) {
    const std::int64_t lo = b * 4096, hi = std::min(n, e * 4096);
    for (std::int64_t i = lo; i < hi; ++i) x[i] = x[i] > 0.0f ? x[i] : 0.0f;
  });
}

void AddScaled(float* dst, const float* src, int rows, int dim, float scale) {
  const std::int64_t n = static_cast<std::int64_t>(rows) * dim;
  ParallelFor(n / 1024 + 1, [&](std::int64_t b, std::int64_t e) {
    const std::int64_t lo = b * 1024, hi = std::min(n, e * 1024);
    for (std::int64_t i = lo; i < hi; ++i) dst[i] += scale * src[i];
  });
}

void Glu(const float* a, int rows, int half, float* y) {
  ParallelFor(rows, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t r = b; r < e; ++r) {
      const float* ar = a + r * 2 * half;
      float* yr = y + r * half;
      for (int c = 0; c < half; ++c) yr[c] = ar[c] * Sigmoid(ar[half + c]);
    }
  });
}

namespace {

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

// Atencion de la cabeza `h` para las consultas [t0, t1).
__attribute__((target_clones("avx512f", "avx2", "default"))) void
AttentionHead(const float* __restrict q, const float* __restrict k,
              const float* __restrict v, int Tk, int width, int hd, int h,
              int t0, int t1, bool causal, int q_start,
              const float* __restrict dist, int left, int right,
              float* __restrict out) {
  const int P = left + right + 1;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  std::vector<float> scores(static_cast<std::size_t>(Tk));
  std::vector<float> qp(static_cast<std::size_t>(P));
  for (int t = t0; t < t1; ++t) {
    const int abs_t = q_start + t;
    const int kmax = causal ? std::min(Tk, abs_t + 1) : Tk;
    const float* qh = q + static_cast<std::int64_t>(t) * width + h * hd;
    if (dist != nullptr)
      for (int p = 0; p < P; ++p)
        qp[p] = Dot(qh, dist + static_cast<std::size_t>(p) * hd, hd);
    float maxv = -INFINITY;
    for (int r = 0; r < kmax; ++r) {
      float s = Dot(qh, k + static_cast<std::int64_t>(r) * width + h * hd, hd) *
                scale;
      if (dist != nullptr)
        s += qp[std::clamp(r - abs_t, -left, right) + left] * scale;
      scores[r] = s;
      maxv = std::max(maxv, s);
    }
    float sum = 0.0f;
    for (int r = 0; r < kmax; ++r) {
      scores[r] = std::exp(scores[r] - maxv);
      sum += scores[r];
    }
    const float inv = 1.0f / sum;
    float* oh = out + static_cast<std::int64_t>(t) * width + h * hd;
    for (int d = 0; d < hd; ++d) oh[d] = 0.0f;
    for (int r = 0; r < kmax; ++r) {
      const float* vh = v + static_cast<std::int64_t>(r) * width + h * hd;
      const float pr = scores[r] * inv;
      for (int d = 0; d < hd; ++d) oh[d] += pr * vh[d];
    }
  }
}

}  // namespace

void Attention(const float* q, int Tq, const float* k, const float* v, int Tk,
               int H, int hd, bool causal, int q_start, const float* dist,
               int left, int right, float* out) {
  Timed timed(&GlobalProfile().attn);
  if (static_cast<long long>(Tq) * Tk * H >= (1ll << 18) && gpu::Enabled() &&
      gpu::Attention(q, Tq, k, v, Tk, H, hd, causal, q_start, dist, left, right, out))
    return;
  const int width = H * hd;
  // Unidades de trabajo: (cabeza, bloque de consultas).
  const int blocks = std::max(1, std::min(Tq, (2 * NumThreads() + H - 1) / H));
  const int per = (Tq + blocks - 1) / blocks;
  ParallelFor(static_cast<std::int64_t>(H) * blocks,
              [&](std::int64_t b, std::int64_t e) {
                for (std::int64_t u = b; u < e; ++u) {
                  const int h = static_cast<int>(u / blocks);
                  const int t0 = static_cast<int>(u % blocks) * per;
                  const int t1 = std::min(Tq, t0 + per);
                  if (t0 < t1)
                    AttentionHead(q, k, v, Tk, width, hd, h, t0, t1, causal,
                                  q_start, dist, left, right, out);
                }
              });
}

int Conv1d(const float* in, int T, int cin, const Linear& conv, int K,
           int stride, int pad, int dilation, std::vector<float>* out) {
  const int Tout = (T + 2 * pad - dilation * (K - 1) - 1) / stride + 1;
  const int kin = cin * K;
  const int cout = conv.out;
  out->assign(static_cast<std::size_t>(Pad4(Tout)) * cout, 0.0f);
  if (Tout <= 0) return 0;
  if (K == 1 && stride == 1 && pad == 0) {  // es un producto matricial
    std::vector<float> padded(static_cast<std::size_t>(Pad4(T)) * cin, 0.0f);
    std::memcpy(padded.data(), in, static_cast<std::size_t>(T) * cin * sizeof(float));
    Forward(padded.data(), T, conv, out->data());
    return Tout;
  }
  Timed timed(&GlobalProfile().conv);
  std::vector<float> cols(static_cast<std::size_t>(Pad4(Tout)) * kin, 0.0f);
  ParallelFor(Tout, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t t = b; t < e; ++t) {
      float* cr = cols.data() + t * kin;
      for (int k = 0; k < K; ++k) {
        const std::int64_t p = t * stride - pad + static_cast<std::int64_t>(k) * dilation;
        if (p < 0 || p >= T) continue;
        const float* src = in + p * cin;
        for (int ci = 0; ci < cin; ++ci) cr[static_cast<std::size_t>(ci) * K + k] = src[ci];
      }
    }
  });
  Forward(cols.data(), Tout, conv, out->data());
  return Tout;
}

int ConvTranspose1d(const float* in, int T, int cin, const Linear& conv,
                    const std::vector<float>& bias, int cout, int K,
                    int stride, int pad, std::vector<float>* out) {
  const int Tout = (T - 1) * stride - 2 * pad + K;
  std::vector<float> padded(static_cast<std::size_t>(Pad4(T)) * cin, 0.0f);
  std::memcpy(padded.data(), in, static_cast<std::size_t>(T) * cin * sizeof(float));
  std::vector<float> y(static_cast<std::size_t>(Pad4(T)) * conv.out, 0.0f);
  Forward(padded.data(), T, conv, y.data());
  Timed timed(&GlobalProfile().conv);
  out->assign(static_cast<std::size_t>(Pad4(Tout)) * cout, 0.0f);
  ParallelFor(Tout, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t o = b; o < e; ++o) {
      float* orow = out->data() + o * cout;
      for (int co = 0; co < cout; ++co) orow[co] = bias.empty() ? 0.0f : bias[co];
      for (int k = 0; k < K; ++k) {
        const std::int64_t qv = o + pad - k;
        if (qv < 0 || qv % stride != 0) continue;
        const std::int64_t t = qv / stride;
        if (t >= T) continue;
        const float* yr = y.data() + t * conv.out;
        for (int co = 0; co < cout; ++co) orow[co] += yr[static_cast<std::size_t>(co) * K + k];
      }
    }
  });
  return Tout;
}

}  // namespace seamless
