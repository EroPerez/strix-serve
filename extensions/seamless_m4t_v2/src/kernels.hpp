// Kernels de calculo compartidos (CPU): GEMM, LayerNorm, atencion, conv1d.
//
// Convencion: las activaciones son [filas = tiempo, columnas = canales], en
// float32. Los pesos de las capas lineales son [salida, entrada] (como torch).
#pragma once

#include "gpu.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace seamless {

// Hilos de calculo: nucleos fisicos (SMT no ayuda en GEMM). Se puede forzar
// con SEAMLESS_M4T_THREADS.
int NumThreads();

// Reparte [0, n) en bloques contiguos entre hilos: fn(begin, end).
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

struct LayerNorm {
  std::vector<float> gamma, beta;
};

struct Linear {
  // [out, in]. Si el peso viene de un tensor F16 del GGUF y hay GPU, queda vacio
  // y solo se guarda `h16` (puntero al mmap): la GPU lo sube tal cual en fp16 y
  // la version float32 del host se crea solo si hace falta (ver Host()).
  mutable std::vector<float> w;
  std::vector<float> b;  // [out] o vacio
  int out = 0, in = 0;
  const std::uint16_t* h16 = nullptr;
  const std::uint8_t* q8 = nullptr;  // Q8_0 crudo (mmap); igual que h16 pero cuantizado
  bool Lazy() const { return h16 != nullptr || q8 != nullptr; }
  gpu::Weight AsGpu() const { return gpu::Weight{Lazy() ? nullptr : w.data(), h16, q8}; }

  // Pesos float32 del host (los crea a partir de h16/q8 la primera vez).
  const float* Host() const;
  float LazyAt(std::size_t i) const;  // elemento i del peso perezoso (h16 o q8)
  // Fila r como float32: puntero al host o, si el peso es perezoso, `tmp`
  // rellenado con la conversion (tmp: `in` valores).
  const float* Row(int r, float* tmp) const;
};

// Con GPU, los pesos F16 del GGUF no se expanden a float32 en el host (ver
// Linear::h16). SEAMLESS_M4T_LAZY_WEIGHTS=0 lo desactiva.
bool UseLazyWeights();

inline int Pad4(int rows) { return (rows + 3) & ~3; }

// Buffer de activaciones con filas multiplo de 4 (relleno a cero).
struct Buf {
  std::vector<float> v;
  Buf() = default;
  Buf(int rows, int cols) : v(static_cast<std::size_t>(Pad4(rows)) * cols, 0.0f) {}
  float* get() { return v.data(); }
  const float* get() const { return v.data(); }
};

// y[Pad4(rows), out] = x[rows, in] * w^T + b. x e y deben tener Pad4(rows)
// filas. Cualquier numero de filas de salida.
void Forward(const float* x, int rows, const Linear& l, float* y);

// Cabeza de normalizacion por filas de `dim` valores (eps = 1e-5).
void ApplyLayerNorm(const float* x, int rows, int dim, const LayerNorm& ln,
                    float* y, float eps = 1e-5f);

void Silu(float* x, int rows, int dim);
void Relu(float* x, int rows, int dim);
// dst += scale * src
void AddScaled(float* dst, const float* src, int rows, int dim, float scale);
// y[r, c] = a[r, c] * sigmoid(a[r, half + c])
void Glu(const float* a, int rows, int half, float* y);

// Atencion multi-cabeza. q:[Tq, H*hd]; k,v:[Tk, H*hd]; out:[Tq, H*hd].
// causal: la consulta i (indice absoluto q_start + i) solo ve claves <= ese
// indice. dist ([P, hd], P = left + right + 1) activa el sesgo "relative_key".
void Attention(const float* q, int Tq, const float* k, const float* v, int Tk,
               int H, int hd, bool causal, int q_start, const float* dist,
               int left, int right, float* out);

// Convolucion 1D como im2col + GEMM. in:[T, cin]; peso torch [cout, cin, K]
// guardado como Linear {out = cout, in = cin * K}. Devuelve [Tout, cout] en
// `out` (con Pad4(Tout) filas) y Tout.
int Conv1d(const float* in, int T, int cin, const Linear& conv, int K,
           int stride, int pad, int dilation, std::vector<float>* out);

// ConvTranspose1d. Peso torch [cin, cout, K] guardado ya traspuesto como
// Linear {out = cout * K, in = cin} (fila = co * K + k). Devuelve [Tout, cout].
int ConvTranspose1d(const float* in, int T, int cin, const Linear& conv,
                    const std::vector<float>& bias, int cout, int K,
                    int stride, int pad, std::vector<float>* out);

// Perfil por categoria (informativo; SEAMLESS_M4T_PROFILE=1).
struct Profile {
  double gemm = 0, attn = 0, conv = 0, norm = 0, other = 0;
};
Profile& GlobalProfile();
double NowMs();

// Suma el tiempo de su ambito a *sink.
struct Timed {
  double* sink;
  double t0 = NowMs();
  explicit Timed(double* s) : sink(s) {}
  ~Timed() { *sink += NowMs() - t0; }
};

}  // namespace seamless
