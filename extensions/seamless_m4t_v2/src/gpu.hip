// Capas lineales en la GPU con HIP: hipBLAS para matrices y un kernel propio
// para el producto matriz-vector del decodificador (una fila de activacion).
#include "gpu.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>
#include <unordered_map>

namespace seamless::gpu {

namespace {

struct DeviceState {
  bool tried = false, ok = false;
  std::string name;
  hipblasHandle_t blas = nullptr;
  std::unordered_map<const float*, float*> weights;       // host -> device
  std::unordered_map<const float*, float*> biases;
  std::unordered_map<const float*, __half*> half_weights;  // fp16 para el decodificador
  float* dscratch = nullptr; std::size_t cap_scratch = 0;
  float *dx = nullptr, *dy = nullptr, *dones = nullptr;
  std::size_t cap_x = 0, cap_y = 0, cap_ones = 0;
  Stats stats;
  std::mutex mu;
};

DeviceState& S() {
  static DeviceState s;
  return s;
}

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

#define HIP_OK(call)                                                       \
  do {                                                                     \
    const hipError_t e_ = (call);                                          \
    if (e_ != hipSuccess) {                                                \
      std::fprintf(stderr, "seamless-m4t-v2: HIP error %s at %s:%d\n",     \
                   hipGetErrorString(e_), __FILE__, __LINE__);             \
      st.ok = false;                                                       \
      return false;                                                        \
    }                                                                      \
  } while (0)

bool EnsureInit(DeviceState& st) {
  if (st.tried) return st.ok;
  st.tried = true;
  if (const char* env = std::getenv("SEAMLESS_M4T_GPU");
      env != nullptr && (env[0] == '0' || env[0] == 'n' || env[0] == 'N')) {
    return false;
  }
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n <= 0) return false;
  hipDeviceProp_t p;
  if (hipGetDeviceProperties(&p, 0) != hipSuccess) return false;
  if (hipblasCreate(&st.blas) != HIPBLAS_STATUS_SUCCESS) return false;
  st.name = p.name;
  st.ok = true;
  return true;
}

// y[j] = dot(w[j, :], x) + b[j]: una onda por fila de salida.
__global__ void GemvKernel(const float* __restrict__ w, const float* __restrict__ x,
                           const float* __restrict__ bias, float* __restrict__ y,
                           int out, int in) {
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const int waves = blockDim.x / warpSize;
  const int row = blockIdx.x * waves + wave;
  if (row >= out) return;
  const float* wr = w + static_cast<size_t>(row) * in;
  float acc = 0.0f;
  const int in4 = in / 4;
  const float4* w4 = reinterpret_cast<const float4*>(wr);
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = lane; i < in4; i += warpSize) {
    const float4 a = w4[i], b = x4[i];
    acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  for (int i = in4 * 4 + lane; i < in; i += warpSize) acc += wr[i] * x[i];
  for (int off = warpSize / 2; off > 0; off >>= 1) acc += __shfl_down(acc, off);
  if (lane == 0) y[row] = acc + (bias != nullptr ? bias[row] : 0.0f);
}

__global__ void AddBiasKernel(float* __restrict__ y, const float* __restrict__ bias,
                              size_t total, int out) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) y[i] += bias[i % out];
}

bool Reserve(DeviceState& st, float** p, std::size_t* cap, std::size_t need) {
  if (*cap >= need) return true;
  if (*p != nullptr) (void)hipFree(*p);
  *p = nullptr;
  *cap = 0;
  HIP_OK(hipMalloc(reinterpret_cast<void**>(p), need * sizeof(float)));
  *cap = need;
  return true;
}

float* Resident(DeviceState& st, std::unordered_map<const float*, float*>& map,
                const float* host, std::size_t n) {
  auto it = map.find(host);
  if (it != map.end()) return it->second;
  float* d = nullptr;
  const double t0 = NowMs();
  if (hipMalloc(reinterpret_cast<void**>(&d), n * sizeof(float)) != hipSuccess)
    return nullptr;
  if (hipMemcpy(d, host, n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
    (void)hipFree(d);
    return nullptr;
  }
  st.stats.upload_ms += NowMs() - t0;
  st.stats.bytes_resident += n * sizeof(float);
  map.emplace(host, d);
  return d;
}

}  // namespace

bool Enabled() {
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  return EnsureInit(st);
}

std::string DeviceName() {
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  return EnsureInit(st) ? st.name : std::string();
}

bool Linear(const float* x, int rows, const float* w, const float* bias,
            int out, int in, float* y) {
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!EnsureInit(st)) return false;
  const double t0 = NowMs();
  float* dw = Resident(st, st.weights, w, static_cast<std::size_t>(out) * in);
  if (dw == nullptr) return st.ok = false;
  float* db = nullptr;
  if (bias != nullptr) {
    db = Resident(st, st.biases, bias, static_cast<std::size_t>(out));
    if (db == nullptr) return st.ok = false;
  }
  const std::size_t nx = static_cast<std::size_t>(rows) * in;
  const std::size_t ny = static_cast<std::size_t>(rows) * out;
  if (!Reserve(st, &st.dx, &st.cap_x, nx) || !Reserve(st, &st.dy, &st.cap_y, ny))
    return false;
  HIP_OK(hipMemcpy(st.dx, x, nx * sizeof(float), hipMemcpyHostToDevice));
  if (rows == 1) {
    const int threads = 256, waves = threads / 32;  // onda de 32 (RDNA)
    const int wave_size = [] { int v = 32; (void)hipDeviceGetAttribute(&v, hipDeviceAttributeWarpSize, 0); return v; }();
    const int per_block = threads / wave_size;
    (void)waves;
    hipLaunchKernelGGL(GemvKernel, dim3((out + per_block - 1) / per_block),
                       dim3(threads), 0, 0, dw, st.dx, db, st.dy, out, in);
  } else {
    const float one = 1.0f, zero = 0.0f;
    // y^T[out, rows] = W[out, in] * x^T (almacenamiento por filas -> columnas).
    if (hipblasSgemm(st.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in, &one, dw,
                     in, st.dx, in, &zero, st.dy, out) != HIPBLAS_STATUS_SUCCESS) {
      std::fprintf(stderr, "seamless-m4t-v2: hipblasSgemm failed\n");
      return st.ok = false;
    }
    if (db != nullptr)
      hipLaunchKernelGGL(AddBiasKernel, dim3((ny + 255) / 256), dim3(256), 0, 0,
                         st.dy, db, ny, out);
  }
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpy(y, st.dy, ny * sizeof(float), hipMemcpyDeviceToHost));
  st.stats.compute_ms += NowMs() - t0;
  ++st.stats.calls;
  return true;
}

void ReleaseAll() {
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  for (auto& [h, d] : st.half_weights) (void)hipFree(d);
  st.half_weights.clear();
  for (auto& [h, d] : st.weights) (void)hipFree(d);
  for (auto& [h, d] : st.biases) (void)hipFree(d);
  st.weights.clear();
  st.biases.clear();
  st.stats.bytes_resident = 0;
}

// ---------------------------------------------------------------------------
// Decodificador residente
// ---------------------------------------------------------------------------
namespace {

__global__ void ToHalfKernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(src[i]);
}

// y[row] = dot(w[row, :], x) (+ bias), con w en fp16. Una onda por fila; x en LDS.
// mode: 0 = guardar, 1 = ReLU, 2 = sumar a y (residual).
template <int MODE>
__global__ void GemvHalf(const __half* __restrict__ w, const float* __restrict__ x,
                         const float* __restrict__ bias, float* __restrict__ y,
                         int out, int in) {
  extern __shared__ float xs[];
  for (int i = threadIdx.x; i < in; i += blockDim.x) xs[i] = x[i];
  __syncthreads();
  const int lane = threadIdx.x % warpSize;
  const int waves = blockDim.x / warpSize;
  const int row = blockIdx.x * waves + threadIdx.x / warpSize;
  if (row >= out) return;
  const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * in);
  float acc = 0.0f;
  const int n8 = in / 8;
  for (int i = lane; i < n8; i += warpSize) {
    const uint4 v = wr[i];
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    const float* xp = xs + i * 8;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(h2[k]);
      acc += f.x * xp[2 * k] + f.y * xp[2 * k + 1];
    }
  }
  for (int off = warpSize / 2; off > 0; off >>= 1) acc += __shfl_down(acc, off);
  if (lane == 0) {
    float r = acc + (bias != nullptr ? bias[row] : 0.0f);
    if (MODE == 1) r = r > 0.0f ? r : 0.0f;
    if (MODE == 2) r += y[row];
    y[row] = r;
  }
}

__global__ void LayerNormKernel(const float* __restrict__ x, const float* __restrict__ g,
                                const float* __restrict__ b, float* __restrict__ y, int dim) {
  __shared__ float red[2][32];
  float s = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) s += x[i];
  for (int off = warpSize / 2; off > 0; off >>= 1) s += __shfl_down(s, off);
  const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
  if (lane == 0) red[0][wave] = s;
  __syncthreads();
  const int waves = blockDim.x / warpSize;
  float mean = 0.0f;
  for (int i = 0; i < waves; ++i) mean += red[0][i];
  mean /= dim;
  float v = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) { const float d = x[i] - mean; v += d * d; }
  for (int off = warpSize / 2; off > 0; off >>= 1) v += __shfl_down(v, off);
  if (lane == 0) red[1][wave] = v;
  __syncthreads();
  float var = 0.0f;
  for (int i = 0; i < waves; ++i) var += red[1][i];
  var /= dim;
  const float rstd = rsqrtf(var + 1e-5f);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) y[i] = (x[i] - mean) * rstd * g[i] + b[i];
}

// x = emb[token] * sqrt(dim) + sinusoide(pos + 1)
__global__ void EmbedKernel(const __half* __restrict__ emb, int token, int pos,
                            float* __restrict__ x, int dim, float step) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int half = dim / 2;
  if (i >= dim) return;
  const float scale = sqrtf(static_cast<float>(dim));
  float v = __half2float(emb[static_cast<size_t>(token) * dim + i]) * scale;
  const int f = i < half ? i : i - half;
  const float angle = static_cast<float>(pos + 1) * expf(static_cast<float>(f) * step);
  v += i < half ? sinf(angle) : cosf(angle);
  x[i] = v;
}

// Atencion de una consulta: una cabeza por bloque. K/V [len, dim] por filas.
__global__ void AttnDecodeKernel(const float* __restrict__ q, const float* __restrict__ K,
                                 const float* __restrict__ V, int len, int dim,
                                 float* __restrict__ out) {
  extern __shared__ float sc[];  // len
  __shared__ float qs[64];
  __shared__ float red[256];
  const int h = blockIdx.x;
  const int hd = 64;
  if (threadIdx.x < hd) qs[threadIdx.x] = q[h * hd + threadIdx.x];
  __syncthreads();
  const float scale = rsqrtf(static_cast<float>(hd));
  float mx = -INFINITY;
  for (int k = threadIdx.x; k < len; k += blockDim.x) {
    const float* kr = K + static_cast<size_t>(k) * dim + h * hd;
    float s = 0.0f;
#pragma unroll 16
    for (int d = 0; d < hd; ++d) s += qs[d] * kr[d];
    s *= scale;
    sc[k] = s;
    mx = fmaxf(mx, s);
  }
  red[threadIdx.x] = mx;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (static_cast<int>(threadIdx.x) < off) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + off]);
    __syncthreads();
  }
  mx = red[0];
  __syncthreads();
  float sum = 0.0f;
  for (int k = threadIdx.x; k < len; k += blockDim.x) {
    const float e = expf(sc[k] - mx);
    sc[k] = e;
    sum += e;
  }
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (static_cast<int>(threadIdx.x) < off) red[threadIdx.x] += red[threadIdx.x + off];
    __syncthreads();
  }
  const float inv = 1.0f / red[0];
  __syncthreads();
  // salida: hd columnas; los hilos se reparten las filas y se suman en LDS
  const int d = threadIdx.x % hd, part = threadIdx.x / hd, parts = blockDim.x / hd;
  float acc = 0.0f;
  for (int k = part; k < len; k += parts)
    acc += sc[k] * V[static_cast<size_t>(k) * dim + h * hd + d];
  red[threadIdx.x] = acc;
  __syncthreads();
  if (part == 0) {
    float t = 0.0f;
    for (int p = 0; p < parts; ++p) t += red[p * hd + d];
    out[h * hd + d] = t * inv;
  }
}


// Atencion tipo "flash" (softmax en linea) con hd = 64: un bloque atiende 16
// consultas de una cabeza y recorre las claves en baldosas de 64 que se cargan
// una vez a LDS. dist opcional ([P, 64]): sesgo relative_key.
__global__ void __launch_bounds__(256)
AttnFlashKernel(const float* __restrict__ q, const float* __restrict__ K,
                const float* __restrict__ V, int Tq, int Tk, int dim, int causal,
                int q_start, const float* __restrict__ dist, int left, int right,
                float* __restrict__ out) {
  constexpr int HD = 64, QT = 16, KT = 64;
  __shared__ float Ks[KT][HD + 1];
  __shared__ float Vs[KT][HD + 4];
  __shared__ float Ps[QT][KT];
  __shared__ float qps[QT][96];
  const int tid = threadIdx.x;
  const int qi = tid / 16, kl = tid % 16;  // consulta local y "carril" de clave
  const int h = blockIdx.y;
  const int t = blockIdx.x * QT + qi;      // consulta global
  const bool valid = t < Tq;
  const int P = left + right + 1;
  const float scale = 0.125f;              // 1/sqrt(64)

  float qr[HD];
#pragma unroll
  for (int d = 0; d < HD; ++d)
    qr[d] = valid ? q[static_cast<size_t>(t) * dim + h * HD + d] : 0.0f;
  if (dist != nullptr)
    for (int p = kl; p < P; p += 16) {
      float s = 0.0f;
      for (int d = 0; d < HD; ++d) s += qr[d] * dist[p * HD + d];
      qps[qi][p] = s;
    }
  const int abs_t = q_start + t;
  const int kmax_q = causal ? min(Tk, abs_t + 1) : Tk;
  int kend = Tk;
  if (causal) kend = min(Tk, q_start + min(Tq, (blockIdx.x + 1) * QT));

  float m = -INFINITY, l = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int kt = 0; kt < kend; kt += KT) {
    __syncthreads();
    // carga cooperativa de las baldosas K y V
    {
      const int row = tid / 4, c0 = (tid % 4) * 16;
      const int kj = kt + row;
      for (int c = 0; c < 16; c += 4) {
        float4 kv = make_float4(0, 0, 0, 0), vv = make_float4(0, 0, 0, 0);
        if (kj < Tk) {
          kv = *reinterpret_cast<const float4*>(K + static_cast<size_t>(kj) * dim + h * HD + c0 + c);
          vv = *reinterpret_cast<const float4*>(V + static_cast<size_t>(kj) * dim + h * HD + c0 + c);
        }
        Ks[row][c0 + c] = kv.x; Ks[row][c0 + c + 1] = kv.y;
        Ks[row][c0 + c + 2] = kv.z; Ks[row][c0 + c + 3] = kv.w;
        *reinterpret_cast<float4*>(&Vs[row][c0 + c]) = vv;
      }
    }
    __syncthreads();
    float s[4];
    float tmax = -INFINITY;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int key = kl + 16 * jj;
      const int kj = kt + key;
      float dot = 0.0f;
#pragma unroll
      for (int d = 0; d < HD; ++d) dot += qr[d] * Ks[key][d];
      if (dist != nullptr) {
        int rel = kj - abs_t;
        rel = rel < -left ? -left : (rel > right ? right : rel);
        dot += qps[qi][rel + left];
      }
      dot *= scale;
      if (!valid || kj >= kmax_q) dot = -INFINITY;
      s[jj] = dot;
      tmax = fmaxf(tmax, dot);
    }
    for (int off = 8; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off, 16));
    const float new_m = fmaxf(m, tmax);
    const float alpha = (new_m == -INFINITY) ? 1.0f : expf(m - new_m);
    float tl = 0.0f;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const float p = (new_m == -INFINITY) ? 0.0f : expf(s[jj] - new_m);
      Ps[qi][kl + 16 * jj] = p;
      tl += p;
    }
    for (int off = 8; off > 0; off >>= 1) tl += __shfl_xor(tl, off, 16);
    l = l * alpha + tl;
    m = new_m;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] *= alpha;
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < KT; ++k) {
      const float p = Ps[qi][k];
      const float4 v4 = *reinterpret_cast<const float4*>(&Vs[k][kl * 4]);
      acc[0] += p * v4.x; acc[1] += p * v4.y; acc[2] += p * v4.z; acc[3] += p * v4.w;
    }
  }
  if (valid) {
    const float inv = 1.0f / l;
    float4 o = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    *reinterpret_cast<float4*>(out + static_cast<size_t>(t) * dim + h * HD + kl * 4) = o;
  }
}

// Indice del maximo (primero en caso de empate).
__global__ void ArgmaxKernel(const float* __restrict__ v, int n, int* __restrict__ out) {
  __shared__ float bv[1024];
  __shared__ int bi[1024];
  float best = -INFINITY;
  int idx = n;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (v[i] > best) { best = v[i]; idx = i; }
  bv[threadIdx.x] = best;
  bi[threadIdx.x] = idx;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (static_cast<int>(threadIdx.x) < off) {
      const float ov = bv[threadIdx.x + off];
      const int oi = bi[threadIdx.x + off];
      if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
        bv[threadIdx.x] = ov;
        bi[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *out = bi[0];
}

__half* ResidentHalf(DeviceState& st, const float* host, std::size_t n) {
  auto it = st.half_weights.find(host);
  if (it != st.half_weights.end()) return it->second;
  __half* d = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&d), n * sizeof(__half)) != hipSuccess) return nullptr;
  const std::size_t chunk = 16u << 20;  // 16 M valores por tanda
  if (st.cap_scratch < std::min(n, chunk)) {
    if (st.dscratch != nullptr) (void)hipFree(st.dscratch);
    st.dscratch = nullptr;
    st.cap_scratch = 0;
    if (hipMalloc(reinterpret_cast<void**>(&st.dscratch), std::min(n, chunk) * sizeof(float)) != hipSuccess) {
      (void)hipFree(d);
      return nullptr;
    }
    st.cap_scratch = std::min(n, chunk);
  }
  for (std::size_t off = 0; off < n; off += chunk) {
    const std::size_t m = std::min(chunk, n - off);
    if (hipMemcpy(st.dscratch, host + off, m * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipFree(d);
      return nullptr;
    }
    hipLaunchKernelGGL(ToHalfKernel, dim3((m + 255) / 256), dim3(256), 0, 0, st.dscratch, d + off, m);
  }
  if (hipDeviceSynchronize() != hipSuccess) { (void)hipFree(d); return nullptr; }
  st.stats.bytes_resident += n * sizeof(__half);
  st.half_weights.emplace(host, d);
  return d;
}

float* ResidentF32(DeviceState& st, const float* host, std::size_t n) {
  return Resident(st, st.biases, host, n);
}

struct DevLayer {
  float *sa_g, *sa_b, *qb, *kb, *vb, *ob, *ca_g, *ca_b, *cqb, *cob, *f_g, *f_b, *b1, *b2;
  __half *qw, *kw, *vw, *ow, *cqw, *cow, *fc1w, *fc2w;
  float *ck, *cv, *sk, *sv;
};

class Session final : public DecodeSession {
public:
  ~Session() override {
    for (void* p : owned_) (void)hipFree(p);
  }
  bool Init(const DecoderRef& r, int S, int capacity,
            const std::vector<const float*>& ck, const std::vector<const float*>& cv) {
    DeviceState& st = S_();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!EnsureInit(st)) return false;
    ref_ = r;
    S_len_ = S;
    dim_ = r.hidden;
    if (dim_ != 1024 || r.heads * 64 != dim_ || dim_ % 8 || r.ffn % 8) return false;
    const std::size_t d = dim_;
    emb_ = ResidentHalf(st, r.embed, static_cast<std::size_t>(r.vocab) * d);
    fg_ = ResidentF32(st, r.final_ln_g, d);
    fb_ = ResidentF32(st, r.final_ln_b, d);
    if (!emb_ || !fg_ || !fb_) return false;
    layers_.resize(r.layers);
    for (int l = 0; l < r.layers; ++l) {
      const DecoderLayerRef& s = r.layer[l];
      DevLayer& L = layers_[l];
      L.sa_g = ResidentF32(st, s.sa_ln_g, d); L.sa_b = ResidentF32(st, s.sa_ln_b, d);
      L.qw = ResidentHalf(st, s.qw, d * d); L.qb = ResidentF32(st, s.qb, d);
      L.kw = ResidentHalf(st, s.kw, d * d); L.kb = ResidentF32(st, s.kb, d);
      L.vw = ResidentHalf(st, s.vw, d * d); L.vb = ResidentF32(st, s.vb, d);
      L.ow = ResidentHalf(st, s.ow, d * d); L.ob = ResidentF32(st, s.ob, d);
      L.ca_g = ResidentF32(st, s.ca_ln_g, d); L.ca_b = ResidentF32(st, s.ca_ln_b, d);
      L.cqw = ResidentHalf(st, s.cqw, d * d); L.cqb = ResidentF32(st, s.cqb, d);
      L.cow = ResidentHalf(st, s.cow, d * d); L.cob = ResidentF32(st, s.cob, d);
      L.f_g = ResidentF32(st, s.ffn_ln_g, d); L.f_b = ResidentF32(st, s.ffn_ln_b, d);
      L.fc1w = ResidentHalf(st, s.fc1w, d * r.ffn); L.b1 = ResidentF32(st, s.fc1b, r.ffn);
      L.fc2w = ResidentHalf(st, s.fc2w, d * r.ffn); L.b2 = ResidentF32(st, s.fc2b, d);
      if (!L.sa_g || !L.sa_b || !L.qw || !L.qb || !L.kw || !L.kb || !L.vw || !L.vb || !L.ow ||
          !L.ob || !L.ca_g || !L.ca_b || !L.cqw || !L.cqb || !L.cow || !L.cob || !L.f_g ||
          !L.f_b || !L.fc1w || !L.b1 || !L.fc2w || !L.b2)
        return false;
      const std::size_t kv = static_cast<std::size_t>(S) * d;
      const std::size_t sk = static_cast<std::size_t>(capacity) * d;
      if (!Alloc(&L.ck, kv) || !Alloc(&L.cv, kv) || !Alloc(&L.sk, sk) || !Alloc(&L.sv, sk))
        return false;
      if (hipMemcpy(L.ck, ck[l], kv * 4, hipMemcpyHostToDevice) != hipSuccess ||
          hipMemcpy(L.cv, cv[l], kv * 4, hipMemcpyHostToDevice) != hipSuccess)
        return false;
    }
    if (!Alloc(&x_, d) || !Alloc(&t_, d) || !Alloc(&q_, d) || !Alloc(&ctx_, d) ||
        !Alloc(&mid_, r.ffn) || !Alloc(&logits_, r.vocab))
      return false;
    if (hipMalloc(reinterpret_cast<void**>(&tok_), sizeof(int)) != hipSuccess) return false;
    owned_.push_back(tok_);
    cap_ = capacity;
    return true;
  }

  bool Step(int token, int pos, bool want_next, int* next) override {
    DeviceState& st = S_();
    std::lock_guard<std::mutex> lock(st.mu);
    if (pos >= cap_) return false;
    const int d = dim_, heads = ref_.heads;
    const int ffn = ref_.ffn;
    const float step = -static_cast<float>(std::log(10000.0) / (d / 2 - 1));
    hipLaunchKernelGGL(EmbedKernel, dim3((d + 255) / 256), dim3(256), 0, 0, emb_, token, pos, x_, d, step);
    auto gemv = [&](auto mode, const __half* w, const float* x, const float* b, float* y, int out, int in) {
      constexpr int threads = 256;
      const int per = threads / 32;
      hipLaunchKernelGGL(GemvHalf<decltype(mode)::value>, dim3((out + per - 1) / per), dim3(threads),
                         in * sizeof(float), 0, w, x, b, y, out, in);
    };
    using M0 = std::integral_constant<int, 0>;
    using M1 = std::integral_constant<int, 1>;
    using M2 = std::integral_constant<int, 2>;
    for (int l = 0; l < ref_.layers; ++l) {
      DevLayer& L = layers_[l];
      hipLaunchKernelGGL(LayerNormKernel, dim3(1), dim3(256), 0, 0, x_, L.sa_g, L.sa_b, t_, d);
      float* kc = L.sk + static_cast<size_t>(pos) * d;
      float* vc = L.sv + static_cast<size_t>(pos) * d;
      gemv(M0{}, L.qw, t_, L.qb, q_, d, d);
      gemv(M0{}, L.kw, t_, L.kb, kc, d, d);
      gemv(M0{}, L.vw, t_, L.vb, vc, d, d);
      hipLaunchKernelGGL(AttnDecodeKernel, dim3(heads), dim3(256), (pos + 1) * sizeof(float), 0,
                         q_, L.sk, L.sv, pos + 1, d, ctx_);
      gemv(M2{}, L.ow, ctx_, L.ob, x_, d, d);
      hipLaunchKernelGGL(LayerNormKernel, dim3(1), dim3(256), 0, 0, x_, L.ca_g, L.ca_b, t_, d);
      gemv(M0{}, L.cqw, t_, L.cqb, q_, d, d);
      hipLaunchKernelGGL(AttnDecodeKernel, dim3(heads), dim3(256), S_len_ * sizeof(float), 0,
                         q_, L.ck, L.cv, S_len_, d, ctx_);
      gemv(M2{}, L.cow, ctx_, L.cob, x_, d, d);
      hipLaunchKernelGGL(LayerNormKernel, dim3(1), dim3(256), 0, 0, x_, L.f_g, L.f_b, t_, d);
      gemv(M1{}, L.fc1w, t_, L.b1, mid_, ffn, d);
      gemv(M2{}, L.fc2w, mid_, L.b2, x_, d, ffn);
    }
    if (want_next) {
      hipLaunchKernelGGL(LayerNormKernel, dim3(1), dim3(256), 0, 0, x_, fg_, fb_, t_, d);
      gemv(M0{}, emb_, t_, nullptr, logits_, ref_.vocab, d);
      hipLaunchKernelGGL(ArgmaxKernel, dim3(1), dim3(1024), 0, 0, logits_, ref_.vocab, tok_);
      if (hipMemcpy(next, tok_, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) return false;
    } else if (hipDeviceSynchronize() != hipSuccess) {
      return false;
    }
    return hipGetLastError() == hipSuccess;
  }

private:
  static DeviceState& S_() { return S(); }
  bool Alloc(float** p, std::size_t n) {
    if (hipMalloc(reinterpret_cast<void**>(p), n * sizeof(float)) != hipSuccess) return false;
    (void)hipMemset(*p, 0, n * sizeof(float));
    owned_.push_back(*p);
    return true;
  }
  DecoderRef ref_;
  int S_len_ = 0, dim_ = 0, cap_ = 0;
  __half* emb_ = nullptr;
  float *fg_ = nullptr, *fb_ = nullptr, *x_ = nullptr, *t_ = nullptr, *q_ = nullptr,
        *ctx_ = nullptr, *mid_ = nullptr, *logits_ = nullptr;
  int* tok_ = nullptr;
  std::vector<DevLayer> layers_;
  std::vector<void*> owned_;
};

}  // namespace

std::unique_ptr<DecodeSession> CreateDecodeSession(
    const DecoderRef& ref, int S, int capacity, const std::vector<const float*>& ck,
    const std::vector<const float*>& cv) {
  if (!Enabled()) return nullptr;
  if (static_cast<int>(ck.size()) != ref.layers || static_cast<int>(cv.size()) != ref.layers)
    return nullptr;
  auto s = std::make_unique<Session>();
  if (!s->Init(ref, S, capacity, ck, cv)) return nullptr;
  return s;
}

bool Attention(const float* q, int Tq, const float* k, const float* v, int Tk,
               int H, int hd, bool causal, int q_start, const float* dist,
               int left, int right, float* out) {
  if (hd != 64) return false;
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!EnsureInit(st)) return false;
  const double t0 = NowMs();
  const std::size_t dim = static_cast<std::size_t>(H) * hd;
  const std::size_t nq = static_cast<std::size_t>(Tq) * dim, nk = static_cast<std::size_t>(Tk) * dim;
  const std::size_t P = dist != nullptr ? static_cast<std::size_t>(left + right + 1) * hd : 0;
  static float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr, *dd = nullptr;
  static std::size_t cq = 0, ck = 0, cv = 0, co = 0, cd = 0;
  if (!Reserve(st, &dq, &cq, nq) || !Reserve(st, &dk, &ck, nk) ||
      !Reserve(st, &dv, &cv, nk) || !Reserve(st, &dout, &co, nq) ||
      (P != 0 && !Reserve(st, &dd, &cd, P)))
    return false;
  HIP_OK(hipMemcpy(dq, q, nq * 4, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dk, k, nk * 4, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dv, v, nk * 4, hipMemcpyHostToDevice));
  if (P != 0) HIP_OK(hipMemcpy(dd, dist, P * 4, hipMemcpyHostToDevice));
  if (left + right + 1 > 96) return false;
  hipLaunchKernelGGL(AttnFlashKernel, dim3((Tq + 15) / 16, H), dim3(256), 0, 0, dq, dk, dv, Tq, Tk,
                     static_cast<int>(dim), causal ? 1 : 0, q_start, P != 0 ? dd : nullptr, left,
                     right, dout);
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpy(out, dout, nq * 4, hipMemcpyDeviceToHost));
  st.stats.compute_ms += NowMs() - t0;
  return true;
}


Stats GetStats() {
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  return st.stats;
}

}  // namespace seamless::gpu
