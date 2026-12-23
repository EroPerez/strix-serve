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
  std::unordered_map<const void*, __half*> half_weights;  // fp16 (clave: puntero del host)
  __half* xhalf = nullptr; std::size_t cap_xh = 0;           // activaciones fp16 (GEMM fp16)
  float* wscratch = nullptr; std::size_t cap_w = 0;       // pesos fp16 -> fp32 para hipBLAS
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

void ReleaseAll() {
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  for (auto& [h, d] : st.half_weights) (void)hipFree(d);
  st.half_weights.clear();
  for (auto& [h, d] : st.weights) (void)hipFree(d);
  for (auto& [h, d] : st.biases) (void)hipFree(d);
  st.weights.clear();
  st.biases.clear();
  if (st.xhalf != nullptr) (void)hipFree(st.xhalf);
  st.xhalf = nullptr; st.cap_xh = 0;
  if (st.wscratch != nullptr) (void)hipFree(st.wscratch);
  st.wscratch = nullptr; st.cap_w = 0;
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

// Lote de hasta 16 haces: y[b, row] = dot(w[row, :], x[b, :]) (+ bias). El peso se
// lee una sola vez para todos los haces. x se lee de memoria global (L2).
// mode: 0 = guardar, 1 = ReLU, 2 = sumar a y.
template <int MODE, int NB>
__global__ void GemvHalfB(const __half* __restrict__ w, const float* __restrict__ x,
                          const float* __restrict__ bias, float* __restrict__ y,
                          int out, int in, int B, int lds) {
  extern __shared__ float xs[];
  if (lds)  // x [B, in] a LDS: cada onda lo reutiliza para todas sus filas
    for (int i = threadIdx.x; i < B * in; i += blockDim.x) xs[i] = x[i];
  if (lds) __syncthreads();
  const float* xsrc = lds ? xs : x;
  const int lane = threadIdx.x % warpSize;
  const int waves = blockDim.x / warpSize;
  const int row = blockIdx.x * waves + threadIdx.x / warpSize;
  if (row >= out) return;
  const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * in);
  float acc[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) acc[b] = 0.0f;
  const int n8 = in / 8;
  for (int i = lane; i < n8; i += warpSize) {
    const uint4 v = wr[i];
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    float wf[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(h2[k]);
      wf[2 * k] = f.x; wf[2 * k + 1] = f.y;
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (b >= B) break;
      const float4* xp = reinterpret_cast<const float4*>(xsrc + static_cast<size_t>(b) * in + i * 8);
      const float4 a = xp[0], c = xp[1];
      acc[b] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w +
                wf[4] * c.x + wf[5] * c.y + wf[6] * c.z + wf[7] * c.w;
    }
  }
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    if (b >= B) break;
    float a = acc[b];
    for (int off = warpSize / 2; off > 0; off >>= 1) a += __shfl_down(a, off);
    if (lane == 0) {
      float r = a + (bias != nullptr ? bias[row] : 0.0f);
      if (MODE == 1) r = r > 0.0f ? r : 0.0f;
      float* yp = y + static_cast<size_t>(b) * out + row;
      if (MODE == 2) r += *yp;
      *yp = r;
    }
  }
}

template <int MODE>
void LaunchGemvB(const __half* w, const float* x, const float* bias, float* y, int out, int in, int B) {
  const dim3 grid((out + 7) / 8), blk(256);
  const std::size_t bytes = static_cast<std::size_t>(B) * in * sizeof(float);
  const int lds = bytes <= 32768 ? 1 : 0;
  const std::size_t sh = lds ? bytes : 0;
  if (B <= 1) hipLaunchKernelGGL((GemvHalfB<MODE, 1>), grid, blk, sh, 0, w, x, bias, y, out, in, B, lds);
  else if (B <= 2) hipLaunchKernelGGL((GemvHalfB<MODE, 2>), grid, blk, sh, 0, w, x, bias, y, out, in, B, lds);
  else if (B <= 4) hipLaunchKernelGGL((GemvHalfB<MODE, 4>), grid, blk, sh, 0, w, x, bias, y, out, in, B, lds);
  else if (B <= 8) hipLaunchKernelGGL((GemvHalfB<MODE, 8>), grid, blk, sh, 0, w, x, bias, y, out, in, B, lds);
  else hipLaunchKernelGGL((GemvHalfB<MODE, 16>), grid, blk, sh, 0, w, x, bias, y, out, in, B, lds);
}

// x[r] = emb[tokens[r]] * sqrt(dim) + sinusoide(r + 1)
__global__ void EmbedRowsKernel(const __half* __restrict__ emb, const int* __restrict__ tokens,
                                float* __restrict__ x, int dim, float step) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  const int half = dim / 2;
  if (i >= dim) return;
  const float scale = sqrtf(static_cast<float>(dim));
  float v = __half2float(emb[static_cast<size_t>(tokens[r]) * dim + i]) * scale;
  const int f = i < half ? i : i - half;
  const float angle = static_cast<float>(r + 1) * expf(static_cast<float>(f) * step);
  v += i < half ? sinf(angle) : cosf(angle);
  x[static_cast<size_t>(r) * dim + i] = v;
}

// x[b] = emb[tokens[b]] * sqrt(dim) + sinusoide(pos + 1)
__global__ void EmbedBatchKernel(const __half* __restrict__ emb, const int* __restrict__ tokens,
                                 int pos, float* __restrict__ x, int dim, float step) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  const int half = dim / 2;
  if (i >= dim) return;
  const float scale = sqrtf(static_cast<float>(dim));
  float v = __half2float(emb[static_cast<size_t>(tokens[b]) * dim + i]) * scale;
  const int f = i < half ? i : i - half;
  const float angle = static_cast<float>(pos + 1) * expf(static_cast<float>(f) * step);
  v += i < half ? sinf(angle) : cosf(angle);
  x[static_cast<size_t>(b) * dim + i] = v;
}

// dst[b, 0:n] = src[parent[b], 0:n]  (n = len * dim), por haz; bs = salto entre haces
__global__ void GatherCacheKernel(const float* __restrict__ src, float* __restrict__ dst,
                                  const int* __restrict__ parent, size_t n, size_t bs) {
  const int b = blockIdx.y;
  const float* s = src + static_cast<size_t>(parent[b]) * bs;
  float* d = dst + static_cast<size_t>(b) * bs;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<size_t>(gridDim.x) * blockDim.x)
    d[i] = s[i];
}

// Top-K en dos fases. Fase 1 (TopKPartKernel, NPART bloques por haz): cada bloque
// recorre su trozo del vocabulario y guarda su maximo, su suma de exp(v - maximo) y sus
// K mayores logits. Fase 2 (TopKMergeKernel, un bloque por haz): une los trozos.
// Empates: indice menor primero.
constexpr int kTopParts = 16;

__global__ void __launch_bounds__(256)
TopKPartKernel(const float* __restrict__ logits, int vocab, int K, float* __restrict__ pv,
               int* __restrict__ pi, float* __restrict__ pmx, double* __restrict__ psum) {
  constexpr int MK = 16;
  __shared__ float sv[256];
  __shared__ int si[256];
  __shared__ double sd[256];
  __shared__ float red[256];
  const int beam = blockIdx.y, part = blockIdx.x, tid = threadIdx.x;
  const float* lg = logits + static_cast<size_t>(beam) * vocab;
  const int per = (vocab + kTopParts - 1) / kTopParts;
  const int lo = part * per, hi = min(vocab, lo + per);
  float mx = -INFINITY;
  for (int i = lo + tid; i < hi; i += 256) mx = fmaxf(mx, lg[i]);
  red[tid] = mx;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
    __syncthreads();
  }
  mx = red[0];
  __syncthreads();
  double sum = 0.0;
  for (int i = lo + tid; i < hi; i += 256) sum += exp(static_cast<double>(lg[i] - mx));
  sd[tid] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sd[tid] += sd[tid + off];
    __syncthreads();
  }
  const int slot = beam * kTopParts + part;
  if (tid == 0) { pmx[slot] = mx; psum[slot] = sd[0]; }
  float tv[MK];
  int ti[MK];
  int cnt = 0;
  for (int i = lo + tid; i < hi; i += 256) {
    const float v = lg[i];
    if (cnt == K && v <= tv[K - 1]) continue;
    int p = cnt < K ? cnt : K - 1;
    while (p > 0 && tv[p - 1] < v) { if (p < K) { tv[p] = tv[p - 1]; ti[p] = ti[p - 1]; } --p; }
    tv[p] = v; ti[p] = i;
    if (cnt < K) ++cnt;
  }
  int head = 0;
  for (int k = 0; k < K; ++k) {
    const float bv = head < cnt ? tv[head] : -INFINITY;
    const int bi = head < cnt ? ti[head] : 0x7fffffff;
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) {
        const float ov = sv[tid + off]; const int oi = si[tid + off];
        if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
      }
      __syncthreads();
    }
    const float wv = sv[0]; const int wi = si[0];
    if (tid == 0) { pv[slot * K + k] = wv; pi[slot * K + k] = wi; }
    if (bi == wi && head < cnt) ++head;
    __syncthreads();
  }
}

__global__ void TopKMergeKernel(int K, const float* __restrict__ pv, const int* __restrict__ pi,
                                const float* __restrict__ pmx, const double* __restrict__ psum,
                                float* __restrict__ lp, int* __restrict__ ids) {
  if (threadIdx.x != 0) return;
  const int beam = blockIdx.x;
  float mx = -INFINITY;
  for (int p = 0; p < kTopParts; ++p) mx = fmaxf(mx, pmx[beam * kTopParts + p]);
  double sum = 0.0;
  for (int p = 0; p < kTopParts; ++p)
    sum += psum[beam * kTopParts + p] * exp(static_cast<double>(pmx[beam * kTopParts + p] - mx));
  const float lse = mx + static_cast<float>(log(sum));
  int head[kTopParts];
  for (int p = 0; p < kTopParts; ++p) head[p] = 0;
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bp = 0;
    for (int p = 0; p < kTopParts; ++p) {
      if (head[p] >= K) continue;
      const int slot = (beam * kTopParts + p) * K + head[p];
      const float v = pv[slot];
      const int i = pi[slot];
      if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; bp = p; }
    }
    ++head[bp];
    lp[beam * K + k] = bv - lse;
    ids[beam * K + k] = bi;
  }
}

// dst[b * bs + pos * dim + i] = src[b * dim + i]
__global__ void ScatterRowKernel(const float* __restrict__ src, float* __restrict__ dst, int pos,
                                 int dim, size_t bs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < dim) dst[static_cast<size_t>(blockIdx.y) * bs + static_cast<size_t>(pos) * dim + i] =
      src[static_cast<size_t>(blockIdx.y) * dim + i];
}

__global__ void LayerNormKernel(const float* __restrict__ x_, const float* __restrict__ g,
                                const float* __restrict__ b, float* __restrict__ y_, int dim) {
  __shared__ float red[2][32];
  const float* x = x_ + static_cast<size_t>(blockIdx.x) * dim;  // una fila por bloque
  float* y = y_ + static_cast<size_t>(blockIdx.x) * dim;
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
                                 float* __restrict__ out_, size_t kstride = 0) {
  extern __shared__ float sc[];  // len
  // blockIdx.y = haz: q/out [B, dim]; K/V desplazadas kstride por haz (0 = compartidas)
  q += static_cast<size_t>(blockIdx.y) * dim;
  K += static_cast<size_t>(blockIdx.y) * kstride;
  V += static_cast<size_t>(blockIdx.y) * kstride;
  float* out = out_ + static_cast<size_t>(blockIdx.y) * dim;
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

// Q8_0 (bloques de 34 bytes: escala fp16 + 32 int8) a fp16.
__global__ void Q8ToHalfKernel(const uint8_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint8_t* blk = src + (i / 32) * 34;
  const unsigned short hs = static_cast<unsigned short>(blk[0] | (blk[1] << 8));
  __half sh;
  *reinterpret_cast<unsigned short*>(&sh) = hs;
  dst[i] = __float2half(__half2float(sh) * static_cast<float>(static_cast<signed char>(blk[2 + i % 32])));
}

__global__ void HalfToFloatKernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

// Pesos fp16 en la GPU: desde fp16 crudo (copia directa) o desde float32.
__half* ResidentHalfW(DeviceState& st, const Weight& w, std::size_t n) {
  if (w.q8 != nullptr) {
    auto it = st.half_weights.find(w.q8);
    if (it != st.half_weights.end()) return it->second;
    if (n % 32 != 0) return nullptr;
    __half* d = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&d), n * sizeof(__half)) != hipSuccess) return nullptr;
    const std::size_t chunk = 16u << 20;  // elementos por tanda (multiplo de 32)
    uint8_t* tmp = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&tmp), chunk / 32 * 34) != hipSuccess) { (void)hipFree(d); return nullptr; }
    bool ok = true;
    for (std::size_t off = 0; ok && off < n; off += chunk) {
      const std::size_t m = std::min(chunk, n - off);
      ok = hipMemcpy(tmp, w.q8 + off / 32 * 34, m / 32 * 34, hipMemcpyHostToDevice) == hipSuccess;
      if (ok) hipLaunchKernelGGL(Q8ToHalfKernel, dim3((m + 255) / 256), dim3(256), 0, 0, tmp, d + off, m);
      if (ok) ok = hipDeviceSynchronize() == hipSuccess;  // tmp se reutiliza
    }
    (void)hipFree(tmp);
    if (!ok) { (void)hipFree(d); return nullptr; }
    st.stats.bytes_resident += n * sizeof(__half);
    st.half_weights.emplace(w.q8, d);
    return d;
  }
  if (w.h16 == nullptr) return ResidentHalf(st, w.f32, n);
  auto it = st.half_weights.find(w.h16);
  if (it != st.half_weights.end()) return it->second;
  __half* d = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&d), n * sizeof(__half)) != hipSuccess) return nullptr;
  const std::size_t chunk = 16u << 20;
  for (std::size_t off = 0; off < n; off += chunk) {
    const std::size_t m = std::min(chunk, n - off);
    if (hipMemcpy(d + off, w.h16 + off, m * sizeof(__half), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipFree(d);
      return nullptr;
    }
  }
  st.stats.bytes_resident += n * sizeof(__half);
  st.half_weights.emplace(w.h16, d);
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
            const std::vector<const float*>& ck, const std::vector<const float*>& cv,
            const Session* share = nullptr) {
    DeviceState& st = S_();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!EnsureInit(st)) return false;
    ref_ = r;
    S_len_ = S;
    dim_ = r.hidden;
    if (dim_ != 1024 || r.heads * 64 != dim_ || dim_ % 8 || r.ffn % 8) return false;
    const std::size_t d = dim_;
    emb_ = ResidentHalfW(st, r.embed, static_cast<std::size_t>(r.vocab) * d);
    fg_ = ResidentF32(st, r.final_ln_g, d);
    fb_ = ResidentF32(st, r.final_ln_b, d);
    if (!emb_ || !fg_ || !fb_) return false;
    layers_.resize(r.layers);
    for (int l = 0; l < r.layers; ++l) {
      const DecoderLayerRef& s = r.layer[l];
      DevLayer& L = layers_[l];
      L.sa_g = ResidentF32(st, s.sa_ln_g, d); L.sa_b = ResidentF32(st, s.sa_ln_b, d);
      L.qw = ResidentHalfW(st, s.qw, d * d); L.qb = ResidentF32(st, s.qb, d);
      L.kw = ResidentHalfW(st, s.kw, d * d); L.kb = ResidentF32(st, s.kb, d);
      L.vw = ResidentHalfW(st, s.vw, d * d); L.vb = ResidentF32(st, s.vb, d);
      L.ow = ResidentHalfW(st, s.ow, d * d); L.ob = ResidentF32(st, s.ob, d);
      L.ca_g = ResidentF32(st, s.ca_ln_g, d); L.ca_b = ResidentF32(st, s.ca_ln_b, d);
      L.cqw = ResidentHalfW(st, s.cqw, d * d); L.cqb = ResidentF32(st, s.cqb, d);
      L.cow = ResidentHalfW(st, s.cow, d * d); L.cob = ResidentF32(st, s.cob, d);
      L.f_g = ResidentF32(st, s.ffn_ln_g, d); L.f_b = ResidentF32(st, s.ffn_ln_b, d);
      L.fc1w = ResidentHalfW(st, s.fc1w, d * r.ffn); L.b1 = ResidentF32(st, s.fc1b, r.ffn);
      L.fc2w = ResidentHalfW(st, s.fc2w, d * r.ffn); L.b2 = ResidentF32(st, s.fc2b, d);
      if (!L.sa_g || !L.sa_b || !L.qw || !L.qb || !L.kw || !L.kb || !L.vw || !L.vb || !L.ow ||
          !L.ob || !L.ca_g || !L.ca_b || !L.cqw || !L.cqb || !L.cow || !L.cob || !L.f_g ||
          !L.f_b || !L.fc1w || !L.b1 || !L.fc2w || !L.b2)
        return false;
      const std::size_t kv = static_cast<std::size_t>(S) * d;
      const std::size_t sk = static_cast<std::size_t>(capacity) * d;
      if (!Alloc(&L.sk, sk) || !Alloc(&L.sv, sk)) return false;
      if (share != nullptr) {  // K/V cruzados del primer haz (no son nuestros)
        L.ck = share->layers_[l].ck;
        L.cv = share->layers_[l].cv;
      } else {
        if (!Alloc(&L.ck, kv) || !Alloc(&L.cv, kv)) return false;
        if (hipMemcpy(L.ck, ck[l], kv * 4, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(L.cv, cv[l], kv * 4, hipMemcpyHostToDevice) != hipSuccess)
          return false;
      }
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
    if (!Compute(token, pos, want_next)) return false;
    if (want_next) {
      hipLaunchKernelGGL(ArgmaxKernel, dim3(1), dim3(1024), 0, 0, logits_, ref_.vocab, tok_);
      if (hipMemcpy(next, tok_, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) return false;
    } else if (hipDeviceSynchronize() != hipSuccess) {
      return false;
    }
    return hipGetLastError() == hipSuccess;
  }

  bool StepLogits(int token, int pos, float* host_logits) override {
    DeviceState& st = S_();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!Compute(token, pos, true)) return false;
    if (hipMemcpy(host_logits, logits_, static_cast<size_t>(ref_.vocab) * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess)
      return false;
    return hipGetLastError() == hipSuccess;
  }

  bool CopySelfCacheFrom(const DecodeSession& src, int len) override {
    const Session* o = dynamic_cast<const Session*>(&src);
    if (o == nullptr || o->layers_.size() != layers_.size() || len > cap_ || len > o->cap_)
      return false;
    DeviceState& st = S_();
    std::lock_guard<std::mutex> lock(st.mu);
    const size_t bytes = static_cast<size_t>(len) * dim_ * sizeof(float);
    for (size_t l = 0; l < layers_.size(); ++l) {
      if (hipMemcpyAsync(layers_[l].sk, o->layers_[l].sk, bytes, hipMemcpyDeviceToDevice, 0) != hipSuccess ||
          hipMemcpyAsync(layers_[l].sv, o->layers_[l].sv, bytes, hipMemcpyDeviceToDevice, 0) != hipSuccess)
        return false;
    }
    return true;
  }

  // Encola todos los kernels de un paso (con lm_head si `lm`). Mantener st.mu.
  bool Compute(int token, int pos, bool lm) {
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
                         q_, L.sk, L.sv, pos + 1, d, ctx_, static_cast<size_t>(0));
      gemv(M2{}, L.ow, ctx_, L.ob, x_, d, d);
      hipLaunchKernelGGL(LayerNormKernel, dim3(1), dim3(256), 0, 0, x_, L.ca_g, L.ca_b, t_, d);
      gemv(M0{}, L.cqw, t_, L.cqb, q_, d, d);
      hipLaunchKernelGGL(AttnDecodeKernel, dim3(heads), dim3(256), S_len_ * sizeof(float), 0,
                         q_, L.ck, L.cv, S_len_, d, ctx_, static_cast<size_t>(0));
      gemv(M2{}, L.cow, ctx_, L.cob, x_, d, d);
      hipLaunchKernelGGL(LayerNormKernel, dim3(1), dim3(256), 0, 0, x_, L.f_g, L.f_b, t_, d);
      gemv(M1{}, L.fc1w, t_, L.b1, mid_, ffn, d);
      gemv(M2{}, L.fc2w, mid_, L.b2, x_, d, ffn);
    }
    if (lm) {
      hipLaunchKernelGGL(LayerNormKernel, dim3(1), dim3(256), 0, 0, x_, fg_, fb_, t_, d);
      gemv(M0{}, emb_, t_, nullptr, logits_, ref_.vocab, d);
    }
    return true;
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


// Todos los haces de la busqueda en un solo paso: los pesos se leen una vez por
// paso (GemvHalfB) y las caches de autoatencion de los haces viven en dos
// buffers [B, capacity, dim] que se intercambian al reordenar los padres.
class BatchSession final : public BatchDecodeSession {
public:
  ~BatchSession() override {
    for (void* p : owned_) (void)hipFree(p);
  }
  bool Init(const DecoderRef& r, int S, int capacity, int B,
            const std::vector<const float*>& ck, const std::vector<const float*>& cv) {
    DeviceState& st = S_();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!EnsureInit(st)) return false;
    ref_ = r; S_len_ = S; dim_ = r.hidden; B_ = B; cap_ = capacity;
    if (B < 1 || B > 16 || dim_ != 1024 || r.heads * 64 != dim_ || dim_ % 8 || r.ffn % 8) return false;
    const std::size_t d = dim_;
    emb_ = ResidentHalfW(st, r.embed, static_cast<std::size_t>(r.vocab) * d);
    fg_ = ResidentF32(st, r.final_ln_g, d);
    fb_ = ResidentF32(st, r.final_ln_b, d);
    if (!emb_ || !fg_ || !fb_) return false;
    layers_.resize(r.layers);
    for (int l = 0; l < r.layers; ++l) {
      const DecoderLayerRef& s = r.layer[l];
      DevLayer& L = layers_[l];
      L.sa_g = ResidentF32(st, s.sa_ln_g, d); L.sa_b = ResidentF32(st, s.sa_ln_b, d);
      L.qw = ResidentHalfW(st, s.qw, d * d); L.qb = ResidentF32(st, s.qb, d);
      L.kw = ResidentHalfW(st, s.kw, d * d); L.kb = ResidentF32(st, s.kb, d);
      L.vw = ResidentHalfW(st, s.vw, d * d); L.vb = ResidentF32(st, s.vb, d);
      L.ow = ResidentHalfW(st, s.ow, d * d); L.ob = ResidentF32(st, s.ob, d);
      L.ca_g = ResidentF32(st, s.ca_ln_g, d); L.ca_b = ResidentF32(st, s.ca_ln_b, d);
      L.cqw = ResidentHalfW(st, s.cqw, d * d); L.cqb = ResidentF32(st, s.cqb, d);
      L.cow = ResidentHalfW(st, s.cow, d * d); L.cob = ResidentF32(st, s.cob, d);
      L.f_g = ResidentF32(st, s.ffn_ln_g, d); L.f_b = ResidentF32(st, s.ffn_ln_b, d);
      L.fc1w = ResidentHalfW(st, s.fc1w, d * r.ffn); L.b1 = ResidentF32(st, s.fc1b, r.ffn);
      L.fc2w = ResidentHalfW(st, s.fc2w, d * r.ffn); L.b2 = ResidentF32(st, s.fc2b, d);
      if (!L.sa_g || !L.sa_b || !L.qw || !L.qb || !L.kw || !L.kb || !L.vw || !L.vb || !L.ow ||
          !L.ob || !L.ca_g || !L.ca_b || !L.cqw || !L.cqb || !L.cow || !L.cob || !L.f_g ||
          !L.f_b || !L.fc1w || !L.b1 || !L.fc2w || !L.b2)
        return false;
      const std::size_t kv = static_cast<std::size_t>(S) * d;
      const std::size_t sk = static_cast<std::size_t>(B) * capacity * d;
      if (!Alloc(&L.sk, sk) || !Alloc(&L.sv, sk) || !Alloc(&L.ck, kv) || !Alloc(&L.cv, kv))
        return false;
      float *a = nullptr, *b = nullptr;
      if (!Alloc(&a, sk) || !Alloc(&b, sk)) return false;
      alt_k_.push_back(a); alt_v_.push_back(b);
      if (hipMemcpy(L.ck, ck[l], kv * 4, hipMemcpyHostToDevice) != hipSuccess ||
          hipMemcpy(L.cv, cv[l], kv * 4, hipMemcpyHostToDevice) != hipSuccess)
        return false;
    }
    const std::size_t Bd = static_cast<std::size_t>(B) * d;
    if (!Alloc(&x_, Bd) || !Alloc(&t_, Bd) || !Alloc(&q_, Bd) || !Alloc(&ctx_, Bd) ||
        !Alloc(&mid_, static_cast<std::size_t>(B) * r.ffn) ||
        !Alloc(&logits_, static_cast<std::size_t>(B) * r.vocab))
      return false;
    if (hipMalloc(reinterpret_cast<void**>(&tok_), 2 * 16 * sizeof(int)) != hipSuccess) return false;
    owned_.push_back(tok_);
    if (!Alloc(&tk_lp_, 16 * 16) || hipMalloc(reinterpret_cast<void**>(&tk_id_), 16 * 16 * sizeof(int)) != hipSuccess)
      return false;
    owned_.push_back(tk_id_);
    if (!Alloc(&tk_pv_, 16 * kTopParts * 16) || !Alloc(&tk_pmx_, 16 * kTopParts) ||
        hipMalloc(reinterpret_cast<void**>(&tk_pi_), 16 * kTopParts * 16 * sizeof(int)) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&tk_psum_), 16 * kTopParts * sizeof(double)) != hipSuccess)
      return false;
    owned_.push_back(tk_pi_);
    owned_.push_back(tk_psum_);
    return true;
  }

  bool Step(const int* tokens, const int* parent, int pos, int K, std::vector<float>* lp_out,
            std::vector<int>* id_out) override {
    if (K < 1 || K > 16) return false;
    DeviceState& st = S_();
    std::lock_guard<std::mutex> lock(st.mu);
    if (pos >= cap_) return false;
    const int d = dim_, heads = ref_.heads, ffn = ref_.ffn, B = B_;
    // tokens y padres al dispositivo
    int h[32];
    for (int b = 0; b < B; ++b) { h[b] = tokens[b]; h[16 + b] = parent != nullptr ? parent[b] : b; }
    if (hipMemcpyAsync(tok_, h, sizeof(h), hipMemcpyHostToDevice, 0) != hipSuccess) return false;
    const std::size_t bs = static_cast<std::size_t>(cap_) * d;
    if (parent != nullptr && pos > 0) {
      for (int l = 0; l < ref_.layers; ++l) {
        DevLayer& L = layers_[l];
        const std::size_t n = static_cast<std::size_t>(pos) * d;
        hipLaunchKernelGGL(GatherCacheKernel, dim3(64, B), dim3(256), 0, 0, L.sk, alt_k_[l],
                           tok_ + 16, n, bs);
        hipLaunchKernelGGL(GatherCacheKernel, dim3(64, B), dim3(256), 0, 0, L.sv, alt_v_[l],
                           tok_ + 16, n, bs);
        std::swap(L.sk, alt_k_[l]);
        std::swap(L.sv, alt_v_[l]);
      }
    }
    const float stepf = -static_cast<float>(std::log(10000.0) / (d / 2 - 1));
    hipLaunchKernelGGL(EmbedBatchKernel, dim3((d + 255) / 256, B), dim3(256), 0, 0, emb_, tok_, pos,
                       x_, d, stepf);
    auto gemv = [&](auto mode, const __half* w, const float* x, const float* bias, float* y,
                    int out, int in) {
      constexpr int threads = 256;
      const int per = threads / 32;
      (void)per; (void)threads;
      LaunchGemvB<decltype(mode)::value>(w, x, bias, y, out, in, B);
    };
    using M0 = std::integral_constant<int, 0>;
    using M1 = std::integral_constant<int, 1>;
    using M2 = std::integral_constant<int, 2>;
    // K/V de este paso: se escriben fila a fila en la cache de cada haz
    for (int l = 0; l < ref_.layers; ++l) {
      DevLayer& L = layers_[l];
      hipLaunchKernelGGL(LayerNormKernel, dim3(B), dim3(256), 0, 0, x_, L.sa_g, L.sa_b, t_, d);
      gemv(M0{}, L.qw, t_, L.qb, q_, d, d);
      gemv(M0{}, L.kw, t_, L.kb, ctx_, d, d);     // k/v temporales [B, d]
      gemv(M0{}, L.vw, t_, L.vb, mid_, d, d);
      hipLaunchKernelGGL(ScatterRowKernel, dim3((d + 255) / 256, B), dim3(256), 0, 0, ctx_, L.sk,
                         pos, d, bs);
      hipLaunchKernelGGL(ScatterRowKernel, dim3((d + 255) / 256, B), dim3(256), 0, 0, mid_, L.sv,
                         pos, d, bs);
      hipLaunchKernelGGL(AttnDecodeKernel, dim3(heads, B), dim3(256), (pos + 1) * sizeof(float), 0,
                         q_, L.sk, L.sv, pos + 1, d, ctx_, bs);
      gemv(M2{}, L.ow, ctx_, L.ob, x_, d, d);
      hipLaunchKernelGGL(LayerNormKernel, dim3(B), dim3(256), 0, 0, x_, L.ca_g, L.ca_b, t_, d);
      gemv(M0{}, L.cqw, t_, L.cqb, q_, d, d);
      hipLaunchKernelGGL(AttnDecodeKernel, dim3(heads, B), dim3(256), S_len_ * sizeof(float), 0,
                         q_, L.ck, L.cv, S_len_, d, ctx_, static_cast<size_t>(0));
      gemv(M2{}, L.cow, ctx_, L.cob, x_, d, d);
      hipLaunchKernelGGL(LayerNormKernel, dim3(B), dim3(256), 0, 0, x_, L.f_g, L.f_b, t_, d);
      gemv(M1{}, L.fc1w, t_, L.b1, mid_, ffn, d);
      gemv(M2{}, L.fc2w, mid_, L.b2, x_, d, ffn);
    }
    hipLaunchKernelGGL(LayerNormKernel, dim3(B), dim3(256), 0, 0, x_, fg_, fb_, t_, d);
    gemv(M0{}, emb_, t_, nullptr, logits_, ref_.vocab, d);
    hipLaunchKernelGGL(TopKPartKernel, dim3(kTopParts, B), dim3(256), 0, 0, logits_, ref_.vocab, K,
                       tk_pv_, tk_pi_, tk_pmx_, tk_psum_);
    hipLaunchKernelGGL(TopKMergeKernel, dim3(B), dim3(32), 0, 0, K, tk_pv_, tk_pi_, tk_pmx_, tk_psum_,
                       tk_lp_, tk_id_);
    lp_out->resize(static_cast<std::size_t>(B) * K);
    id_out->resize(static_cast<std::size_t>(B) * K);
    if (hipMemcpy(lp_out->data(), tk_lp_, lp_out->size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(id_out->data(), tk_id_, id_out->size() * sizeof(int), hipMemcpyDeviceToHost) != hipSuccess)
      return false;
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
  int S_len_ = 0, dim_ = 0, cap_ = 0, B_ = 0;
  __half* emb_ = nullptr;
  float *fg_ = nullptr, *fb_ = nullptr, *x_ = nullptr, *t_ = nullptr, *q_ = nullptr,
        *ctx_ = nullptr, *mid_ = nullptr, *logits_ = nullptr;
  int *tok_ = nullptr, *tk_id_ = nullptr, *tk_pi_ = nullptr;
  float *tk_lp_ = nullptr, *tk_pv_ = nullptr, *tk_pmx_ = nullptr;
  double* tk_psum_ = nullptr;
  std::vector<DevLayer> layers_;
  std::vector<float*> alt_k_, alt_v_;
  std::vector<void*> owned_;
};

}  // namespace


bool Linear(const float* x, int rows, const Weight& w, const float* bias,
            int out, int in, float* y) {
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!EnsureInit(st)) return false;
  const double t0 = NowMs();
  const std::size_t nw = static_cast<std::size_t>(out) * in;
  const float* dw = nullptr;
  const __half* dh = nullptr;
  if (w.half()) {
    dh = ResidentHalfW(st, w, nw);
    if (dh == nullptr) return st.ok = false;
    if ((rows > 64 || in % 8 != 0)) {  // hipBLAS fp32: convertir el peso a una zona temporal
      if (!Reserve(st, &st.wscratch, &st.cap_w, nw)) return false;
      hipLaunchKernelGGL(HalfToFloatKernel, dim3((nw + 255) / 256), dim3(256), 0, 0, dh,
                         st.wscratch, nw);
      dw = st.wscratch;
    }
  } else {
    dw = Resident(st, st.weights, w.f32, nw);
    if (dw == nullptr) return st.ok = false;
  }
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
  if (dh != nullptr && dw == nullptr && rows > 1) {
    // pocas filas: GEMV por lotes de 16 (el peso fp16 se lee una vez por lote)
    const int threads = 256, per_block = threads / 32;
    for (int r0 = 0; r0 < rows; r0 += 16) {
      const int nb = std::min(16, rows - r0);
      (void)per_block; (void)threads;
      LaunchGemvB<0>(dh, st.dx + static_cast<std::size_t>(r0) * in, db,
                     st.dy + static_cast<std::size_t>(r0) * out, out, in, nb);
    }
  } else if (rows == 1) {
    const int threads = 256;
    const int wave_size = [] { int v = 32; (void)hipDeviceGetAttribute(&v, hipDeviceAttributeWarpSize, 0); return v; }();
    const int per_block = threads / wave_size;
    if (dw == nullptr) {
      hipLaunchKernelGGL(GemvHalf<0>, dim3((out + per_block - 1) / per_block), dim3(threads),
                         static_cast<std::size_t>(in) * sizeof(float), 0, dh, st.dx, db, st.dy, out, in);
    } else {
      hipLaunchKernelGGL(GemvKernel, dim3((out + per_block - 1) / per_block),
                         dim3(threads), 0, 0, dw, st.dx, db, st.dy, out, in);
    }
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


std::vector<std::unique_ptr<DecodeSession>> CreateBeamSessions(
    const DecoderRef& ref, int S, int capacity, const std::vector<const float*>& ck,
    const std::vector<const float*>& cv, int count) {
  std::vector<std::unique_ptr<DecodeSession>> out;
  if (!Enabled() || count <= 0 || static_cast<int>(ck.size()) != ref.layers ||
      static_cast<int>(cv.size()) != ref.layers)
    return out;
  auto first = std::make_unique<Session>();
  if (!first->Init(ref, S, capacity, ck, cv)) return out;
  const Session* owner = first.get();
  out.push_back(std::move(first));
  for (int i = 1; i < count; ++i) {
    auto s = std::make_unique<Session>();
    if (!s->Init(ref, S, capacity, ck, cv, owner)) { out.clear(); return out; }
    out.push_back(std::move(s));
  }
  return out;
}

std::unique_ptr<BatchDecodeSession> CreateBatchSession(
    const DecoderRef& ref, int S, int capacity, int B, const std::vector<const float*>& ck,
    const std::vector<const float*>& cv) {
  if (!Enabled() || static_cast<int>(ck.size()) != ref.layers ||
      static_cast<int>(cv.size()) != ref.layers)
    return nullptr;
  auto s = std::make_unique<BatchSession>();
  if (!s->Init(ref, S, capacity, B, ck, cv)) return nullptr;
  return s;
}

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


// ---------------------------------------------------------------------------
// Vocoder HiFi-GAN (convoluciones directas, disposicion [tiempo, canales])
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float Leaky(float x, float s) { return x > 0.0f ? x : x * s; }

// out[t, co] = epilogo(bias[co] + sum_{ci,k} in[t*stride - pad + k*dil, ci] * w[co, ci*K + k]).
// in_slope / out_slope: LeakyReLU en la entrada / salida (1 = ninguna); add: se
// suma a la salida; do_tanh: tanh final.
constexpr int kCob = 8;
__global__ void ConvDirectKernel(const float* __restrict__ in, const float* __restrict__ w,
                                 const float* __restrict__ bias, float* __restrict__ out,
                                 const float* __restrict__ add, int T, int Tout, int cin, int cout,
                                 int K, int stride, int pad, int dil, float in_slope,
                                 float out_slope, int do_tanh) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int co0 = blockIdx.y * kCob;
  if (t >= Tout) return;
  float acc[kCob];
#pragma unroll
  for (int j = 0; j < kCob; ++j) acc[j] = (co0 + j < cout) ? bias[co0 + j] : 0.0f;
  const int kin = cin * K;
  for (int k = 0; k < K; ++k) {
    const int p = t * stride - pad + k * dil;
    if (p < 0 || p >= T) continue;
    const float* xp = in + static_cast<size_t>(p) * cin;
    for (int ci = 0; ci < cin; ++ci) {
      const float x = Leaky(xp[ci], in_slope);
#pragma unroll
      for (int j = 0; j < kCob; ++j)
        if (co0 + j < cout) acc[j] += x * w[static_cast<size_t>(co0 + j) * kin + ci * K + k];
    }
  }
#pragma unroll
  for (int j = 0; j < kCob; ++j) {
    if (co0 + j >= cout) continue;
    float v = Leaky(acc[j], out_slope);
    const size_t o = static_cast<size_t>(t) * cout + co0 + j;
    if (add != nullptr) v += add[o];
    out[o] = do_tanh ? tanhf(v) : v;
  }
}

// ConvTranspose1d como suma por salida. w [cout * K, cin].
__global__ void ConvTransposeKernel(const float* __restrict__ in, const float* __restrict__ w,
                                    const float* __restrict__ bias, float* __restrict__ out,
                                    int T, int Tout, int cin, int cout, int K, int stride,
                                    int pad, float in_slope) {
  const int to = blockIdx.x * blockDim.x + threadIdx.x;
  const int co0 = blockIdx.y * kCob;
  if (to >= Tout) return;
  float acc[kCob];
#pragma unroll
  for (int j = 0; j < kCob; ++j) acc[j] = (co0 + j < cout) ? bias[co0 + j] : 0.0f;
  for (int k = 0; k < K; ++k) {
    const int num = to + pad - k;
    if (num < 0 || num % stride != 0) continue;
    const int t = num / stride;
    if (t >= T) continue;
    const float* xp = in + static_cast<size_t>(t) * cin;
    for (int ci = 0; ci < cin; ++ci) {
      const float x = Leaky(xp[ci], in_slope);
#pragma unroll
      for (int j = 0; j < kCob; ++j)
        if (co0 + j < cout) acc[j] += x * w[(static_cast<size_t>(co0 + j) * K + k) * cin + ci];
    }
  }
#pragma unroll
  for (int j = 0; j < kCob; ++j)
    if (co0 + j < cout) out[static_cast<size_t>(to) * cout + co0 + j] = acc[j];
}

__global__ void Im2colKernel(const float* __restrict__ in, float* __restrict__ cols, int T,
                             int Tout, int cin, int K, int stride, int pad, int dil,
                             float in_slope) {
  const size_t kin = static_cast<size_t>(cin) * K;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(Tout) * kin) return;
  // i = (t * K + k) * cin + ci: lecturas contiguas en ci.
  const int ci = static_cast<int>(i % cin);
  const size_t tk = i / cin;
  const int k = static_cast<int>(tk % K);
  const int t = static_cast<int>(tk / K);
  const int p = t * stride - pad + k * dil;
  float v = 0.0f;
  if (p >= 0 && p < T) v = Leaky(in[static_cast<size_t>(p) * cin + ci], in_slope);
  cols[static_cast<size_t>(t) * kin + static_cast<size_t>(ci) * K + k] = v;
}

__global__ void EpilogueKernel(float* __restrict__ y, const float* __restrict__ bias,
                               const float* __restrict__ add, size_t n, int cout,
                               float out_slope, int do_tanh) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = Leaky(y[i] + bias[i % cout], out_slope);
  if (add != nullptr) v += add[i];
  y[i] = do_tanh ? tanhf(v) : v;
}

__global__ void AccumKernel(float* __restrict__ acc, const float* __restrict__ y, size_t n,
                            float scale) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) acc[i] += y[i] * scale;
}

struct DevBuf {
  float* p = nullptr;
  ~DevBuf() { if (p != nullptr) (void)hipFree(p); }
  bool Alloc(size_t n) { return hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(float)) == hipSuccess; }
};

}  // namespace

bool RunVocoder(const VocoderRef& r, const float* x0, int T, std::vector<float>* wav) {
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!EnsureInit(st)) return false;
  auto W = [&](const float* h, std::size_t n) { return Resident(st, st.weights, h, n); };
  DevBuf cols;
  size_t cols_cap = 0;
  auto conv = [&](const ConvRef& c, const float* in, int Tin, float* out, int stride, int pad,
                  int dil, float in_s, float out_s, const float* add, int th) -> int {
    const int Tout = (Tin + 2 * pad - dil * (c.K - 1) - 1) / stride + 1;
    const float* w = W(c.w, static_cast<size_t>(c.cout) * c.cin * c.K);
    const float* b = W(c.b, c.cout);
    if (w == nullptr || b == nullptr) return -1;
    if (c.cin < 32) {  // pocos canales: convolucion directa
      hipLaunchKernelGGL(ConvDirectKernel, dim3((Tout + 127) / 128, (c.cout + kCob - 1) / kCob),
                         dim3(128), 0, 0, in, w, b, out, add, Tin, Tout, c.cin, c.cout, c.K,
                         stride, pad, dil, in_s, out_s, th);
      return Tout;
    }
    // im2col + hipBLAS (fp32)
    const size_t kin = static_cast<size_t>(c.cin) * c.K, need = static_cast<size_t>(Tout) * kin;
    if (need > cols_cap) {
      if (cols.p != nullptr) { (void)hipFree(cols.p); cols.p = nullptr; }
      if (!cols.Alloc(need)) return -1;
      cols_cap = need;
    }
    hipLaunchKernelGGL(Im2colKernel, dim3((need + 255) / 256), dim3(256), 0, 0, in, cols.p, Tin,
                       Tout, c.cin, c.K, stride, pad, dil, in_s);
    const float one = 1.0f, zero = 0.0f;
    if (hipblasSgemm(st.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, c.cout, Tout, static_cast<int>(kin),
                     &one, w, static_cast<int>(kin), cols.p, static_cast<int>(kin), &zero, out,
                     c.cout) != HIPBLAS_STATUS_SUCCESS)
      return -1;
    const size_t n = static_cast<size_t>(Tout) * c.cout;
    hipLaunchKernelGGL(EpilogueKernel, dim3((n + 255) / 256), dim3(256), 0, 0, out, b, add, n,
                       c.cout, out_s, th);
    return Tout;
  };
  const int in_dim = r.pre.cin;
  DevBuf dx0;
  if (!dx0.Alloc(static_cast<size_t>(T) * in_dim)) return st.ok = false;
  HIP_OK(hipMemcpy(dx0.p, x0, static_cast<size_t>(T) * in_dim * sizeof(float), hipMemcpyHostToDevice));
  // Tamano maximo de cualquier activacion.
  size_t maxn = static_cast<size_t>(T) * r.pre.cout;
  {
    size_t len = T;
    for (int s = 0; s < 5; ++s) {
      len = (len - 1) * r.up[s].stride - 2 * ((r.up[s].K - r.up[s].stride) / 2) + r.up[s].K;
      maxn = std::max(maxn, len * r.up[s].cout);
    }
  }
  DevBuf cur, nxt, up, acc, y, y2, t2;
  for (DevBuf* b : {&cur, &nxt, &up, &acc, &y, &y2, &t2})
    if (!b->Alloc(maxn)) return st.ok = false;
  int len = conv(r.pre, dx0.p, T, cur.p, 1, 3, 1, 1.0f, 1.0f, nullptr, 0);
  if (len < 0) return st.ok = false;
  for (int s = 0; s < 5; ++s) {
    const UpRef& u = r.up[s];
    const float* w = W(u.w, static_cast<size_t>(u.cout) * u.K * u.cin);
    const float* b = W(u.b, u.cout);
    if (w == nullptr || b == nullptr) return st.ok = false;
    const int pad = (u.K - u.stride) / 2;
    const int olen = (len - 1) * u.stride - 2 * pad + u.K;
    hipLaunchKernelGGL(ConvTransposeKernel, dim3((olen + 127) / 128, (u.cout + kCob - 1) / kCob),
                       dim3(128), 0, 0, cur.p, w, b, up.p, len, olen, u.cin, u.cout, u.K,
                       u.stride, pad, r.leaky);
    const size_t n = static_cast<size_t>(olen) * u.cout;
    HIP_OK(hipMemsetAsync(acc.p, 0, n * sizeof(float), 0));
    for (int j = 0; j < 3; ++j) {
      const ResRef& rb = r.res[s * 3 + j];
      const float* src = up.p;  // y inicial = salida del upsampler
      for (int d = 0; d < 3; ++d) {
        static const int dils[3] = {1, 3, 5};
        float* dst = (d % 2 == 0) ? y.p : y2.p;
        // t2 = leaky(conv1(leaky(y)) + b)
        if (conv(rb.c1[d], src, olen, t2.p, 1, dils[d] * (rb.K - 1) / 2, dils[d], r.leaky,
                 r.leaky, nullptr, 0) < 0) return st.ok = false;
        // y' = conv2(t2) + b + y
        if (conv(rb.c2[d], t2.p, olen, dst, 1, (rb.K - 1) / 2, 1, 1.0f, 1.0f, src, 0) < 0)
          return st.ok = false;
        src = dst;
      }
      hipLaunchKernelGGL(AccumKernel, dim3((n + 255) / 256), dim3(256), 0, 0, acc.p, src, n,
                         1.0f / 3.0f);
    }
    std::swap(cur.p, acc.p);
    len = olen;
  }
  const int wl = conv(r.post, cur.p, len, nxt.p, 1, 3, 1, r.leaky_post, 1.0f, nullptr, 1);
  if (wl < 0) return st.ok = false;
  HIP_OK(hipGetLastError());
  wav->assign(static_cast<size_t>(wl), 0.0f);
  HIP_OK(hipMemcpy(wav->data(), nxt.p, static_cast<size_t>(wl) * sizeof(float), hipMemcpyDeviceToHost));
  return true;
}


// ---------------------------------------------------------------------------
// Encoder de voz residente
// ---------------------------------------------------------------------------
namespace {

__global__ void LayerNormRowsKernel(const float* __restrict__ x, const float* __restrict__ g,
                                    const float* __restrict__ b, float* __restrict__ y,
                                    int dim) {
  __shared__ float red[32];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
  float* yr = y + static_cast<size_t>(blockIdx.x) * dim;
  const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
  const int waves = blockDim.x / warpSize;
  float s = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) s += xr[i];
  for (int off = warpSize / 2; off > 0; off >>= 1) s += __shfl_down(s, off);
  if (lane == 0) red[wave] = s;
  __syncthreads();
  float mean = 0.0f;
  for (int i = 0; i < waves; ++i) mean += red[i];
  mean /= dim;
  __syncthreads();
  float v = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
  for (int off = warpSize / 2; off > 0; off >>= 1) v += __shfl_down(v, off);
  if (lane == 0) red[wave] = v;
  __syncthreads();
  float var = 0.0f;
  for (int i = 0; i < waves; ++i) var += red[i];
  const float inv = rsqrtf(var / dim + 1e-5f);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * g[i] + b[i];
}

__global__ void SiluKernel(float* __restrict__ x, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] / (1.0f + expf(-x[i]));
}
__global__ void ReluKernel(float* __restrict__ x, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] > 0.0f ? x[i] : 0.0f;
}
__global__ void GluKernel(const float* __restrict__ a, float* __restrict__ y, int rows, int half) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(rows) * half) return;
  const size_t r = i / half, c = i % half;
  const float* ar = a + r * 2 * half;
  y[i] = ar[c] / (1.0f + expf(-ar[half + c]));
}
__global__ void AddScaledKernel(float* __restrict__ dst, const float* __restrict__ src, size_t n,
                                float scale) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += scale * src[i];
}
// Depthwise causal: out[t, c] = sum_k dw[k, c] * g[t + k - (K-1), c]
__global__ void DepthwiseKernel(const float* __restrict__ g, const float* __restrict__ dw,
                                float* __restrict__ out, int T, int H, int K) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(T) * H) return;
  const int t = static_cast<int>(i / H), c = static_cast<int>(i % H);
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) {
    const int src = t + k - (K - 1);
    if (src < 0) continue;
    acc += dw[static_cast<size_t>(k) * H + c] * g[static_cast<size_t>(src) * H + c];
  }
  out[i] = acc;
}
// im2col del adaptador: cols[u, c * K + k] = n1[u * S - pad + k, c]
__global__ void ArgmaxRowsKernel(const float* __restrict__ v, int n, int* __restrict__ out) {
  __shared__ float bv[256];
  __shared__ int bi[256];
  const float* r = v + static_cast<size_t>(blockIdx.x) * n;
  float best = -INFINITY;
  int idx = n;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (r[i] > best) { best = r[i]; idx = i; }
  bv[threadIdx.x] = best; bi[threadIdx.x] = idx;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (static_cast<int>(threadIdx.x) < off) {
      const float ov = bv[threadIdx.x + off];
      const int oi = bi[threadIdx.x + off];
      if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
        bv[threadIdx.x] = ov; bi[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}

__global__ void AdapterIm2colKernel(const float* __restrict__ n1, float* __restrict__ cols,
                                    int cur, int U, int H, int K, int S, int pad) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t kin = static_cast<size_t>(H) * K;
  if (i >= static_cast<size_t>(U) * kin) return;
  const int c = static_cast<int>(i % H);            // c rapido: lecturas contiguas
  const size_t uk = i / H;
  const int k = static_cast<int>(uk % K), u = static_cast<int>(uk / K);
  const int p = u * S - pad + k;
  cols[static_cast<size_t>(u) * kin + static_cast<size_t>(c) * K + k] =
      (p >= 0 && p < cur) ? n1[static_cast<size_t>(p) * H + c] : 0.0f;
}

}  // namespace

namespace {
// y[rows, out] = x[rows, in] * W^T + b en la GPU (todo en dispositivo). Mantener st.mu.
bool EncLinear(DeviceState& st, const EncLin& l, const float* xd, int rows, float* yd, bool fp16_gemm) {
    const size_t nw = static_cast<size_t>(l.out) * l.in;
    const float* dw = nullptr;
    if (l.w.half() && rows <= 64 && l.in % 8 == 0) {
      // pocas filas: GEMV por lotes de 16, el peso fp16 se lee una vez por lote (fp32 de verdad)
      const __half* dh = ResidentHalfW(st, l.w, nw);
      if (dh == nullptr) { return false; }
      const float* dbias = l.b != nullptr ? Resident(st, st.biases, l.b, static_cast<size_t>(l.out)) : nullptr;
      if (l.b != nullptr && dbias == nullptr) { return false; }
      for (int r0 = 0; r0 < rows; r0 += 16)
        LaunchGemvB<0>(dh, xd + static_cast<size_t>(r0) * l.in, dbias,
                       yd + static_cast<size_t>(r0) * l.out, l.out, l.in, std::min(16, rows - r0));
      return true;
    }
    if (l.w.half() && fp16_gemm && rows >= 16 && l.in % 8 == 0) {
      // GEMM fp16 con acumulacion fp32: pesos fp16 tal cual, activaciones a fp16.
      const __half* dh = ResidentHalfW(st, l.w, nw);
      const size_t nx = static_cast<size_t>(rows) * l.in;
      if (dh == nullptr) { return false; }
      if (st.cap_xh < nx) {
        if (st.xhalf != nullptr) (void)hipFree(st.xhalf);
        st.xhalf = nullptr; st.cap_xh = 0;
        if (hipMalloc(reinterpret_cast<void**>(&st.xhalf), nx * sizeof(__half)) != hipSuccess) { return false; }
        st.cap_xh = nx;
      }
      hipLaunchKernelGGL(ToHalfKernel, dim3((nx + 255) / 256), dim3(256), 0, 0, xd, st.xhalf, nx);
      const float one = 1.0f, zero = 0.0f;
      if (hipblasGemmEx(st.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, l.out, rows, l.in, &one, dh, HIP_R_16F,
                        l.in, st.xhalf, HIP_R_16F, l.in, &zero, yd, HIP_R_32F, l.out,
                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) != HIPBLAS_STATUS_SUCCESS) {
        return false;
      }
      const float* db16 = l.b != nullptr ? Resident(st, st.biases, l.b, static_cast<size_t>(l.out)) : nullptr;
      if (l.b != nullptr && db16 == nullptr) { return false; }
      const size_t ny = static_cast<size_t>(rows) * l.out;
      if (db16 != nullptr)
        hipLaunchKernelGGL(AddBiasKernel, dim3((ny + 255) / 256), dim3(256), 0, 0, yd, db16, ny, l.out);
      return true;
    }
    if (l.w.half()) {
      const __half* dh = ResidentHalfW(st, l.w, nw);
      if (dh == nullptr || !Reserve(st, &st.wscratch, &st.cap_w, nw)) { return false; }
      hipLaunchKernelGGL(HalfToFloatKernel, dim3((nw + 255) / 256), dim3(256), 0, 0, dh,
                         st.wscratch, nw);
      dw = st.wscratch;
    } else {
      dw = Resident(st, st.weights, l.w.f32, nw);
    }
    const float* db = l.b != nullptr ? Resident(st, st.biases, l.b, static_cast<size_t>(l.out)) : nullptr;
    if (dw == nullptr || (l.b != nullptr && db == nullptr)) { return false; }
    const float one = 1.0f, zero = 0.0f;
    if (hipblasSgemm(st.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, l.out, rows, l.in, &one, dw, l.in, xd,
                     l.in, &zero, yd, l.out) != HIPBLAS_STATUS_SUCCESS) { return false; }
    const size_t ny = static_cast<size_t>(rows) * l.out;
    if (db != nullptr)
      hipLaunchKernelGGL(AddBiasKernel, dim3((ny + 255) / 256), dim3(256), 0, 0, yd, db, ny, l.out);
  return true;
}
}  // namespace

bool RunSpeechEncoder(const SpeechEncRef& r, const float* features, int T,
                      std::vector<float>* out, int* out_frames) {
  const int H = r.hidden, hd = H / r.heads;
  if (hd != 64 || r.left + r.right + 1 > 96 || T <= 0) return false;
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!EnsureInit(st)) return false;
  const double t0 = NowMs();
  auto F = [&](const float* p, size_t n) { return p == nullptr ? nullptr : Resident(st, st.biases, p, n); };
  const size_t Tz = static_cast<size_t>(T);
  DevBuf dfeat, h, tmp, tmp2, q, k, v, ctx, mid, glu_in, glu_out;
  struct Need { DevBuf* b; size_t n; };
  const size_t TH = Tz * H;
  for (const Need& nd : std::initializer_list<Need>{
           {&dfeat, Tz * r.feature_dim}, {&h, TH}, {&tmp, TH}, {&tmp2, TH}, {&q, TH}, {&k, TH},
           {&v, TH}, {&ctx, TH}, {&mid, Tz * r.ffn}, {&glu_in, 2 * TH}, {&glu_out, TH}})
    if (!nd.b->Alloc(nd.n)) return st.ok = false;
  HIP_OK(hipMemcpy(dfeat.p, features, Tz * r.feature_dim * sizeof(float), hipMemcpyHostToDevice));

  bool good = true;
  auto ln = [&](const float* x, int rows, int dim, const float* g, const float* b, float* y) {
    const float *dg = F(g, dim), *db = F(b, dim);
    if (dg == nullptr || db == nullptr) { good = false; return; }
    hipLaunchKernelGGL(LayerNormRowsKernel, dim3(rows), dim3(256), 0, 0, x, dg, db, y, dim);
  };
  static const bool fp16_gemm = [] {
    const char* e = std::getenv("SEAMLESS_M4T_FP16_GEMM");
    return !(e != nullptr && e[0] == '0');
  }();
  auto lin = [&](const EncLin& l, const float* xd, int rows, float* yd) {
    if (!EncLinear(st, l, xd, rows, yd, fp16_gemm)) good = false;
  };
  auto grid = [](size_t n) { return dim3(static_cast<unsigned>((n + 255) / 256)); };
  auto add = [&](float* dst, const float* src, size_t n, float s) {
    hipLaunchKernelGGL(AddScaledKernel, grid(n), dim3(256), 0, 0, dst, src, n, s);
  };
  auto attn = [&](const EncAttn& a, const float* x, int rows, float* kk, float* vv, float* cx,
                  float* qq, float* outp, int left, int right) {
    lin(a.q, x, rows, qq); lin(a.k, x, rows, kk); lin(a.v, x, rows, vv);
    const float* dd = a.dist != nullptr ? F(a.dist, static_cast<size_t>(left + right + 1) * 64) : nullptr;
    hipLaunchKernelGGL(AttnFlashKernel, dim3((rows + 15) / 16, H / 64), dim3(256), 0, 0, qq, kk, vv,
                       rows, rows, H, 0, 0, dd, left, right, cx);
    lin(a.o, cx, rows, outp);
  };
  auto ffn = [&](const EncFfn& f, const float* x, int rows, bool relu, float* midb, float* y) {
    lin(f.up, x, rows, midb);
    const size_t n = static_cast<size_t>(rows) * r.ffn;
    if (relu) hipLaunchKernelGGL(ReluKernel, grid(n), dim3(256), 0, 0, midb, n);
    else hipLaunchKernelGGL(SiluKernel, grid(n), dim3(256), 0, 0, midb, n);
    lin(f.down, midb, rows, y);
  };

  // Proyeccion de entrada
  ln(dfeat.p, T, r.feature_dim, r.proj_g, r.proj_b, tmp.p);
  lin(r.proj, tmp.p, T, h.p);
  for (const ConformerRef& L : r.layers) {
    if (!good) break;
    ln(h.p, T, H, L.ffn1_g, L.ffn1_b, tmp.p);
    ffn(L.ffn1, tmp.p, T, false, mid.p, tmp2.p);
    add(h.p, tmp2.p, TH, 0.5f);
    ln(h.p, T, H, L.attn_g, L.attn_b, tmp.p);
    attn(L.attn, tmp.p, T, k.p, v.p, ctx.p, q.p, tmp2.p, r.left, r.right);
    add(h.p, tmp2.p, TH, 1.0f);
    ln(h.p, T, H, L.conv_g, L.conv_b, tmp.p);
    lin(L.pw1, tmp.p, T, glu_in.p);
    hipLaunchKernelGGL(GluKernel, grid(TH), dim3(256), 0, 0, glu_in.p, glu_out.p, T, H);
    const float* ddw = F(L.dw, static_cast<size_t>(r.conv_kernel) * H);
    if (ddw == nullptr) { good = false; break; }
    hipLaunchKernelGGL(DepthwiseKernel, grid(TH), dim3(256), 0, 0, glu_out.p, ddw, tmp.p, T, H,
                       r.conv_kernel);
    ln(tmp.p, T, H, L.dwln_g, L.dwln_b, tmp2.p);
    hipLaunchKernelGGL(SiluKernel, grid(TH), dim3(256), 0, 0, tmp2.p, TH);
    lin(L.pw2, tmp2.p, T, tmp.p);
    add(h.p, tmp.p, TH, 1.0f);
    ln(h.p, T, H, L.ffn2_g, L.ffn2_b, tmp.p);
    ffn(L.ffn2, tmp.p, T, false, mid.p, tmp2.p);
    add(h.p, tmp2.p, TH, 0.5f);
    ln(h.p, T, H, L.fin_g, L.fin_b, tmp.p);
    HIP_OK(hipMemcpyAsync(h.p, tmp.p, TH * sizeof(float), hipMemcpyDeviceToDevice, 0));
  }
  if (!good) return st.ok = false;
  ln(h.p, T, H, r.enc_g, r.enc_b, tmp.p);
  HIP_OK(hipMemcpyAsync(h.p, tmp.p, TH * sizeof(float), hipMemcpyDeviceToDevice, 0));
  ffn(r.inter, h.p, T, true, mid.p, tmp2.p);
  add(h.p, tmp2.p, TH, 0.5f);

  // Adaptador
  int cur = T;
  for (const AdapterRef& A : r.adapter) {
    const int K = r.adapter_kernel, Sd = r.adapter_stride, pad = Sd / 2;
    const int U = (cur + 2 * pad - K) / Sd + 1;
    const size_t kin = static_cast<size_t>(H) * K, UH = static_cast<size_t>(U) * H;
    DevBuf cols, conv_out, residual, hs, n1, at, an, ay, amid, aq, ak, av, actx;
    for (const Need& nd : std::initializer_list<Need>{
             {&cols, U * kin}, {&conv_out, 2 * UH}, {&residual, UH}, {&hs, UH},
             {&n1, static_cast<size_t>(cur) * H}, {&at, UH}, {&an, UH}, {&ay, UH},
             {&amid, static_cast<size_t>(U) * r.ffn}, {&aq, UH}, {&ak, UH}, {&av, UH}, {&actx, UH}})
      if (!nd.b->Alloc(nd.n)) return st.ok = false;
    auto subsample = [&](const float* g, const float* b, const EncLin& conv, float* dst) {
      ln(h.p, cur, H, g, b, n1.p);
      hipLaunchKernelGGL(AdapterIm2colKernel, grid(U * kin), dim3(256), 0, 0, n1.p, cols.p, cur, U,
                         H, K, Sd, pad);
      lin(conv, cols.p, U, conv_out.p);
      hipLaunchKernelGGL(GluKernel, grid(UH), dim3(256), 0, 0, conv_out.p, dst, U, H);
    };
    subsample(A.res_g, A.res_b, A.res_conv, residual.p);
    subsample(A.attn_ln_g, A.attn_ln_b, A.attn_conv, hs.p);
    attn(A.attn, hs.p, U, ak.p, av.p, actx.p, aq.p, at.p, 0, 0);
    add(at.p, residual.p, UH, 1.0f);  // at = atencion + residual
    HIP_OK(hipMemcpyAsync(hs.p, at.p, UH * sizeof(float), hipMemcpyDeviceToDevice, 0));
    ln(hs.p, U, H, A.ffn_g, A.ffn_b, an.p);
    ffn(A.ffn, an.p, U, true, amid.p, ay.p);
    add(hs.p, ay.p, UH, 1.0f);
    // h <- hs (h tiene capacidad T*H >= U*H)
    HIP_OK(hipMemcpyAsync(h.p, hs.p, UH * sizeof(float), hipMemcpyDeviceToDevice, 0));
    cur = U;
    if (!good) return st.ok = false;
    HIP_OK(hipDeviceSynchronize());  // las zonas locales se liberan al salir del bloque
  }
  DevBuf fin;
  if (!fin.Alloc(static_cast<size_t>(cur) * H)) return st.ok = false;
  ln(h.p, cur, H, r.inner_g, r.inner_b, fin.p);
  if (!good) return st.ok = false;
  HIP_OK(hipGetLastError());
  out->assign(static_cast<size_t>(cur) * H, 0.0f);
  HIP_OK(hipMemcpy(out->data(), fin.p, static_cast<size_t>(cur) * H * sizeof(float), hipMemcpyDeviceToHost));
  *out_frames = cur;
  st.stats.compute_ms += NowMs() - t0;
  return true;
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


bool RunT2uEncoder(const std::vector<T2uEncLayerRef>& layers, const float* ln_g, const float* ln_b,
                   int H, int heads, int ffn, float* hh, int N) {
  if (H % 64 != 0 || heads * 64 != H || N <= 0) return false;
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!EnsureInit(st)) return false;
  auto F = [&](const float* p, size_t n) { return p == nullptr ? nullptr : Resident(st, st.biases, p, n); };
  const size_t Nz = N, NH = Nz * H;
  DevBuf h, tmp, tmp2, q, k, v, ctx, mid;
  struct Need { DevBuf* b; size_t n; };
  for (const Need& nd : std::initializer_list<Need>{{&h, NH}, {&tmp, NH}, {&tmp2, NH}, {&q, NH}, {&k, NH},
                                                  {&v, NH}, {&ctx, NH}, {&mid, Nz * ffn}})
    if (!nd.b->Alloc(nd.n)) return st.ok = false;
  HIP_OK(hipMemcpy(h.p, hh, NH * sizeof(float), hipMemcpyHostToDevice));
  bool good = true;
  auto lin = [&](const EncLin& l, const float* xd, int rows, float* yd) {
    if (good && !EncLinear(st, l, xd, rows, yd, false)) good = false;
  };
  auto ln = [&](const float* x, const float* g, const float* b, float* y) {
    const float *dg = F(g, H), *db = F(b, H);
    if (dg == nullptr || db == nullptr) { good = false; return; }
    hipLaunchKernelGGL(LayerNormRowsKernel, dim3(N), dim3(256), 0, 0, x, dg, db, y, H);
  };
  auto grid = [](size_t n) { return dim3(static_cast<unsigned>((n + 255) / 256)); };
  for (const T2uEncLayerRef& L : layers) {
    ln(h.p, L.sa_g, L.sa_b, tmp.p);
    lin(L.sa.q, tmp.p, N, q.p); lin(L.sa.k, tmp.p, N, k.p); lin(L.sa.v, tmp.p, N, v.p);
    hipLaunchKernelGGL(AttnFlashKernel, dim3((N + 15) / 16, heads), dim3(256), 0, 0, q.p, k.p, v.p, N, N,
                       H, 0, 0, static_cast<const float*>(nullptr), 0, 0, ctx.p);
    lin(L.sa.o, ctx.p, N, tmp2.p);
    hipLaunchKernelGGL(AddScaledKernel, grid(NH), dim3(256), 0, 0, h.p, tmp2.p, NH, 1.0f);
    ln(h.p, L.ffn_g, L.ffn_b, tmp.p);
    lin(L.ffn.up, tmp.p, N, mid.p);
    hipLaunchKernelGGL(ReluKernel, grid(Nz * ffn), dim3(256), 0, 0, mid.p, Nz * ffn);
    lin(L.ffn.down, mid.p, N, tmp2.p);
    hipLaunchKernelGGL(AddScaledKernel, grid(NH), dim3(256), 0, 0, h.p, tmp2.p, NH, 1.0f);
  }
  ln(h.p, ln_g, ln_b, tmp.p);
  if (!good) return st.ok = false;
  HIP_OK(hipMemcpy(hh, tmp.p, NH * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipGetLastError());
  return true;
}

bool RunT2uDecoder(const T2uRef& r, const float* h0, int T, std::vector<int>* units) {
  const int H = r.hidden;
  if (H % 64 != 0 || r.heads * 64 != H || T <= 0) return false;
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!EnsureInit(st)) return false;
  auto F = [&](const float* p, size_t n) { return p == nullptr ? nullptr : Resident(st, st.biases, p, n); };
  const size_t Tz = static_cast<size_t>(T), TH = Tz * H;
  DevBuf h, tmp, q, k, v, ctx, mid, cols, logits;
  struct Need { DevBuf* b; size_t n; };
  for (const Need& nd : std::initializer_list<Need>{{&h, TH}, {&tmp, TH}, {&q, TH}, {&k, TH}, {&v, TH},
                                                  {&ctx, TH}, {&mid, TH}, {&cols, TH * 7},
                                                  {&logits, Tz * r.vocab}})
    if (!nd.b->Alloc(nd.n)) return st.ok = false;
  int* dunits = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&dunits), Tz * sizeof(int)) != hipSuccess) return st.ok = false;
  struct Free { int* p; ~Free() { (void)hipFree(p); } } free_units{dunits};
  HIP_OK(hipMemcpy(h.p, h0, TH * sizeof(float), hipMemcpyHostToDevice));
  bool good = true;
  auto lin = [&](const EncLin& l, const float* xd, int rows, float* yd) {
    if (good && !EncLinear(st, l, xd, rows, yd, false)) good = false;
  };
  auto ln = [&](const float* x, const float* g, const float* b, float* y) {
    const float *dg = F(g, H), *db = F(b, H);
    if (dg == nullptr || db == nullptr) { good = false; return; }
    hipLaunchKernelGGL(LayerNormRowsKernel, dim3(T), dim3(256), 0, 0, x, dg, db, y, H);
  };
  auto grid = [](size_t n) { return dim3(static_cast<unsigned>((n + 255) / 256)); };
  for (const T2uLayerRef& L : r.layers) {
    lin(L.sa.q, h.p, T, q.p); lin(L.sa.k, h.p, T, k.p); lin(L.sa.v, h.p, T, v.p);
    hipLaunchKernelGGL(AttnFlashKernel, dim3((T + 15) / 16, H / 64), dim3(256), 0, 0, q.p, k.p, v.p,
                       T, T, H, 0, 0, static_cast<const float*>(nullptr), 0, 0, ctx.p);
    lin(L.sa.o, ctx.p, T, tmp.p);
    hipLaunchKernelGGL(AddScaledKernel, grid(TH), dim3(256), 0, 0, tmp.p, h.p, TH, 1.0f);
    ln(tmp.p, L.sa_g, L.sa_b, h.p);
    hipLaunchKernelGGL(AdapterIm2colKernel, grid(TH * 7), dim3(256), 0, 0, h.p, cols.p, T, T, H, 7, 1, 3);
    lin(L.conv1, cols.p, T, mid.p);
    hipLaunchKernelGGL(ReluKernel, grid(TH), dim3(256), 0, 0, mid.p, TH);
    hipLaunchKernelGGL(AdapterIm2colKernel, grid(TH * 7), dim3(256), 0, 0, mid.p, cols.p, T, T, H, 7, 1, 3);
    lin(L.conv2, cols.p, T, tmp.p);
    hipLaunchKernelGGL(AddScaledKernel, grid(TH), dim3(256), 0, 0, tmp.p, h.p, TH, 1.0f);
    ln(tmp.p, L.cn_g, L.cn_b, h.p);
  }
  ln(h.p, r.ln_g, r.ln_b, tmp.p);
  lin(r.lm, tmp.p, T, logits.p);
  hipLaunchKernelGGL(ArgmaxRowsKernel, dim3(T), dim3(256), 0, 0, logits.p, r.vocab, dunits);
  if (!good) return st.ok = false;
  units->assign(Tz, 0);
  HIP_OK(hipMemcpy(units->data(), dunits, Tz * sizeof(int), hipMemcpyDeviceToHost));
  HIP_OK(hipGetLastError());
  return true;
}


bool DecoderPrefill(const DecoderRef& r, int Sl, const float* enc, const int* tokens, int N,
                    std::vector<float>* hidden) {
  if (!Enabled() || N <= 0 || Sl <= 0 || r.hidden != 1024 || r.heads * 64 != r.hidden ||
      r.ffn % 8 != 0)
    return false;
  DeviceState& st = S();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!EnsureInit(st)) return false;
  const int d = r.hidden, ffn = r.ffn, heads = r.heads;
  const std::size_t dz = d;
  const __half* emb = ResidentHalfW(st, r.embed, static_cast<std::size_t>(r.vocab) * dz);
  const float *fg = ResidentF32(st, r.final_ln_g, dz), *fb = ResidentF32(st, r.final_ln_b, dz);
  if (!emb || !fg || !fb) return st.ok = false;
  const std::size_t Nz = N, Sz = Sl;
  DevBuf x, t, q, kk, vv, ctx, mid, ckv, cvv, denc;
  struct Need { DevBuf* b; std::size_t n; };
  for (const Need& nd : std::initializer_list<Need>{{&x, Nz * dz}, {&t, Nz * dz}, {&q, Nz * dz},
                                                  {&kk, Nz * dz}, {&vv, Nz * dz}, {&ctx, Nz * dz},
                                                  {&mid, Nz * ffn}, {&ckv, Sz * dz}, {&cvv, Sz * dz}, {&denc, Sz * dz}})
    if (!nd.b->Alloc(nd.n)) return st.ok = false;
  int* dtok = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&dtok), Nz * sizeof(int)) != hipSuccess) return st.ok = false;
  struct Free { int* p; ~Free() { (void)hipFree(p); } } free_tok{dtok};
  HIP_OK(hipMemcpy(dtok, tokens, Nz * sizeof(int), hipMemcpyHostToDevice));
  const float stepf = -static_cast<float>(std::log(10000.0) / (d / 2 - 1));
  hipLaunchKernelGGL(EmbedRowsKernel, dim3((d + 255) / 256, N), dim3(256), 0, 0, emb, dtok, x.p, d, stepf);
  HIP_OK(hipMemcpy(denc.p, enc, Sz * dz * sizeof(float), hipMemcpyHostToDevice));
  auto gemv = [&](auto mode, const __half* w, const float* in, const float* bias, float* y, int out,
                  int inn, int rows = -1) {
    if (rows < 0) rows = N;
    for (int r0 = 0; r0 < rows; r0 += 16) {
      const int nb = std::min(16, rows - r0);
      LaunchGemvB<decltype(mode)::value>(w, in + static_cast<std::size_t>(r0) * inn, bias,
                                         y + static_cast<std::size_t>(r0) * out, out, inn, nb);
    }
  };
  using M0 = std::integral_constant<int, 0>;
  using M1 = std::integral_constant<int, 1>;
  using M2 = std::integral_constant<int, 2>;
  bool good = true;
  for (int l = 0; l < r.layers && good; ++l) {
    const DecoderLayerRef& s = r.layer[l];
    const __half *qw = ResidentHalfW(st, s.qw, dz * dz), *kw = ResidentHalfW(st, s.kw, dz * dz),
                 *vw = ResidentHalfW(st, s.vw, dz * dz), *ow = ResidentHalfW(st, s.ow, dz * dz),
                 *cqw = ResidentHalfW(st, s.cqw, dz * dz), *cow = ResidentHalfW(st, s.cow, dz * dz),
                 *f1 = ResidentHalfW(st, s.fc1w, dz * ffn), *f2 = ResidentHalfW(st, s.fc2w, dz * ffn),
                 *ckw = ResidentHalfW(st, s.ckw, dz * dz), *cvw = ResidentHalfW(st, s.cvw, dz * dz);
    const float *sag = ResidentF32(st, s.sa_ln_g, dz), *sab = ResidentF32(st, s.sa_ln_b, dz),
                *qb = ResidentF32(st, s.qb, dz), *kb = ResidentF32(st, s.kb, dz),
                *vb = ResidentF32(st, s.vb, dz), *ob = ResidentF32(st, s.ob, dz),
                *cag = ResidentF32(st, s.ca_ln_g, dz), *cab = ResidentF32(st, s.ca_ln_b, dz),
                *cqb = ResidentF32(st, s.cqb, dz), *cob = ResidentF32(st, s.cob, dz),
                *fg2 = ResidentF32(st, s.ffn_ln_g, dz), *fb2 = ResidentF32(st, s.ffn_ln_b, dz),
                *b1 = ResidentF32(st, s.fc1b, ffn), *b2 = ResidentF32(st, s.fc2b, dz),
                *ckb = ResidentF32(st, s.ckb, dz), *cvb = ResidentF32(st, s.cvb, dz);
    if (!qw || !kw || !vw || !ow || !cqw || !cow || !f1 || !f2 || !sag || !sab || !qb || !kb || !vb ||
        !ckw || !cvw || !ckb || !cvb || !ob || !cag || !cab || !cqb || !cob || !fg2 || !fb2 || !b1 || !b2) { good = false; break; }
    hipLaunchKernelGGL(LayerNormKernel, dim3(N), dim3(256), 0, 0, x.p, sag, sab, t.p, d);
    gemv(M0{}, qw, t.p, qb, q.p, d, d);
    gemv(M0{}, kw, t.p, kb, kk.p, d, d);
    gemv(M0{}, vw, t.p, vb, vv.p, d, d);
    hipLaunchKernelGGL(AttnFlashKernel, dim3((N + 15) / 16, heads), dim3(256), 0, 0, q.p, kk.p, vv.p, N,
                       N, d, 1, 0, static_cast<const float*>(nullptr), 0, 0, ctx.p);
    gemv(M2{}, ow, ctx.p, ob, x.p, d, d);
    hipLaunchKernelGGL(LayerNormKernel, dim3(N), dim3(256), 0, 0, x.p, cag, cab, t.p, d);
    gemv(M0{}, cqw, t.p, cqb, q.p, d, d);
    gemv(M0{}, ckw, denc.p, ckb, ckv.p, d, d, Sl);
    gemv(M0{}, cvw, denc.p, cvb, cvv.p, d, d, Sl);
    hipLaunchKernelGGL(AttnFlashKernel, dim3((N + 15) / 16, heads), dim3(256), 0, 0, q.p, ckv.p, cvv.p, N,
                       Sl, d, 0, 0, static_cast<const float*>(nullptr), 0, 0, ctx.p);
    gemv(M2{}, cow, ctx.p, cob, x.p, d, d);
    hipLaunchKernelGGL(LayerNormKernel, dim3(N), dim3(256), 0, 0, x.p, fg2, fb2, t.p, d);
    gemv(M1{}, f1, t.p, b1, mid.p, ffn, d);
    gemv(M2{}, f2, mid.p, b2, x.p, d, ffn);
    // las copias de K/V cruzados usan los mismos buffers en cada capa: esperar
    if (hipDeviceSynchronize() != hipSuccess) { good = false; break; }
  }
  if (!good) return st.ok = false;
  hipLaunchKernelGGL(LayerNormKernel, dim3(N), dim3(256), 0, 0, x.p, fg, fb, t.p, d);
  hidden->assign(Nz * dz, 0.0f);
  HIP_OK(hipMemcpy(hidden->data(), t.p, Nz * dz * sizeof(float), hipMemcpyDeviceToHost));
  HIP_OK(hipGetLastError());
  return true;
}

}  // namespace seamless::gpu
