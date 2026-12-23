// Aceleracion opcional por GPU (HIP/hipBLAS) de las capas lineales.
//
// El resto del modelo corre en la CPU; las matrices de pesos se copian a la
// GPU la primera vez que se usan y se quedan alli. Sin GPU, con
// SEAMLESS_M4T_GPU=0 o ante cualquier error de HIP, todo sigue en la CPU.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace seamless::gpu {

// Hay un dispositivo utilizable y no esta desactivado.
bool Enabled();
// Nombre del dispositivo o "" si no hay.
std::string DeviceName();

// y[rows, out] = x[rows, in] * w^T + bias (bias puede ser nulo). Punteros del
// host; `w` se copia a la GPU y se reutiliza por su direccion. Devuelve false
// si no se pudo (el llamante usa la CPU).
bool Linear(const float* x, int rows, const float* w, const float* bias,
            int out, int in, float* y);

// Atencion multi-cabeza (hd = 64) con punteros del host; mismos parametros y
// semantica que seamless::Attention (kernels.hpp). false -> usar la CPU.
bool Attention(const float* q, int Tq, const float* k, const float* v, int Tk,
               int H, int hd, bool causal, int q_start, const float* dist,
               int left, int right, float* out);

// ---- Decodificador residente en la GPU --------------------------------------
// Punteros del host a los pesos de una capa del decodificador de texto. La GPU
// guarda copias en fp16 (los pesos del GGUF son f16/q8) y hace en fp32 el
// resto del calculo. K/V de la atencion cruzada los calcula quien llama.
struct DecoderLayerRef {
  const float *sa_ln_g, *sa_ln_b;
  const float *qw, *qb, *kw, *kb, *vw, *vb, *ow, *ob;
  const float *ca_ln_g, *ca_ln_b;
  const float *cqw, *cqb, *cow, *cob;
  const float *ffn_ln_g, *ffn_ln_b;
  const float *fc1w, *fc1b, *fc2w, *fc2b;
};
struct DecoderRef {
  int layers = 0, hidden = 1024, heads = 16, ffn = 8192, vocab = 0;
  const DecoderLayerRef* layer = nullptr;  // [layers]
  const float* embed = nullptr;            // [vocab, hidden]
  const float *final_ln_g = nullptr, *final_ln_b = nullptr;
};

class DecodeSession {
public:
  virtual ~DecodeSession() = default;
  // Procesa un token en la posicion `pos` (0, 1, ...) y, si want_next, deja en
  // *next el argmax de los logits. false ante un error de HIP.
  virtual bool Step(int token, int pos, bool want_next, int* next) = 0;
};
// ck/cv: K/V cruzados por capa, [S, hidden] (filas contiguas). capacity =
// posiciones maximas de la autoatencion. Devuelve nulo si no hay GPU o falla.
std::unique_ptr<DecodeSession> CreateDecodeSession(
    const DecoderRef& ref, int S, int capacity,
    const std::vector<const float*>& ck, const std::vector<const float*>& cv);

// Libera los pesos de la GPU (por ejemplo al descargar el modelo).
void ReleaseAll();

// Estadisticas para depuracion.
struct Stats {
  double upload_ms = 0, compute_ms = 0;
  std::size_t calls = 0, bytes_resident = 0;
};
Stats GetStats();

}  // namespace seamless::gpu
