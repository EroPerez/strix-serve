// Aceleracion opcional por GPU (HIP/hipBLAS) de las capas lineales.
//
// El resto del modelo corre en la CPU; las matrices de pesos se copian a la
// GPU la primera vez que se usan y se quedan alli. Sin GPU, con
// SEAMLESS_M4T_GPU=0 o ante cualquier error de HIP, todo sigue en la CPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace seamless::gpu {

// Hay un dispositivo utilizable y no esta desactivado.
bool Enabled();
// Nombre del dispositivo o "" si no hay.
std::string DeviceName();

// Peso de una capa lineal en el host: float32 o fp16 crudo (puntero al mmap del
// GGUF). La GPU lo sube una vez y lo reutiliza por su direccion.
struct Weight {
  const float* f32 = nullptr;
  const std::uint16_t* h16 = nullptr;   // fp16 crudo del GGUF
  const std::uint8_t* q8 = nullptr;     // Q8_0 crudo del GGUF (bloques de 34 bytes)
  bool half() const { return h16 != nullptr || q8 != nullptr; }
};

// y[rows, out] = x[rows, in] * w^T + bias (bias puede ser nulo). Punteros del
// host. Devuelve false si no se pudo (el llamante usa la CPU).
bool Linear(const float* x, int rows, const Weight& w, const float* bias,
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
  Weight qw; const float* qb; Weight kw; const float* kb;
  Weight vw; const float* vb; Weight ow; const float* ob;
  const float *ca_ln_g, *ca_ln_b;
  Weight cqw; const float* cqb; Weight cow; const float* cob;
  const float *ffn_ln_g, *ffn_ln_b;
  Weight fc1w; const float* fc1b; Weight fc2w; const float* fc2b;
  Weight ckw; const float* ckb = nullptr;   // K/V de la atencion cruzada (solo DecoderPrefill)
  Weight cvw; const float* cvb = nullptr;
};
struct DecoderRef {
  int layers = 0, hidden = 1024, heads = 16, ffn = 8192, vocab = 0;
  const DecoderLayerRef* layer = nullptr;  // [layers]
  Weight embed;                            // [vocab, hidden]
  const float *final_ln_g = nullptr, *final_ln_b = nullptr;
};

class DecodeSession {
public:
  virtual ~DecodeSession() = default;
  // Procesa un token en la posicion `pos` (0, 1, ...) y, si want_next, deja en
  // *next el argmax de los logits. false ante un error de HIP.
  virtual bool Step(int token, int pos, bool want_next, int* next) = 0;
  // Igual que Step pero devuelve los logits completos [vocab] en el host (para
  // la busqueda con haz).
  virtual bool StepLogits(int token, int pos, float* host_logits) = 0;
  // Copia la cache de autoatencion de `src` (posiciones [0, len)).
  virtual bool CopySelfCacheFrom(const DecodeSession& src, int len) = 0;
};
// ck/cv: K/V cruzados por capa, [S, hidden] (filas contiguas). capacity =
// posiciones maximas de la autoatencion. Devuelve nulo si no hay GPU o falla.
std::unique_ptr<DecodeSession> CreateDecodeSession(
    const DecoderRef& ref, int S, int capacity,
    const std::vector<const float*>& ck, const std::vector<const float*>& cv);

// ---- Vocoder HiFi-GAN residente ----------------------------------------------
// Todo el vocoder corre en la GPU (solo suben las entradas y baja la onda).
struct ConvRef {          // Conv1d: w [cout, cin * K] con indice ci * K + k
  const float* w = nullptr;
  const float* b = nullptr;
  int cout = 0, cin = 0, K = 0;
};
struct UpRef {            // ConvTranspose1d: w [cout * K, cin]
  const float* w = nullptr;
  const float* b = nullptr;
  int cin = 0, cout = 0, K = 0, stride = 0;
};
struct ResRef {
  ConvRef c1[3], c2[3];
  int channels = 0, K = 0;
};
struct VocoderRef {
  ConvRef pre, post;
  UpRef up[5];
  ResRef res[15];
  float leaky = 0.1f, leaky_post = 0.01f;
};
// x0: [T, pre.cin] (embeddings concatenados ya repetidos por duracion).
// wav: onda tras tanh. false -> usar la CPU.
bool RunVocoder(const VocoderRef& ref, const float* x0, int T, std::vector<float>* wav);

// ---- Encoder de voz (conformer) residente -------------------------------------
struct EncLin {
  Weight w;
  const float* b = nullptr;  // puede ser nulo
  int out = 0, in = 0;
};
struct EncFfn { EncLin up, down; };
struct EncAttn {
  EncLin q, k, v, o;
  const float* dist = nullptr;  // [P, 64] o nulo
};
struct ConformerRef {
  const float *ffn1_g, *ffn1_b; EncFfn ffn1;
  const float *attn_g, *attn_b; EncAttn attn;
  const float *conv_g, *conv_b; EncLin pw1;
  const float* dw;               // [K, H]
  const float *dwln_g, *dwln_b; EncLin pw2;
  const float *ffn2_g, *ffn2_b; EncFfn ffn2;
  const float *fin_g, *fin_b;
};
struct AdapterRef {
  const float *res_g, *res_b; EncLin res_conv;
  const float *attn_ln_g, *attn_ln_b; EncLin attn_conv;
  EncAttn attn;
  const float *ffn_g, *ffn_b; EncFfn ffn;
};
struct SpeechEncRef {
  int hidden = 1024, heads = 16, ffn = 4096, conv_kernel = 31, left = 64, right = 8;
  int adapter_kernel = 8, adapter_stride = 8, feature_dim = 160;
  const float *proj_g = nullptr, *proj_b = nullptr;
  EncLin proj;
  std::vector<ConformerRef> layers;
  const float *enc_g = nullptr, *enc_b = nullptr;
  EncFfn inter;
  std::vector<AdapterRef> adapter;
  const float *inner_g = nullptr, *inner_b = nullptr;
};
// features: [T, feature_dim] -> out [frames, hidden]. false -> usar la CPU.
bool RunSpeechEncoder(const SpeechEncRef& ref, const float* features, int T,
                      std::vector<float>* out, int* out_frames);

// Todos los haces de la busqueda en un paso (los pesos se leen una vez).
class BatchDecodeSession {
public:
  virtual ~BatchDecodeSession() = default;
  // tokens[B]: token de cada haz en la posicion `pos`; parent[B] (o nulo en el
  // primer paso): de que haz anterior hereda cada uno su cache. Devuelve los
  // log-softmax en la GPU y, por haz, las K mayores (log-prob, id), ordenadas
  // (empates: indice menor). lp/id se redimensionan a B * K.
  virtual bool Step(const int* tokens, const int* parent, int pos, int K,
                    std::vector<float>* lp, std::vector<int>* id) = 0;
};
std::unique_ptr<BatchDecodeSession> CreateBatchSession(
    const DecoderRef& ref, int S, int capacity, int B, const std::vector<const float*>& ck,
    const std::vector<const float*>& cv);

// ---- Decodificador T2U residente (capas post-LN con atencion y convoluciones) ---
struct T2uLayerRef {
  EncAttn sa;
  const float *sa_g = nullptr, *sa_b = nullptr;   // layer norm tras la atencion
  EncLin conv1, conv2;                            // [H, 7 * H], indice ci * 7 + k
  const float *cn_g = nullptr, *cn_b = nullptr;   // layer norm tras la convolucion
};
struct T2uRef {
  std::vector<T2uLayerRef> layers;
  const float *ln_g = nullptr, *ln_b = nullptr;   // layer norm final
  EncLin lm;                                      // [vocab, H] sin sesgo
  int hidden = 0, heads = 0, vocab = 0;
};
// Codificador T2U (capas pre-LN con FFN ReLU) sobre h [N, H] en el host; sustituye a h.
struct T2uEncLayerRef {
  EncAttn sa; EncFfn ffn;
  const float *sa_g = nullptr, *sa_b = nullptr, *ffn_g = nullptr, *ffn_b = nullptr;
};
bool RunT2uEncoder(const std::vector<T2uEncLayerRef>& layers, const float* ln_g, const float* ln_b,
                   int hidden, int heads, int ffn, float* h, int N);
// h0 [T, H]: estados tras duracion y posiciones. Devuelve el argmax por fila.
bool RunT2uDecoder(const T2uRef& r, const float* h0, int T, std::vector<int>* units);

// Pasada del decodificador sobre N tokens a la vez (forzado, atencion causal),
// con K/V cruzados del host. Devuelve [N, hidden] tras el layer norm final.
bool DecoderPrefill(const DecoderRef& ref, int S, const float* enc, const int* tokens, int N,
                    std::vector<float>* hidden);

// `count` sesiones que comparten los K/V cruzados (una por haz). Vacio si falla.
std::vector<std::unique_ptr<DecodeSession>> CreateBeamSessions(
    const DecoderRef& ref, int S, int capacity, const std::vector<const float*>& ck,
    const std::vector<const float*>& cv, int count);

// Libera los pesos de la GPU (por ejemplo al descargar el modelo).
void ReleaseAll();

// Estadisticas para depuracion.
struct Stats {
  double upload_ms = 0, compute_ms = 0;
  std::size_t calls = 0, bytes_resident = 0;
};
Stats GetStats();

}  // namespace seamless::gpu
