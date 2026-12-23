// Piezas de transformer comunes (estilo NLLB, pre-LayerNorm) y cargador de
// pesos desde el GGUF. Las usan el modelo de texto y el codificador de T2U.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "gguf_lite.hpp"
#include "kernels.hpp"

namespace seamless {

// Lee tensores del GGUF como float32 comprobando el numero de elementos.
class WeightLoader {
public:
  WeightLoader(const GgufFile& g, std::string* error) : g_(g), error_(error) {}
  bool ok() const { return ok_; }
  std::size_t params() const { return params_; }

  bool Fetch(const std::string& name, std::size_t expect, std::vector<float>* dst);
  void Ln(const std::string& prefix, int dim, LayerNorm* ln);
  void Lin(const std::string& prefix, int out, int in, bool bias, Linear* l);

private:
  const GgufFile& g_;
  std::string* error_;
  bool ok_ = true;
  std::size_t params_ = 0;
};

struct Mha {
  Linear q, k, v, o;
};

struct EncLayer {
  LayerNorm sa_ln;
  Mha sa;
  LayerNorm ffn_ln;
  Linear fc1, fc2;
};

struct DecLayer {
  LayerNorm sa_ln;
  Mha sa;
  LayerNorm ca_ln;
  Mha ca;
  LayerNorm ffn_ln;
  Linear fc1, fc2;
};

void LoadMha(WeightLoader& ld, const std::string& prefix, int hidden, Mha* m);
void LoadEncLayer(WeightLoader& ld, const std::string& prefix, int hidden,
                  int ffn, EncLayer* l);
void LoadDecLayer(WeightLoader& ld, const std::string& prefix, int hidden,
                  int ffn, DecLayer* l);

// Suma las posiciones sinusoidales de fairseq: fila i recibe la posicion
// first_pos + i (las posiciones empiezan en 1; 0 es el relleno).
void AddSinusoidal(float* x, int rows, int dim, int first_pos);

// Predictor de duracion (VariancePredictor): conv -> relu -> LN, dos veces, y
// una proyeccion lineal a un escalar por posicion (log-duracion).
struct VariancePredictor {
  Linear c1, c2, proj;
  LayerNorm ln1, ln2;
  int in_dim = 0, hidden = 0, kernel = 3;
};
void LoadVariancePredictor(WeightLoader& ld, const std::string& prefix,
                           int in_dim, int hidden, int kernel,
                           VariancePredictor* vp);
// x: [T, in_dim]. Devuelve la duracion entera (>= 1) de cada posicion:
// clamp(round(expm1(log_dur)), min = 1).
void PredictDurations(const VariancePredictor& vp, const float* x, int T,
                      std::vector<int>* durations);

// Pila de capas de codificador (pre-LN, ReLU) sobre h [N, hidden], con
// LayerNorm final. h debe tener Pad4(N) filas.
void RunEncoder(const std::vector<EncLayer>& layers, const LayerNorm& final_ln,
                float* h, int N, int hidden, int heads, int ffn);

}  // namespace seamless
