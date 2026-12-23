#pragma GCC optimize("O3")
#include "transformer.hpp"

#include <cmath>
#include <cstring>

namespace seamless {

bool WeightLoader::Fetch(const std::string& name, std::size_t expect,
                         std::vector<float>* dst) {
  if (!ok_) return false;
  const GgufTensor* t = g_.FindTensor(name);
  if (t == nullptr) {
    if (error_ != nullptr) *error_ = "missing tensor " + name;
    return ok_ = false;
  }
  if (t->elements != expect) {
    if (error_ != nullptr)
      *error_ = name + ": expected " + std::to_string(expect) + " values, found " +
                std::to_string(t->elements);
    return ok_ = false;
  }
  if (!g_.ToFloat(*t, dst, error_)) return ok_ = false;
  params_ += expect;
  return true;
}

void WeightLoader::Ln(const std::string& p, int dim, LayerNorm* ln) {
  Fetch(p + ".weight", dim, &ln->gamma);
  Fetch(p + ".bias", dim, &ln->beta);
}

void WeightLoader::Lin(const std::string& p, int out, int in, bool bias,
                       Linear* l) {
  l->out = out;
  l->in = in;
  const std::size_t n = static_cast<std::size_t>(out) * in;
  const GgufTensor* t = ok_ ? g_.FindTensor(p + ".weight") : nullptr;
  if (t != nullptr && t->type == static_cast<std::uint32_t>(GgufType::kF16) &&
      t->elements == n && UseLazyWeights()) {
    l->h16 = reinterpret_cast<const std::uint16_t*>(t->data);
    params_ += n;
  } else if (t != nullptr && t->type == static_cast<std::uint32_t>(GgufType::kQ8_0) &&
             t->elements == n && in % 32 == 0 && UseLazyWeights()) {
    l->q8 = t->data;
    params_ += n;
  } else {
    Fetch(p + ".weight", n, &l->w);
  }
  if (bias) Fetch(p + ".bias", out, &l->b);
}

void LoadMha(WeightLoader& ld, const std::string& p, int hidden, Mha* m) {
  ld.Lin(p + ".q_proj", hidden, hidden, true, &m->q);
  ld.Lin(p + ".k_proj", hidden, hidden, true, &m->k);
  ld.Lin(p + ".v_proj", hidden, hidden, true, &m->v);
  ld.Lin(p + ".out_proj", hidden, hidden, true, &m->o);
}

void LoadEncLayer(WeightLoader& ld, const std::string& p, int hidden, int ffn,
                  EncLayer* l) {
  ld.Ln(p + ".self_attn_layer_norm", hidden, &l->sa_ln);
  LoadMha(ld, p + ".self_attn", hidden, &l->sa);
  ld.Ln(p + ".ffn_layer_norm", hidden, &l->ffn_ln);
  ld.Lin(p + ".ffn.fc1", ffn, hidden, true, &l->fc1);
  ld.Lin(p + ".ffn.fc2", hidden, ffn, true, &l->fc2);
}

void LoadDecLayer(WeightLoader& ld, const std::string& p, int hidden, int ffn,
                  DecLayer* l) {
  ld.Ln(p + ".self_attn_layer_norm", hidden, &l->sa_ln);
  LoadMha(ld, p + ".self_attn", hidden, &l->sa);
  ld.Ln(p + ".cross_attention_layer_norm", hidden, &l->ca_ln);
  LoadMha(ld, p + ".cross_attention", hidden, &l->ca);
  ld.Ln(p + ".ffn_layer_norm", hidden, &l->ffn_ln);
  ld.Lin(p + ".ffn.fc1", ffn, hidden, true, &l->fc1);
  ld.Lin(p + ".ffn.fc2", hidden, ffn, true, &l->fc2);
}

void AddSinusoidal(float* x, int rows, int dim, int first_pos) {
  // Misma aritmetica float32 que M2M100SinusoidalPositionalEmbedding.
  const int half = dim / 2;
  const float step = static_cast<float>(-(std::log(10000.0) / (half - 1)));
  std::vector<float> freq(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) freq[i] = std::exp(static_cast<float>(i) * step);
  ParallelFor(rows, [&](std::int64_t b, std::int64_t e) {
    for (std::int64_t r = b; r < e; ++r) {
      const float pos = static_cast<float>(first_pos + r);
      float* xr = x + r * dim;
      for (int i = 0; i < half; ++i) {
        const float angle = pos * freq[i];
        xr[i] += std::sin(angle);
        xr[half + i] += std::cos(angle);
      }
    }
  });
}

void LoadVariancePredictor(WeightLoader& ld, const std::string& p, int in_dim,
                           int hidden, int kernel, VariancePredictor* vp) {
  vp->in_dim = in_dim;
  vp->hidden = hidden;
  vp->kernel = kernel;
  ld.Lin(p + ".conv1", hidden, in_dim * kernel, true, &vp->c1);
  ld.Ln(p + ".ln1", hidden, &vp->ln1);
  ld.Lin(p + ".conv2", hidden, hidden * kernel, true, &vp->c2);
  ld.Ln(p + ".ln2", hidden, &vp->ln2);
  ld.Lin(p + ".proj", 1, hidden, true, &vp->proj);
}

void PredictDurations(const VariancePredictor& vp, const float* x, int T,
                      std::vector<int>* durations) {
  const int hid = vp.hidden, pad = vp.kernel / 2;
  std::vector<float> a, b(static_cast<std::size_t>(Pad4(T)) * hid, 0.0f);
  Conv1d(x, T, vp.in_dim, vp.c1, vp.kernel, 1, pad, 1, &a);
  Relu(a.data(), T, hid);
  ApplyLayerNorm(a.data(), T, hid, vp.ln1, b.data());
  Conv1d(b.data(), T, hid, vp.c2, vp.kernel, 1, pad, 1, &a);
  Relu(a.data(), T, hid);
  ApplyLayerNorm(a.data(), T, hid, vp.ln2, b.data());
  std::vector<float> y(static_cast<std::size_t>(Pad4(T)), 0.0f);
  Forward(b.data(), T, vp.proj, y.data());
  durations->assign(static_cast<std::size_t>(T), 1);
  for (int t = 0; t < T; ++t) {
    const float d = std::nearbyint(std::expm1(y[t]));  // redondeo par, como torch.round
    (*durations)[t] = d < 1.0f ? 1 : static_cast<int>(d);
  }
}

void RunEncoder(const std::vector<EncLayer>& layers, const LayerNorm& final_ln,
                float* h, int N, int hidden, int heads, int ffn) {
  const int hd = hidden / heads;
  Buf tmp(N, hidden), tmp2(N, hidden), q(N, hidden), k(N, hidden),
      v(N, hidden), ctx(N, hidden), mid(N, ffn);
  for (const EncLayer& L : layers) {
    ApplyLayerNorm(h, N, hidden, L.sa_ln, tmp.get());
    Forward(tmp.get(), N, L.sa.q, q.get());
    Forward(tmp.get(), N, L.sa.k, k.get());
    Forward(tmp.get(), N, L.sa.v, v.get());
    Attention(q.get(), N, k.get(), v.get(), N, heads, hd, false, 0, nullptr, 0,
              0, ctx.get());
    Forward(ctx.get(), N, L.sa.o, tmp2.get());
    AddScaled(h, tmp2.get(), N, hidden, 1.0f);
    ApplyLayerNorm(h, N, hidden, L.ffn_ln, tmp.get());
    Forward(tmp.get(), N, L.fc1, mid.get());
    Relu(mid.get(), N, ffn);
    Forward(mid.get(), N, L.fc2, tmp2.get());
    AddScaled(h, tmp2.get(), N, hidden, 1.0f);
  }
  ApplyLayerNorm(h, N, hidden, final_ln, tmp.get());
  std::memcpy(h, tmp.get(), static_cast<std::size_t>(N) * hidden * sizeof(float));
}

}  // namespace seamless
