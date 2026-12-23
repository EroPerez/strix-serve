#include "seamless_model.hpp"

#include "gpu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cctype>
#include <map>

namespace seamless {

namespace {

constexpr const char* kPrefix = "seamless_m4t_v2.";

double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int Meta(const GgufFile& g, const char* key, int fallback) {
  return static_cast<int>(g.GetInt(std::string(kPrefix) + key, fallback));
}

// ISO 639-1 y nombres en ingles -> codigo de 3 letras de SeamlessM4T.
const std::map<std::string, std::string>& Aliases() {
  static const std::map<std::string, std::string> m = {
      {"en", "eng"}, {"es", "spa"}, {"fr", "fra"}, {"de", "deu"},
      {"pt", "por"}, {"it", "ita"}, {"zh", "cmn"}, {"ja", "jpn"},
      {"ko", "kor"}, {"ru", "rus"}, {"ar", "arb"}, {"hi", "hin"},
      {"tr", "tur"}, {"nl", "nld"}, {"pl", "pol"}, {"uk", "ukr"},
      {"vi", "vie"}, {"id", "ind"}, {"sv", "swe"}, {"da", "dan"},
      {"fi", "fin"}, {"el", "ell"}, {"he", "heb"}, {"cs", "ces"},
      {"ro", "ron"}, {"hu", "hun"}, {"th", "tha"}, {"fa", "pes"},
      {"bn", "ben"}, {"ur", "urd"}, {"ta", "tam"}, {"te", "tel"},
      {"sw", "swh"}, {"ca", "cat"}, {"bg", "bul"}, {"hr", "hrv"},
      {"sk", "slk"}, {"sl", "slv"}, {"sr", "srp"}, {"lt", "lit"},
      {"lv", "lvs"}, {"et", "est"}, {"no", "nob"}, {"nb", "nob"},
      {"ms", "zsm"}, {"af", "afr"}, {"cy", "cym"}, {"ga", "gle"},
      {"is", "isl"}, {"mt", "mlt"}, {"gl", "glg"}, {"eu", "eus"},
      {"english", "eng"}, {"spanish", "spa"}, {"french", "fra"},
      {"german", "deu"}, {"portuguese", "por"}, {"italian", "ita"},
      {"chinese", "cmn"}, {"mandarin", "cmn"}, {"japanese", "jpn"},
      {"korean", "kor"}, {"russian", "rus"}, {"arabic", "arb"},
      {"hindi", "hin"}, {"turkish", "tur"}, {"dutch", "nld"},
      {"zh-cn", "cmn"}, {"zh-tw", "cmn_Hant"}, {"yue", "yue"}};
  return m;
}

}  // namespace

SeamlessModel::~SeamlessModel() {
  // Los pesos de la GPU se identifican por direccion: soltarlos antes de que
  // otro modelo pueda reutilizar esas direcciones.
  gpu::ReleaseAll();
}

std::size_t SeamlessModel::parameter_count() const {
  return (speech_ ? speech_->parameter_count() : 0) +
         (text_ ? text_->parameter_count() : 0) +
         (units_ ? units_->parameter_count() : 0) +
         (vocoder_ ? vocoder_->parameter_count() : 0);
}

bool SeamlessModel::HasSpeechLanguage(const std::string& code) const {
  return std::find(vocoder_langs_.begin(), vocoder_langs_.end(), code) !=
         vocoder_langs_.end();
}

std::unique_ptr<SeamlessModel> SeamlessModel::Open(const std::string& path,
                                                   std::string* error) {
  std::unique_ptr<SeamlessModel> m(new SeamlessModel());
  m->gguf_ = GgufFile::Open(path, error);
  if (!m->gguf_) return nullptr;
  const GgufFile& g = *m->gguf_;
  if (g.GetString("general.architecture") != "seamless_m4t_v2") {
    if (error != nullptr) *error = path + ": general.architecture is not seamless_m4t_v2";
    return nullptr;
  }
  m->tokenizer_ = Tokenizer::FromGguf(g, error);
  if (!m->tokenizer_) return nullptr;
  m->max_new_tokens_ = Meta(g, "generation.max_new_tokens", 256);
  if (const char* cs = std::getenv("SEAMLESS_M4T_CHUNK_SECONDS")) m->set_chunk_seconds(std::atof(cs));
  if (const char* nb = std::getenv("SEAMLESS_M4T_NUM_BEAMS"))
    m->num_beams_ = std::max(1, std::min(16, std::atoi(nb)));

  EncoderConfig ec;
  ec.hidden = Meta(g, "hidden_size", ec.hidden);
  ec.heads = Meta(g, "speech_encoder_attention_heads", ec.heads);
  ec.layers = Meta(g, "speech_encoder_layers", ec.layers);
  ec.ffn = Meta(g, "speech_encoder_intermediate_size", ec.ffn);
  ec.conv_kernel = Meta(g, "conv_depthwise_kernel_size", ec.conv_kernel);
  ec.left_positions = Meta(g, "left_max_position_embeddings", ec.left_positions);
  ec.right_positions = Meta(g, "right_max_position_embeddings", ec.right_positions);
  ec.adapter_kernel = Meta(g, "adaptor_kernel_size", ec.adapter_kernel);
  ec.adapter_stride = Meta(g, "adaptor_stride", ec.adapter_stride);
  ec.adapter_layers = Meta(g, "num_adapter_layers", ec.adapter_layers);
  ec.feature_dim = Meta(g, "feature_projection_input_dim", ec.feature_dim);

  const GgufFile* gp = m->gguf_.get();
  TensorSource source = [gp](const std::string& name, Tensor* out,
                             std::string* err) {
    const GgufTensor* t = gp->FindTensor(name);
    if (t == nullptr) {
      if (err != nullptr) *err = "missing tensor " + name;
      return false;
    }
    out->shape.clear();
    for (auto it = t->dims.rbegin(); it != t->dims.rend(); ++it)
      out->shape.push_back(static_cast<std::int64_t>(*it));
    if (out->allow_raw && t->type == static_cast<std::uint32_t>(GgufType::kF16)) {
      out->h16 = reinterpret_cast<const std::uint16_t*>(t->data);
      out->raw_elements = static_cast<std::size_t>(t->elements);
      return true;
    }
    if (out->allow_raw && t->type == static_cast<std::uint32_t>(GgufType::kQ8_0) &&
        t->dims.size() == 2 && t->dims[0] % 32 == 0) {
      out->q8 = t->data;
      out->raw_elements = static_cast<std::size_t>(t->elements);
      return true;
    }
    return gp->ToFloat(*t, &out->data, err);
  };
  m->speech_ = SpeechEncoder::Load(source, ec, error);
  if (!m->speech_) return nullptr;

  TextConfig tc;
  tc.hidden = Meta(g, "hidden_size", tc.hidden);
  tc.heads = Meta(g, "encoder_attention_heads", tc.heads);
  tc.ffn = Meta(g, "encoder_ffn_dim", tc.ffn);
  tc.enc_layers = Meta(g, "encoder_layers", tc.enc_layers);
  tc.dec_layers = Meta(g, "decoder_layers", tc.dec_layers);
  tc.vocab = Meta(g, "vocab_size", tc.vocab);
  m->text_ = TextModel::Load(g, tc, true, error);
  if (!m->text_) return nullptr;

  UnitConfig uc;
  uc.hidden = Meta(g, "hidden_size", uc.hidden);
  uc.heads = Meta(g, "t2u_encoder_attention_heads", uc.heads);
  uc.ffn = Meta(g, "t2u_encoder_ffn_dim", uc.ffn);
  uc.enc_layers = Meta(g, "t2u_encoder_layers", uc.enc_layers);
  uc.dec_layers = Meta(g, "t2u_decoder_layers", uc.dec_layers);
  uc.vocab = Meta(g, "t2u_vocab_size", uc.vocab);
  uc.char_vocab = Meta(g, "char_vocab_size", uc.char_vocab);
  uc.var_hidden = Meta(g, "t2u_variance_predictor_hidden_dim", uc.var_hidden);
  uc.var_kernel = Meta(g, "t2u_variance_predictor_kernel_size", uc.var_kernel);
  uc.eos = Meta(g, "t2u_eos_token_id", uc.eos);
  uc.pad = Meta(g, "t2u_pad_token_id", uc.pad);
  uc.offset = Meta(g, "vocoder_offset", uc.offset);
  m->units_ = UnitModel::Load(g, uc, error);
  if (!m->units_) return nullptr;

  VocoderConfig vc;
  vc.unit_vocab = Meta(g, "unit_hifi_gan_vocab_size", vc.unit_vocab);
  vc.unit_dim = Meta(g, "unit_embed_dim", vc.unit_dim);
  vc.lang_dim = Meta(g, "lang_embed_dim", vc.lang_dim);
  vc.spkr_dim = Meta(g, "spkr_embed_dim", vc.spkr_dim);
  vc.num_langs = Meta(g, "vocoder_num_langs", vc.num_langs);
  vc.num_spkrs = Meta(g, "vocoder_num_spkrs", vc.num_spkrs);
  vc.var_kernel = Meta(g, "variance_predictor_kernel_size", vc.var_kernel);
  vc.initial_channel = Meta(g, "upsample_initial_channel", vc.initial_channel);
  vc.leaky = static_cast<float>(g.GetFloat("seamless_m4t_v2.leaky_relu_slope", vc.leaky));
  m->vocoder_ = Vocoder::Load(g, vc, error);
  if (!m->vocoder_) return nullptr;
  m->vocoder_langs_ = g.GetStringArray("seamless_m4t_v2.lang.vocoder.names");
  m->vocoder_lang_ids_ = g.GetIntArray("seamless_m4t_v2.lang.vocoder.ids");
  m->t2u_eos_ = uc.eos;
  m->t2u_pad_ = uc.pad;
  m->unit_offset_ = uc.offset;
  return m;
}

std::string SeamlessModel::ResolveLanguage(const std::string& lang) const {
  std::string s;
  for (char c : lang) s += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  while (!s.empty() && s.front() == '_') s.erase(s.begin());
  while (!s.empty() && s.back() == '_') s.pop_back();
  if (s.size() >= 4 && s.front() == '_') s = s.substr(1);
  if (s.size() > 2 && s.rfind("__", 0) == 0) s = s.substr(2);
  if (HasLanguage(s)) return s;
  auto it = Aliases().find(s);
  if (it != Aliases().end() && HasLanguage(it->second)) return it->second;
  const auto dash = s.find_first_of("-_");
  if (dash != std::string::npos) {  // es-MX -> es
    auto it2 = Aliases().find(s.substr(0, dash));
    if (it2 != Aliases().end() && HasLanguage(it2->second)) return it2->second;
  }
  return "";
}

bool SeamlessModel::HasLanguage(const std::string& code) const {
  return !code.empty() && tokenizer_->TextLangId(code) >= 0;
}

bool SeamlessModel::TranslateText(const std::string& text, const std::string& src,
                                  const std::string& tgt, int max_new,
                                  TextResult* out, std::string* error) const {
  const int sl = tokenizer_->TextLangId(src), tl = tokenizer_->TextLangId(tgt);
  if (sl < 0 || tl < 0) {
    if (error != nullptr)
      *error = "unsupported language: " + (sl < 0 ? src : tgt);
    return false;
  }
  std::vector<int> in{sl};
  for (int id : tokenizer_->Encode(text)) in.push_back(id);
  in.push_back(Tokenizer::kEos);
  const double t0 = NowMs();
  std::vector<float> enc;
  if (!text_->Encode(in, &enc, error)) return false;
  const double t1 = NowMs();
  if (!text_->Generate(enc.data(), static_cast<int>(in.size()),
                       {Tokenizer::kEos, tl}, max_new > 0 ? max_new : max_new_tokens_,
                       &out->ids, error, num_beams_))
    return false;
  out->encode_ms = t1 - t0;
  out->decode_ms = NowMs() - t1;
  out->input_frames = static_cast<int>(in.size());
  out->text = tokenizer_->Decode(out->ids);
  return true;
}

namespace {
// Puntos de corte [0, ..., samples] para trozos de ~chunk muestras: cada corte va en
// el tramo mas silencioso (ventanas de 100 ms) de los ultimos 5 s del trozo. Propio:
// transformers no trocea.
std::vector<std::size_t> ChunkBounds(const float* pcm, std::size_t samples, std::size_t chunk) {
  const std::size_t kWin = 160, kBack = 5 * 16000, kMin = 16000;  // 10 ms, 5 s, 1 s
  // Por defecto el corte cae en la pausa mas larga (frames de 10 ms con energia < 5 % de la
  // mediana del audio, >= 150 ms) de [chunk/2, chunk]; sin pausa se usa la ventana mas
  // silenciosa de los ultimos 5 s. SEAMLESS_M4T_CHUNK_MODE=quiet fuerza solo lo segundo.
  const char* mode = std::getenv("SEAMLESS_M4T_CHUNK_MODE");
  const bool pause_mode = mode == nullptr || std::string(mode) != "quiet";
  std::vector<double> fe;
  double thr = 0;
  if (pause_mode) {
    fe.resize(samples / kWin);
    for (std::size_t f = 0; f < fe.size(); ++f) {
      double e = 0;
      for (std::size_t i = 0; i < kWin; ++i) e += static_cast<double>(pcm[f * kWin + i]) * pcm[f * kWin + i];
      fe[f] = e;
    }
    std::vector<double> sorted = fe;
    std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
    thr = sorted.empty() ? 0 : 0.05 * sorted[sorted.size() / 2];
  }
  std::vector<std::size_t> cuts{0};
  std::size_t begin = 0;
  while (begin < samples) {
    std::size_t end = std::min(samples, begin + chunk);
    if (samples - end < kMin) end = samples;  // no dejar un resto minimo
    if (end < samples) {
      bool done = false;
      if (pause_mode) {
        const std::size_t lo_f = (begin + std::max(kMin, chunk / 2)) / kWin, hi_f = end / kWin;
        std::size_t best_len = 14, best_mid = 0;  // pausas de al menos 150 ms
        for (std::size_t f = lo_f; f < hi_f;) {
          if (fe[f] >= thr) { ++f; continue; }
          std::size_t g = f;
          while (g < hi_f && fe[g] < thr) ++g;
          if (g - f >= best_len) { best_len = g - f; best_mid = (f + g) / 2; }
          f = g;
        }
        if (best_mid > 0) { end = best_mid * kWin; done = true; }
      }
      if (!done) {
        const std::size_t lo = std::max(begin + kMin, end > kBack ? end - kBack : 0);
        std::size_t best = end;
        double best_e = 1e300;
        for (std::size_t p = lo; p + 10 * kWin <= end; p += kWin) {
          double e = 0;
          for (std::size_t i = 0; i < 10 * kWin; ++i) e += static_cast<double>(pcm[p + i]) * pcm[p + i];
          if (e < best_e) { best_e = e; best = p + 5 * kWin; }
        }
        end = best;
      }
    }
    cuts.push_back(end);
    begin = end;
  }
  return cuts;
}
}  // namespace

bool SeamlessModel::TranslateSpeech(const float* pcm, std::size_t samples,
                                    const std::string& tgt, int max_new,
                                    TextResult* out, std::string* error,
                                    const DumpFn& dump) const {
  const int tl = tokenizer_->TextLangId(tgt);
  if (tl < 0) {
    if (error != nullptr) *error = "unsupported language: " + tgt;
    return false;
  }
  // Audios largos: se parten en trozos (ver ChunkBounds) y se unen los textos.
  if (chunk_samples_ > 0 && samples > chunk_samples_ + chunk_samples_ / 4) {
    const std::vector<std::size_t> cuts = ChunkBounds(pcm, samples, chunk_samples_);
    TextResult total;
    std::string joined;
    for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
      TextResult one;
      if (!TranslateSpeech(pcm + cuts[i], cuts[i + 1] - cuts[i], tgt, max_new, &one, error)) return false;
      if (!one.text.empty()) joined += (joined.empty() ? "" : " ") + one.text;
      total.ids.insert(total.ids.end(), one.ids.begin(), one.ids.end());
      total.features_ms += one.features_ms;
      total.encode_ms += one.encode_ms;
      total.decode_ms += one.decode_ms;
      total.input_frames += one.input_frames;
    }
    total.text = joined;
    *out = std::move(total);
    return true;
  }
  const double t0 = NowMs();
  std::vector<float> feats;
  int frames = 0;
  if (!ComputeFbank(pcm, samples, &feats, &frames, error)) return false;
  const double t1 = NowMs();
  std::vector<float> states;
  int n = 0;
  if (!speech_->Encode(feats.data(), frames, &states, &n, dump, error)) return false;
  const double t2 = NowMs();
  if (!text_->Generate(states.data(), n, {Tokenizer::kEos, tl},
                       max_new > 0 ? max_new : max_new_tokens_, &out->ids, error, num_beams_))
    return false;
  out->features_ms = t1 - t0;
  out->encode_ms = t2 - t1;
  out->decode_ms = NowMs() - t2;
  out->input_frames = n;
  out->text = tokenizer_->Decode(out->ids);
  return true;
}

bool SeamlessModel::Synthesize(const std::vector<int>& seq, const float* enc,
                               int S, const std::string& tgt, int speaker,
                               SpeechResult* out, std::string* error) const {
  const auto it = std::find(vocoder_langs_.begin(), vocoder_langs_.end(), tgt);
  if (it == vocoder_langs_.end() ||
      static_cast<std::size_t>(it - vocoder_langs_.begin()) >= vocoder_lang_ids_.size()) {
    if (error != nullptr) *error = "language has no speech output: " + tgt;
    return false;
  }
  const int vocoder_lang = static_cast<int>(vocoder_lang_ids_[it - vocoder_langs_.begin()]);
  if (seq.size() < 3) {
    if (error != nullptr) *error = "the translation is empty";
    return false;
  }
  const double t0 = NowMs();
  std::vector<float> hidden;
  if (!text_->DecoderHidden(std::vector<int>(seq.begin(), seq.end() - 1), enc, S,
                            &hidden, error))
    return false;
  if (!units_->Generate(seq, hidden.data(), *tokenizer_, &out->units, error))
    return false;
  const double t1 = NowMs();
  std::vector<int> units = out->units;
  for (int& u : units) {
    if (u == t2u_eos_) u = t2u_pad_;
    if (u != t2u_pad_) u -= unit_offset_;
  }
  if (!vocoder_->Synthesize(units, t2u_pad_, vocoder_lang, speaker, &out->wav,
                            &out->trimmed_samples, error))
    return false;
  out->t2u_ms = t1 - t0;
  out->vocoder_ms = NowMs() - t1;
  return true;
}

bool SeamlessModel::TextToSpeech(const std::string& text, const std::string& src,
                                 const std::string& tgt, int speaker, int max_new,
                                 SpeechResult* out, std::string* error) const {
  const int sl = tokenizer_->TextLangId(src), tl = tokenizer_->TextLangId(tgt);
  if (sl < 0 || tl < 0) {
    if (error != nullptr) *error = "unsupported language: " + (sl < 0 ? src : tgt);
    return false;
  }
  std::vector<int> in{sl};
  for (int id : tokenizer_->Encode(text)) in.push_back(id);
  in.push_back(Tokenizer::kEos);
  const double t0 = NowMs();
  std::vector<float> enc;
  if (!text_->Encode(in, &enc, error)) return false;
  const double t1 = NowMs();
  if (!text_->Generate(enc.data(), static_cast<int>(in.size()),
                       {Tokenizer::kEos, tl}, max_new > 0 ? max_new : max_new_tokens_,
                       &out->text.ids, error, num_beams_))
    return false;
  out->text.encode_ms = t1 - t0;
  out->text.decode_ms = NowMs() - t1;
  out->text.input_frames = static_cast<int>(in.size());
  out->text.text = tokenizer_->Decode(out->text.ids);
  return Synthesize(out->text.ids, enc.data(), static_cast<int>(in.size()), tgt,
                    speaker, out, error);
}

bool SeamlessModel::SpeechToSpeech(const float* pcm, std::size_t samples,
                                   const std::string& tgt, int speaker,
                                   int max_new, SpeechResult* out,
                                   std::string* error) const {
  const int tl = tokenizer_->TextLangId(tgt);
  if (tl < 0) {
    if (error != nullptr) *error = "unsupported language: " + tgt;
    return false;
  }
  if (chunk_samples_ > 0 && samples > chunk_samples_ + chunk_samples_ / 4) {
    // Audio largo: un trozo a la vez; se unen textos, unidades y ondas.
    const std::vector<std::size_t> cuts = ChunkBounds(pcm, samples, chunk_samples_);
    SpeechResult total;
    std::string joined;
    for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
      SpeechResult one;
      if (!SpeechToSpeech(pcm + cuts[i], cuts[i + 1] - cuts[i], tgt, speaker, max_new, &one, error))
        return false;
      if (!one.text.text.empty()) joined += (joined.empty() ? "" : " ") + one.text.text;
      total.text.ids.insert(total.text.ids.end(), one.text.ids.begin(), one.text.ids.end());
      total.units.insert(total.units.end(), one.units.begin(), one.units.end());
      const std::size_t keep = std::min(one.trimmed_samples, one.wav.size());
      total.wav.insert(total.wav.end(), one.wav.begin(), one.wav.begin() + keep);
      total.text.features_ms += one.text.features_ms;
      total.text.encode_ms += one.text.encode_ms;
      total.text.decode_ms += one.text.decode_ms;
      total.text.input_frames += one.text.input_frames;
      total.t2u_ms += one.t2u_ms;
      total.vocoder_ms += one.vocoder_ms;
    }
    total.text.text = joined;
    total.trimmed_samples = total.wav.size();
    *out = std::move(total);
    return true;
  }
  const double t0 = NowMs();
  std::vector<float> feats;
  int frames = 0;
  if (!ComputeFbank(pcm, samples, &feats, &frames, error)) return false;
  const double t1 = NowMs();
  std::vector<float> states;
  int n = 0;
  if (!speech_->Encode(feats.data(), frames, &states, &n, nullptr, error)) return false;
  const double t2 = NowMs();
  if (!text_->Generate(states.data(), n, {Tokenizer::kEos, tl},
                       max_new > 0 ? max_new : max_new_tokens_, &out->text.ids, error, num_beams_))
    return false;
  out->text.features_ms = t1 - t0;
  out->text.encode_ms = t2 - t1;
  out->text.decode_ms = NowMs() - t2;
  out->text.input_frames = n;
  out->text.text = tokenizer_->Decode(out->text.ids);
  return Synthesize(out->text.ids, states.data(), n, tgt, speaker, out, error);
}

}  // namespace seamless
