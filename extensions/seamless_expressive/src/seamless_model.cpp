#include "seamless_model.hpp"

#include <algorithm>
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

std::size_t SeamlessModel::parameter_count() const {
  return (speech_ ? speech_->parameter_count() : 0) +
         (text_ ? text_->parameter_count() : 0);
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
                       &out->ids, error))
    return false;
  out->encode_ms = t1 - t0;
  out->decode_ms = NowMs() - t1;
  out->input_frames = static_cast<int>(in.size());
  out->text = tokenizer_->Decode(out->ids);
  return true;
}

bool SeamlessModel::TranslateSpeech(const float* pcm, std::size_t samples,
                                    const std::string& tgt, int max_new,
                                    TextResult* out, std::string* error,
                                    const DumpFn& dump) const {
  const int tl = tokenizer_->TextLangId(tgt);
  if (tl < 0) {
    if (error != nullptr) *error = "unsupported language: " + tgt;
    return false;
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
                       max_new > 0 ? max_new : max_new_tokens_, &out->ids, error))
    return false;
  out->features_ms = t1 - t0;
  out->encode_ms = t2 - t1;
  out->decode_ms = NowMs() - t2;
  out->input_frames = n;
  out->text = tokenizer_->Decode(out->ids);
  return true;
}

}  // namespace seamless
