// Sin HIP: todo en la CPU.
#include "gpu.hpp"

namespace seamless::gpu {
bool Enabled() { return false; }
std::string DeviceName() { return ""; }
bool Linear(const float*, int, const Weight&, const float*, int, int, float*) { return false; }
bool Attention(const float*, int, const float*, const float*, int, int, int, bool,
               int, const float*, int, int, float*) {
  return false;
}
std::unique_ptr<BatchDecodeSession> CreateBatchSession(
    const DecoderRef&, int, int, int, const std::vector<const float*>&,
    const std::vector<const float*>&) { return nullptr; }

bool DecoderPrefill(const DecoderRef&, int, const float*, const int*, int, std::vector<float>*) { return false; }

bool RunT2uEncoder(const std::vector<T2uEncLayerRef>&, const float*, const float*, int, int, int, float*, int) { return false; }

bool RunT2uDecoder(const T2uRef&, const float*, int, std::vector<int>*) { return false; }

std::vector<std::unique_ptr<DecodeSession>> CreateBeamSessions(
    const DecoderRef&, int, int, const std::vector<const float*>&,
    const std::vector<const float*>&, int) {
  return {};
}
bool RunVocoder(const VocoderRef&, const float*, int, std::vector<float>*) { return false; }
bool RunSpeechEncoder(const SpeechEncRef&, const float*, int, std::vector<float>*, int*) { return false; }
void ReleaseAll() {}
Stats GetStats() { return {}; }
std::unique_ptr<DecodeSession> CreateDecodeSession(
    const DecoderRef&, int, int, const std::vector<const float*>&,
    const std::vector<const float*>&) {
  return nullptr;
}
}  // namespace seamless::gpu
