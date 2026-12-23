// Servidor HTTP minimo de voz a voz para SeamlessM4T v2 (sin Gufo): Gufo no tiene
// una capacidad de traduccion de voz a voz, asi que esta herramienta la expone.
//
//   seamless_server MODELO.gguf [--port 8095] [--host 127.0.0.1]
//
//   POST /v1/audio/speech-to-speech?language=spa[&speaker=0..199]
//        cuerpo: WAV (audio/wav) o multipart/form-data con `file` y, opcional,
//        `language` y `speaker`. Responde un WAV mono de 16 kHz (audio/wav) y las
//        cabeceras X-Text (texto traducido, URL-escapado) y X-Units.
//   POST /v1/audio/translations?language=eng
//        igual, pero responde JSON {"text": ...} (voz a texto; trocea los audios
//        largos en silencios). Ambos aceptan `beams` (1-16, busqueda con haz).
//   GET  /health, GET /v1/languages
// Atiende una peticion a la vez. Sin autenticacion: escucha solo en 127.0.0.1
// salvo que se indique otro --host.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "../src/seamless_model.hpp"

namespace {

constexpr std::size_t kMaxBody = 64u << 20;  // 64 MiB

struct Request {
  std::string method, path;
  std::map<std::string, std::string> query, headers;
  std::string body;
};

std::string UrlDecode(const std::string& s) {
  std::string o;
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
      i += 2;
    } else if (s[i] == '+') {
      o += ' ';
    } else {
      o += s[i];
    }
  }
  return o;
}

std::string UrlEncode(const std::string& s) {
  static const char* hex = "0123456789ABCDEF";
  std::string o;
  for (unsigned char c : s) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      o += static_cast<char>(c);
    } else {
      o += '%'; o += hex[c >> 4]; o += hex[c & 15];
    }
  }
  return o;
}

std::string Lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool ReadRequest(int fd, Request* r) {
  std::string buf;
  char tmp[65536];
  std::size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
    if (n <= 0) return false;
    buf.append(tmp, static_cast<std::size_t>(n));
    header_end = buf.find("\r\n\r\n");
    if (buf.size() > (1u << 20) && header_end == std::string::npos) return false;
  }
  std::string head = buf.substr(0, header_end);
  r->body = buf.substr(header_end + 4);
  std::size_t eol = head.find("\r\n");
  std::string line = head.substr(0, eol);
  std::size_t sp1 = line.find(' '), sp2 = line.rfind(' ');
  if (sp1 == std::string::npos || sp2 <= sp1) return false;
  r->method = line.substr(0, sp1);
  std::string target = line.substr(sp1 + 1, sp2 - sp1 - 1);
  std::size_t q = target.find('?');
  r->path = target.substr(0, q);
  if (q != std::string::npos) {
    std::string qs = target.substr(q + 1);
    std::size_t pos = 0;
    while (pos <= qs.size()) {
      std::size_t amp = qs.find('&', pos);
      std::string kv = qs.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
      std::size_t eq = kv.find('=');
      if (!kv.empty())
        r->query[UrlDecode(kv.substr(0, eq))] = eq == std::string::npos ? "" : UrlDecode(kv.substr(eq + 1));
      if (amp == std::string::npos) break;
      pos = amp + 1;
    }
  }
  while (eol != std::string::npos) {
    std::size_t next = head.find("\r\n", eol + 2);
    std::string h = head.substr(eol + 2, next == std::string::npos ? std::string::npos : next - eol - 2);
    std::size_t c = h.find(':');
    if (c != std::string::npos) {
      std::size_t v = h.find_first_not_of(' ', c + 1);
      r->headers[Lower(h.substr(0, c))] = v == std::string::npos ? "" : h.substr(v);
    }
    eol = next;
  }
  std::size_t want = 0;
  auto it = r->headers.find("content-length");
  if (it != r->headers.end()) want = static_cast<std::size_t>(std::strtoull(it->second.c_str(), nullptr, 10));
  if (want > kMaxBody) return false;
  while (r->body.size() < want) {
    ssize_t n = ::recv(fd, tmp, sizeof tmp, 0);
    if (n <= 0) return false;
    r->body.append(tmp, static_cast<std::size_t>(n));
  }
  r->body.resize(want);
  return true;
}

void Send(int fd, int code, const char* status, const std::string& type, const std::string& body,
          const std::string& extra = "") {
  char head[512];
  int n = std::snprintf(head, sizeof head,
                        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n",
                        code, status, type.c_str(), body.size(), extra.c_str());
  std::string out(head, static_cast<std::size_t>(n));
  out += body;
  for (std::size_t off = 0; off < out.size();) {
    ssize_t w = ::send(fd, out.data() + off, out.size() - off, MSG_NOSIGNAL);
    if (w <= 0) return;
    off += static_cast<std::size_t>(w);
  }
}

std::string JsonEscape(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += static_cast<char>(c);
    }
  }
  return o;
}

void Error(int fd, int code, const char* status, const std::string& msg) {
  Send(fd, code, status, "application/json", "{\"error\":{\"message\":\"" + JsonEscape(msg) + "\"}}");
}

// multipart/form-data: devuelve el contenido de la parte `name` (o falso).
bool Part(const Request& r, const std::string& name, std::string* value) {
  auto ct = r.headers.find("content-type");
  if (ct == r.headers.end() || ct->second.find("multipart/form-data") == std::string::npos) return false;
  std::size_t b = ct->second.find("boundary=");
  if (b == std::string::npos) return false;
  std::string boundary = "--" + ct->second.substr(b + 9);
  if (!boundary.empty() && boundary.back() == '"') boundary.pop_back();
  if (boundary.size() > 2 && boundary[2] == '"') boundary.erase(2, 1);
  std::size_t pos = 0;
  while ((pos = r.body.find(boundary, pos)) != std::string::npos) {
    pos += boundary.size();
    if (r.body.compare(pos, 2, "--") == 0) break;
    std::size_t he = r.body.find("\r\n\r\n", pos);
    if (he == std::string::npos) break;
    std::string h = r.body.substr(pos, he - pos);
    std::size_t end = r.body.find("\r\n" + boundary, he + 4);
    if (end == std::string::npos) break;
    if (h.find("name=\"" + name + "\"") != std::string::npos) {
      *value = r.body.substr(he + 4, end - he - 4);
      return true;
    }
    pos = end;
  }
  return false;
}

std::string Param(const Request& r, const std::string& name, const std::string& def = "") {
  auto it = r.query.find(name);
  if (it != r.query.end()) return it->second;
  std::string v;
  if (Part(r, name, &v)) return v;
  return def;
}

// WAV (PCM16/PCM24/float32) -> mono float a 16 kHz.
bool DecodeWav(const std::string& d, std::vector<float>* pcm, std::string* err) {
  auto u16 = [&](std::size_t o) { return static_cast<unsigned>(static_cast<unsigned char>(d[o]) | (static_cast<unsigned char>(d[o + 1]) << 8)); };
  auto u32 = [&](std::size_t o) { return u16(o) | (u16(o + 2) << 16); };
  if (d.size() < 44 || d.compare(0, 4, "RIFF") != 0 || d.compare(8, 4, "WAVE") != 0) {
    *err = "the body is not a WAV file"; return false;
  }
  unsigned fmt = 0, ch = 0, rate = 0, bits = 0;
  std::size_t data = 0, dlen = 0;
  for (std::size_t o = 12; o + 8 <= d.size();) {
    std::size_t len = u32(o + 4);
    if (d.compare(o, 4, "fmt ") == 0 && o + 24 <= d.size()) {
      fmt = u16(o + 8); ch = u16(o + 10); rate = u32(o + 12); bits = u16(o + 22);
      if (fmt == 0xFFFE && len >= 26 && o + 34 <= d.size()) fmt = u16(o + 32);
    } else if (d.compare(o, 4, "data") == 0) {
      data = o + 8; dlen = std::min(len, d.size() - data); break;
    }
    o += 8 + len + (len & 1);
  }
  if (data == 0 || ch == 0 || rate == 0) { *err = "WAV without fmt/data"; return false; }
  const std::size_t bytes = bits / 8, frames = dlen / (bytes * ch);
  if (!((fmt == 1 && (bits == 16 || bits == 24)) || (fmt == 3 && bits == 32))) {
    *err = "unsupported WAV format (PCM16, PCM24 or float32)"; return false;
  }
  std::vector<float> mono(frames);
  for (std::size_t i = 0; i < frames; ++i) {
    float sum = 0;
    for (unsigned c = 0; c < ch; ++c) {
      const unsigned char* p = reinterpret_cast<const unsigned char*>(d.data() + data + (i * ch + c) * bytes);
      float v;
      if (fmt == 3) { std::memcpy(&v, p, 4); }
      else if (bits == 16) { v = static_cast<int16_t>(p[0] | (p[1] << 8)) / 32768.0f; }
      else { int32_t x = (p[0] << 8) | (p[1] << 16) | (static_cast<int32_t>(p[2]) << 24); v = x / 2147483648.0f; }
      sum += v;
    }
    mono[i] = sum / static_cast<float>(ch);
  }
  if (rate != 16000 && frames > 1) {  // interpolacion lineal
    const double ratio = 16000.0 / rate;
    std::vector<float> out(static_cast<std::size_t>(frames * ratio));
    for (std::size_t i = 0; i < out.size(); ++i) {
      double x = i / ratio; std::size_t i0 = static_cast<std::size_t>(x);
      std::size_t i1 = std::min(i0 + 1, frames - 1); double f = x - i0;
      out[i] = static_cast<float>(mono[i0] * (1 - f) + mono[i1] * f);
    }
    mono.swap(out);
  }
  *pcm = std::move(mono);
  return true;
}

std::string EncodeWav16k(const float* x, std::size_t n) {
  std::string o(44 + n * 2, '\0');
  auto p32 = [&](std::size_t at, uint32_t v) { std::memcpy(&o[at], &v, 4); };
  auto p16 = [&](std::size_t at, uint16_t v) { std::memcpy(&o[at], &v, 2); };
  std::memcpy(&o[0], "RIFF", 4); p32(4, static_cast<uint32_t>(36 + n * 2));
  std::memcpy(&o[8], "WAVEfmt ", 8); p32(16, 16); p16(20, 1); p16(22, 1);
  p32(24, 16000); p32(28, 32000); p16(32, 2); p16(34, 16);
  std::memcpy(&o[36], "data", 4); p32(40, static_cast<uint32_t>(n * 2));
  for (std::size_t i = 0; i < n; ++i) {
    float v = std::max(-1.0f, std::min(1.0f, x[i]));
    p16(44 + i * 2, static_cast<uint16_t>(static_cast<int16_t>(std::lrintf(v * 32767.0f))));
  }
  return o;
}

void Handle(int fd, seamless::SeamlessModel& model) {
  Request r;
  if (!ReadRequest(fd, &r)) { Error(fd, 400, "Bad Request", "malformed or too large request"); return; }
  if (r.method == "GET" && r.path == "/health") { Send(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}"); return; }
  if (r.method == "GET" && r.path == "/v1/languages") {
    std::string j = "{\"speech\":[";
    const auto& l = model.SpeechLanguages();
    for (std::size_t i = 0; i < l.size(); ++i) j += (i ? ",\"" : "\"") + l[i] + "\"";
    Send(fd, 200, "OK", "application/json", j + "]}");
    return;
  }
  const bool s2st = r.path == "/v1/audio/speech-to-speech", s2tt = r.path == "/v1/audio/translations";
  if (r.method != "POST" || !(s2st || s2tt)) { Error(fd, 404, "Not Found", "unknown endpoint"); return; }

  std::string wav_bytes;
  if (!Part(r, "file", &wav_bytes)) wav_bytes = r.body;
  std::vector<float> pcm; std::string err;
  if (!DecodeWav(wav_bytes, &pcm, &err)) { Error(fd, 400, "Bad Request", err); return; }
  if (pcm.size() > (s2tt ? 3600u : 300u) * 16000) {
    Error(fd, 400, "Bad Request", s2tt ? "audio longer than 3600 s" : "audio longer than 300 s");
    return;
  }
  if (!Param(r, "beams").empty()) model.set_num_beams(std::atoi(Param(r, "beams").c_str()));
  const std::string lang = model.ResolveLanguage(Param(r, "language", "eng"));
  if (lang.empty()) { Error(fd, 400, "Bad Request", "unsupported language"); return; }
  const int speaker = std::atoi(Param(r, "speaker", "0").c_str());
  if (speaker < 0 || speaker > 199) { Error(fd, 400, "Bad Request", "speaker must be 0-199"); return; }
  if (s2tt) {
    seamless::TextResult t;
    if (!model.TranslateSpeech(pcm.data(), pcm.size(), lang, model.default_max_new_tokens(), &t, &err)) {
      Error(fd, 422, "Unprocessable Entity", err); return;
    }
    Send(fd, 200, "OK", "application/json", "{\"text\":\"" + JsonEscape(t.text) + "\"}");
    return;
  }
  if (!model.HasSpeechLanguage(lang)) { Error(fd, 400, "Bad Request", "the language has no speech output"); return; }
  seamless::SpeechResult out;
  if (!model.SpeechToSpeech(pcm.data(), pcm.size(), lang, speaker, model.default_max_new_tokens(), &out, &err)) {
    Error(fd, 422, "Unprocessable Entity", err); return;
  }
  std::fprintf(stderr, "s2st %.1fs -> %s: \"%s\" (encoder %.0f ms, decoder %.0f ms, t2u %.0f ms, vocoder %.0f ms)\n",
               pcm.size() / 16000.0, lang.c_str(), out.text.text.c_str(), out.text.encode_ms,
               out.text.decode_ms, out.t2u_ms, out.vocoder_ms);
  Send(fd, 200, "OK", "audio/wav", EncodeWav16k(out.wav.data(), out.trimmed_samples),
       "X-Text: " + UrlEncode(out.text.text) + "\r\nX-Units: " + std::to_string(out.units.size()) + "\r\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "uso: %s MODELO.gguf [--port N] [--host IP]\n", argv[0]); return 2; }
  std::string host = "127.0.0.1"; int port = 8095;
  for (int i = 2; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--port")) port = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--host")) host = argv[i + 1];
  }
  signal(SIGPIPE, SIG_IGN);
  std::string error;
  auto model = seamless::SeamlessModel::Open(argv[1], &error);
  if (!model) { std::fprintf(stderr, "no se pudo abrir el modelo: %s\n", error.c_str()); return 1; }
  int s = ::socket(AF_INET, SOCK_STREAM, 0), one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(static_cast<uint16_t>(port));
  if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1 ||
      bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(s, 8) != 0) {
    std::perror("bind/listen"); return 1;
  }
  std::fprintf(stderr, "seamless_server escuchando en %s:%d\n", host.c_str(), port);
  for (;;) {
    int c = ::accept(s, nullptr, nullptr);
    if (c < 0) continue;
    timeval tv{60, 0}; setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    Handle(c, *model);
    ::close(c);
  }
}
