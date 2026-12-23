# seamless_m4t_v2: Gufo extension

Speech providers for Gufo that run SeamlessM4T v2 large from the GGUF produced by
`tools/seamless_to_gguf.py`:

* `seamless-m4t-v2` (speech recognition, `/v1/audio/transcriptions`): speech to text,
  either transcription or translation into another language.
* `seamless-m4t-v2-tts` (speech synthesis, `/v1/audio/speech`): text to speech, with
  optional translation (text to speech in another language).

Inference is written in plain C++ (no ggml, no torch): tokenizer, speech encoder, text
encoder/decoder, T2U and vocoder. On AMD GPUs it is accelerated with HIP.

> SeamlessM4T v2 weights are CC-BY-NC 4.0 (non-commercial use only). The code of this
> extension is MIT (see `LICENSE`).

## Status

| Component | Status |
|---|---|
| SentencePiece BPE tokenizer + `nmt_nfkc` normalization (the model's precompiled table) | done; 614 strings identical to sentencepiece |
| fbank features + w2v-BERT 2.0 speech encoder (24 conformer layers + x8 adapter) | done, verified layer by layer |
| NLLB text encoder and decoder (24 + 24 layers, KV cache, greedy and beam search) | done; 22 cases identical token by token (11 greedy, 11 with 5 beams) |
| T2U (6-layer encoder + duration predictor + non-autoregressive decoder) | done; units identical |
| HiFi-GAN unit vocoder (CodeHiFiGAN) | done; waveform relative RMS error < 2e-5 |
| GPU (HIP): resident speech encoder (fp16 GEMM), resident text decoder, vocoder, attention | done, see Benchmarks |
| Beam search (`SEAMLESS_M4T_NUM_BEAMS`), same algorithm as transformers 5.x | done; verified against `num_beams=5` |
| Long-audio chunking for speech to text (`SEAMLESS_M4T_CHUNK_SECONDS`, default 7 s, pause-aware cuts) | done; own design, tuned on three Earnings-21 calls (see Benchmarks) |
| Host memory: F16 and Q8_0 weights stay memory-mapped (no fp32 expansion) when a GPU is used | done; RSS 13.5 GB → ~0.6 GB at load (F16), ~2.3 GB peak with Q8_0 |
| Beam search batched on the GPU (all beams in one pass over the weights, log-softmax and top-K on the device) | done; same tokens as HF |
| T2U encoder, T2U decoder and the text-decoder pass that feeds it on the GPU | done; units identical |
| Long-audio chunking for speech to speech | done (same design as speech to text) |

### What is exposed in Gufo

* **Speech to text** (`/v1/audio/transcriptions`): the `language` parameter is the
  **output** language. If it matches the spoken language the result is a transcription,
  otherwise a translation. Accepts `es`, `spa`, `Spanish`, `es-MX`... Without
  `language`, `SEAMLESS_M4T_DEFAULT_LANGUAGE` or `eng` is used (the model does not
  detect the spoken language). Audio longer than ~9 s is cut at the longest pause
  (>= 150 ms, energy below 5 % of the median) in the second half of each chunk of at most 7 s,
  falling back to the quietest 100 ms of the last 5 s, and the texts are joined
  (`SEAMLESS_M4T_CHUNK_SECONDS`, `0` disables; `SEAMLESS_M4T_CHUNK_MODE=quiet` uses only the fallback); the limit is now 3600 s (speech to speech included). `SEAMLESS_M4T_NUM_BEAMS=N` (1-16) turns on beam
  search for every request (Gufo has no per-request parameter for it).
* **Text to speech** (`/v1/audio/speech`): `language` = language of the text (English
  by default); `voice` = output language plus an optional speaker, e.g. `spa`,
  `fra:12` (0-199) or `same` (same language). Returns 16 kHz WAV.
* **Speech to speech**: Gufo has no capability or endpoint for it. Passing the source
  audio as `reference_audio` to `/v1/audio/speech` was tried and is **not possible**:
  Gufo requires a non-empty `input` and treats reference audio as voice cloning (it asks
  for `reference_text`). Hence the separate `tools/seamless_server` (below). It is also
  available in the library (`SeamlessModel::SpeechToSpeech`) and in
  `tools/seamless_cli s2st`.

Example:

    curl -s http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
      -d '{"model":"seamless-m4t-v2-tts","input":"Hello, how are you today?",
           "voice":"spa","language":"en","response_format":"wav"}' -o hello.wav

### Speech-to-speech server (outside Gufo)

    MAIN=seamless_server tools/build_cli_gpu.sh ./seamless_server   # or build_cli.sh (CPU)
    ./seamless_server MODEL.gguf --port 8095                         # 127.0.0.1 only by default

    # WAV in the body (or multipart with `file`); language = output language
    curl -s "http://127.0.0.1:8095/v1/audio/speech-to-speech?language=spa&speaker=0" \
      -H 'Content-Type: audio/wav' --data-binary @input.wav -o output.wav
    curl -s "http://127.0.0.1:8095/v1/audio/translations?language=fra" --data-binary @input.wav   # JSON {"text":...}
    # add &beams=5 to either endpoint for beam search

It returns a 16 kHz mono WAV; the translated text is in the `X-Text` header
(URL-escaped). It accepts PCM16/24 or float32 WAV at any sample rate and channel count
(converted to 16 kHz mono), up to 3600 s on both endpoints (long audio is chunked). It serves one request at a time and has no
authentication: do not expose it outside the machine. Measured on GPU: 6 s of audio in
~0.7 s once warm (encoder 0.10 s, decoder 0.38 s, T2U 0.11 s, vocoder 0.12 s). It does
not go through Gufo, LiteLLM or Open WebUI.

### Known limits

* At most 256 new tokens per chunk. Beam search uses `length_penalty = 1.0` and
  `early_stopping = False` (the transformers defaults); no sampling, no other logits
  processors.
* One input string per request.
* Chunking is our own design (transformers does not chunk). It helps a lot on long
  inputs (a 41 s concatenation of six clips collapsed into a repetition loop without it
  and was transcribed in full with chunks), but cuts can still fall inside a
  sentence and the model is sentence-level, so no WER claim is made.
* T2U character counts use an approximation of `str.isalpha/isnumeric` for single
  non-Latin characters (`src/t2u.cpp`); it only affects the duration of rare
  punctuation marks.
* With a GPU and an **F16** GGUF the weights are not expanded on the host: the GPU
  uploads the memory-mapped fp16 tensors as they are; with a Q8_0 GGUF the raw blocks
  are uploaded and dequantized to fp16 on the device. F32 GGUFs and CPU-only runs still
  expand to float32 in RAM (~13.5 GB RSS for the F16 model).
* The speech encoder runs its matrix products in fp16 with fp32 accumulation on the GPU
  (see Correctness). Beam search runs all beams in one pass, but its log-softmax/top-K
  kernel and the cache reordering still make 5 beams cost ~2× greedy per token.
* The GPU is dropped automatically on any HIP error. Switches: `SEAMLESS_M4T_GPU=0` (all),
  `SEAMLESS_M4T_GPU_DECODER=0`, `SEAMLESS_M4T_GPU_ENCODER=0`, `SEAMLESS_M4T_GPU_VOCODER=0`, `SEAMLESS_M4T_GPU_T2U=0`,
  `SEAMLESS_M4T_FP16_GEMM=0` (encoder products in fp32), `SEAMLESS_M4T_LAZY_WEIGHTS=0`
  (expand weights on the host).

## Verification against transformers

`tools/verify_pipeline.sh` generates golden data with `SeamlessM4Tv2Model` (F32,
offline), builds `tools/seamless_cli` with the compiler from the Gufo image and compares
everything: tokenizer (14 cases + 600 random strings against sentencepiece), text to
text (6 pairs, greedy and 5 beams), speech to text (5, greedy and 5 beams), and text to
speech and speech to speech (4: ids, units and waveform).

    tools/verify_pipeline.sh HF_MODEL_DIR MODEL.gguf dir_with_es_en_short.wav          # CPU
    tools/verify_pipeline.sh HF_MODEL_DIR MODEL.gguf dir_with_es_en_short.wav --gpu    # GPU

`tools/verify_encoder.sh` compares the speech encoder stage by stage (fbank, 24 layers,
adapter) with `SeamlessM4Tv2SpeechEncoder`:

    tools/verify_encoder.sh HF_MODEL_DIR MODEL.gguf audio.wav        # F16
    tools/verify_encoder.sh HF_MODEL_DIR MODEL-q8_0.gguf audio.wav --q8

Both scripts need podman, the Gufo image and an image with torch + transformers +
sentencepiece (`REF_IMAGE`, default `localhost/seamless-m4t-api:latest`).
`tools/seamless_cli` (`tokenize`, `t2tt`, `s2tt`, `t2st`, `s2st`, `tensors`) is built
with `tools/build_cli.sh` (CPU) or `tools/build_cli_gpu.sh` (HIP) and does not depend on
Gufo. Results are in the next section.

Debug variables: `SEAMLESS_M4T_DUMP_DIR=/path` (encoder stages as raw float32; this
forces the CPU encoder unless `SEAMLESS_M4T_GPU_ENCODER=force`, which dumps only the
final output), `SEAMLESS_M4T_PROFILE=1` (time per category), `SEAMLESS_M4T_THREADS=N`,
`SEAMLESS_M4T_BEAM_DEBUG=1` (beam search trace).

## Tests and benchmarks

Everything below was measured on one machine: AMD Ryzen AI Max+ 395 (16 cores / 32
threads), Radeon 8060S (gfx1151), ~31 GB system RAM, Gufo 0.44.0 (extension API
0.3.122), F16 GGUF. Reference data comes from HuggingFace `transformers`
(`SeamlessM4Tv2Model`, F32, offline; greedy and `num_beams=5`), generated by
`tools/reference_generate.py`. Timings are single runs, not averages, so expect a few
percent of noise; "first" means the first request after load (it includes uploading
weights to the GPU).

### Correctness against transformers

Run with `tools/verify_pipeline.sh` (CPU and `--gpu`). Both builds: **0 failures**.

| Stage | Cases | Criterion | Result |
|---|---|---|---|
| Tokenizer (SentencePiece BPE + `nmt_nfkc`) | 14 hand-written + 600 random strings in the script (3000 in an earlier ad-hoc run) | identical ids to `sentencepiece` | all identical |
| Text to text (T2TT) | 6 pairs (eng→spa, spa→eng, eng→fra, deu→eng, eng→cmn, spa→por) | identical token ids | all identical |
| Text to text, 5 beams | the same 6 pairs | identical token ids | all identical (HF beam search differs from greedy in 1 of 6: spa→por) |
| Speech to text (S2TT / ASR) | 5 (es→eng, en→eng, short clip, es→spa, en→spa) | identical token ids | all identical |
| Speech to text, 5 beams | the same 5 | identical token ids | all identical (differs from greedy in 3 of 5) |
| Text to speech (T2ST) | 2 | text ids, unit ids, waveform | ids and units identical; waveform rel. RMS 2.0e-6 / 9.1e-7 (CPU), 8.8e-6 / 6.0e-6 (GPU, GPU vocoder) |
| Speech to speech (S2ST) | 2 | text ids, unit ids, waveform | ids and units identical; waveform rel. RMS 1.9e-6 / 1.7e-6 (CPU), 1.1e-5 / 1.1e-5 (GPU) |
| Speech encoder, stage by stage (`tools/verify_encoder.sh`) | 1 clip, 24 layers | rel. RMS vs `SeamlessM4Tv2SpeechEncoder` | fbank 7.4e-8, final output 2.7e-6 (F16); 7.0e-3 (Q8_0) |

GPU speech-encoder precision: the GPU encoder multiplies in fp16 (weights are F16
already; activations are rounded to fp16, accumulation is fp32). Compared with the CPU
fp32 encoder on one clip, the final output has relative RMS error 1.6e-3 (cosine
0.9999988), between the F16 (2.7e-6) and Q8_0 (7e-3) figures above, and every
token-for-token check still passes. `SEAMLESS_M4T_FP16_GEMM=0` keeps those products in
fp32 (encoder 0.17 s instead of 0.09 s for a 5 s clip).

Waveform lengths (full and trimmed) also match exactly (e.g. 20480, 19520, 93760 and
51840 samples). Example outputs: "Hola, ¿cómo estás hoy? Espero que todo vaya bien."
(eng→spa), "I'd like a glass of water, please." (deu→eng), "非常感谢您的帮助."
(eng→cmn).

Bugs these checks caught during development: ffmpeg WAVs have a 78-byte header, not 44
(the loader now walks the RIFF chunks); consecutive unknown characters must collapse
into a single `<unk>` (116 of 3000 random strings failed before the fix).

### End-to-end tests through the real Gufo server

The extension was built with `gufo extension install` and loaded in `gufo serve asr` /
`gufo serve tts` (container, GPU devices passed through).

| Request | Result |
|---|---|
| ASR, Spanish clip, `language=es` | HTTP 200, correct transcript |
| ASR, same clip, `language=en` | HTTP 200, English translation |
| ASR, English clip, `language=fr` | HTTP 200, French translation |
| ASR, no `language` | HTTP 200, English output (default) |
| ASR, `language=xx` | HTTP 400 (`invalid_transcription_request`) |
| ASR, 8 ms clip | HTTP 400, "audio shorter than 25 ms" |
| ASR, 8 kHz stereo MP3 | HTTP 200 (downmixed and resampled by Gufo) |
| ASR, 62 s clip | HTTP 200, chunked into 7 s pieces, full transcript (ten repetitions of the phrase) |
| TTS, `voice=same`, `spa` and default voice | HTTP 200, 16 kHz mono WAV |
| TTS, unknown voice | HTTP 400 |
| Round trip: synthesized WAV fed back to ASR | original text recovered ("Hello, how are you today?", "Hola, ¿cómo estás hoy?") |
| `reference_audio` on `/v1/audio/speech` for speech to speech | **not possible**: HTTP 400 (`missing_input`, then `missing_reference_text`); Gufo treats it as voice cloning |

Beam search through Gufo (`SEAMLESS_M4T_NUM_BEAMS=5`): HTTP 200, same texts as the
verified CLI (e.g. en→es "Hola, es una prueba corta del codificador de voz ..."). A Q8_0
GGUF served through Gufo also works (HTTP 200, same transcript as F16 on the test clip,
RSS 2.3 GiB after requests against 3.5 GiB with F16).

Standalone `tools/seamless_server` (speech to speech, GPU): WAV body and multipart
upload both work; `beams=5` works; a 41.5 s audio (six clips joined) is chunked and
returns 22.4 s of speech whose back-translation reproduces the content in 4.8 s total; `language=xx` and a non-WAV body return clear errors; the translated
WAVs transcribed back to the expected text.

### Benchmarks

**Text decoder (greedy, KV cache), 25 tokens.**

| Implementation | Time per token |
|---|---|
| CPU, 16 threads (AVX-512 build via `target_clones`) | ~74 ms |
| GPU, only linear layers offloaded (fp32 hipBLAS, host↔device copies) | 45–53 ms |
| GPU, resident decoder (fp16 weights, fp32 math, KV cache on device) | ~11.5 ms (289 ms for 25 tokens) → ~6.4× faster than CPU |

**Speech encoder (24 conformer layers + adapter).**

| Audio | CPU | GPU: matrix products + attention only | GPU: resident, fp32 products | GPU: resident, fp16 products (default) |
|---|---|---|---|---|
| 6.3 s (`en.wav`) | ~0.5 s | 0.35–0.43 s | 0.17 s | **0.09 s** |
| 62 s | 14 s (GEMM 3 s, attention 10 s) | 4.1 s (GEMM 2.1–2.4 s, attention 0.8–0.9 s) | 2.0–2.3 s | **1.4 s** |

History of the 62 s case: a first GPU attention kernel (one block per query) was slower
than the CPU (17–20 s); a tiled online-softmax kernel (64-key tiles in LDS) took attention
from ~14 s to ~0.9 s; keeping all 24 layers, the adapter and the final norm on the
device removed the host↔device copies and CPU layer norms; fp16 products with fp32
accumulation roughly halved the rest. What remains for 62 s is mostly attention.

**HTTP ASR through Gufo, GPU, greedy** (`encoder_ms` / `decoder_ms` from the server log).

| Request | Total | Encoder | Decoder | Tokens |
|---|---|---|---|---|
| 5.1 s clip, first | 922 ms | 437 ms | 481 ms | 23 |
| 5.1 s clip, warm | 414 ms | 98 ms | 313 ms | 23 |
| 6.3 s clip → French | 401 ms | 94 ms | 305 ms | 24 |
| 62.6 s clip (chunked, 255 tokens) | 4.2 s | 995 ms | 3147 ms | 255 |
| 41.5 s, six clips joined (chunked) | 2.2 s | 668 ms | 1507 ms | 123 |

For comparison, the previous version (host-expanded weights, GPU products only) took
672 ms warm for the 5.1 s clip and 3.6 s for the 62.6 s clip with its text collapsed to
one sentence (no chunking).

**Beam search (`SEAMLESS_M4T_NUM_BEAMS=5`, GPU), 5.1 s clip, 29 tokens:** 0.94 s total
warm over HTTP (decoder 0.81 s, ~28 ms/token vs ~13 ms greedy). The first version ran each
beam as its own decoder step and took 1.7 s (decoder 1.65 s, ~71 ms/token); batching the
beams in one pass over the weights (`GemvHalfB`), reordering their KV caches with one
gather kernel per layer and doing log-softmax + top-K on the device brought it to ~2×
greedy. A two-phase multi-block top-K, activations in LDS for the batched GEMV and a
batch-size-specialised kernel were tried afterwards and only moved the decoder from
~0.75 s to ~0.71 s; profiling shows ~20 ms of GPU time per token against ~12 ms for greedy
(5 sequences' attention, KV-cache gather and the 256k-row LM head), plus ~6 ms of host
bookkeeping per token.

**Word error rate on a real long recording (Earnings-21).** One earnings call from the
public `Revai/earnings21` dataset (CC-BY-SA 4.0): file `4386541`, 18.3 min, 16 kHz mono,
2781 reference words (downloaded only for this test, not stored in the repository).
Greedy, F16 GGUF, GPU, English audio with `language=eng`. WER is a plain word-level
edit distance after lower-casing and stripping punctuation, with no number or
spelling normalization (so digits vs. words and "okay"/"ok" count as errors); it is a
relative figure for comparing chunk sizes, not a benchmark number. A second, normalized
WER (spelled-out numbers folded to digits, `%`/`$` expanded, hyphens split, fillers
`uh`/`um` dropped, common British spellings unified; 2736 reference words after
normalization) is given in the last column.

| Chunk | Words out | WER | Normalized WER | Time (encoder + decoder) |
|---|---|---|---|---|
| 4 s | 2989 | 26.3 % | 23.8 % | 22.3 s + 59.9 s |
| 6 s | 2910 | 21.3 % | 17.9 % | 19.5 s + 54.9 s |
| **8 s (default)** | 2856 | **18.1 %** | **14.6 %** | 18.6 s + 51.0 s |
| 10 s | 2821 | 18.9 % | 15.1 % | 18.9 s + 49.2 s |
| 12 s | 2745 | 22.8 % | not run | 18.7 s + 46.7 s |
| 20 s | 2382 | 31.7 % | 30.4 % | 18.4 s + 40.2 s |
| 30 s | 1955 | 47.2 % | 44.6 % | 20.0 s + 32.7 s |
| 8 s, 5 beams | 2882 | 17.7 % | not run | 18.9 s + 102.5 s |
| 10 s, 5 beams | 2823 | 17.7 % | not run | 18.9 s + 95.4 s |

**Two more calls (same dataset, `4387332` 21.8 min and `4392809` 24.0 min, 4025 and 4068
reference words).** Normalized WER (improved normalizer: also expands contractions and
folds ordinals; call 1 re-scored with it) per chunk length, greedy, F16, GPU:

| Chunk | Call 1 (`4386541`) | Call 2 (`4387332`) | Call 3 (`4392809`) | Mean |
|---|---|---|---|---|
| 4 s | 24.2 % | 35.2 % | 34.3 % | 31.2 % |
| 5 s | not run | 27.5 % | 29.7 % | n/a |
| 6 s | 18.0 % | 28.1 % | 26.2 % | 24.1 % |
| **8 s (default)** | **14.3 %** | 30.5 % | 28.2 % | 24.3 % |
| 10 s | 14.6 % | 40.5 % | 36.2 % | 30.4 % |
| 12 s | not run | 46.4 % | 40.3 % | n/a |

The two new calls are much harder (absolute WER 26-30 % at best: noisy lines, `[inaudible]`
segments in the reference, and some hallucinated sentences on short or silent chunks), and
they prefer 5-6 s, while call 1 prefers 8-10 s. Chunks of 10 s or more are clearly worse
on the two noisy calls. The mean over the three calls puts 6 s and 8 s within 0.2 points of
each other, so 8 s stays as the default (best on the cleanest call, no significant loss on
the others); `SEAMLESS_M4T_CHUNK_SECONDS=6` is a reasonable choice for noisy telephone audio.

**Pause-aware cuts.** The cut point matters as much as the length. Instead of the quietest
100 ms window, the cut now goes to the longest pause of the second half of the chunk (the
old rule remains the fallback and `SEAMLESS_M4T_CHUNK_MODE=quiet`). Normalized WER, same
three calls, greedy, F16, GPU:

| Max chunk | Call 1 | Call 2 | Call 3 | Mean | Quietest-window rule, mean |
|---|---|---|---|---|---|
| 5 s | 17.2 % | 24.4 % | 27.7 % | 23.1 % | n/a |
| 6 s | 14.4 % | 24.5 % | 19.9 % | 19.6 % | 24.1 % |
| **7 s (default)** | 13.2 % | 21.8 % | 22.8 % | **19.3 %** | not run |
| 8 s | 11.9 % | 24.6 % | 27.2 % | 21.2 % | 24.3 % |
| 10 s | 12.6 % | 23.4 % | 30.6 % | 22.2 % | 30.4 % |
| 12 s | 12.7 % | 27.3 % | 29.4 % | 23.1 % | n/a |

Cutting in real pauses lowers the mean by about 5 points at the same length and flattens
the curve (10-12 s no longer collapse). 6 s and 7 s are within noise of each other; 7 s
was picked. Caveats: three calls from one dataset, WER normalization is approximate
(call 3 reads 22.8 % in the end-to-end default run vs. 22.8 % in the table, same value),
and the figures from the earlier tables above used the old cut rule. Full
`verify_pipeline.sh --gpu` against the transformers golden data: 0 failures.

Long chunks lose words (the model is trained on sentence-sized inputs and summarizes
or stops early: 30 s chunks drop 30 % of the words), very short ones cut words in half
and hurt context, so the optimum is around 8–10 s. The default changed from 10 s to 8 s
on this evidence; it comes from a single recording and a single speaker mix, so treat
the exact optimum as approximate. Real-time factor of the whole pass: ~7.5× faster than
real time (18.3 min in ~2.3 min including decoding). Beams help by 0.4 points here and
double the decoder time.

**Speech to speech (`seamless_server`, GPU), 6.3 s input → Spanish, 290 units:**

| Run | Encoder | Decoder | T2U | Vocoder | Wall (HTTP) |
|---|---|---|---|---|---|
| first | 479 ms | 570 ms | 144 ms | 122 ms | 1.3 s |
| warm | 96 ms | 376 ms | 110 ms | 116 ms | **0.70 s** |
| warm, 5 beams | 96 ms | 838 ms | 118 ms | 120 ms | 1.2 s |

History of the warm run: 1.8 s (encoder 326 ms, vocoder 874 ms) → 0.8 s with the
resident encoder and vocoder → 0.70 s. T2U went from ~210 ms to ~100 ms by moving its
encoder and decoder (6 post-LN layers with 7-tap convolutions) to the GPU (fp32 products, so the
units stay identical) and by running the teacher-forced text-decoder pass that feeds it
(`DecoderPrefill`: all tokens at once, cross K/V computed on the device) on the GPU as
well; that pass dropped from ~125 ms to ~40 ms.

Chunked long audio (`seamless_server`, GPU): 41.5 s in → 22.4 s of speech out in 4.8 s.

**Load and memory** (Gufo log). Model load 172–347 ms (2.7 s before), RSS ~585 MiB
right after loading. Peak RSS of the CLI for one speech-to-text request with lazy weights
(default) against `SEAMLESS_M4T_LAZY_WEIGHTS=0`: F16 GGUF 3.6 GB vs 13.7 GB, Q8_0 GGUF
2.3 GB vs 11.8 GB (memory-mapped weights are counted as they are touched and can be
evicted). Device memory was not measured
separately: the figure the log reports includes other processes.

**How the GPU path works.** The speech encoder, the text decoder and the vocoder are
resident on the device. Weights are the F16 tensors of the GGUF uploaded once as they
are (hipBLAS runs in fp32 for the text layers after converting a layer at a time, and
in fp16 with fp32 accumulation for the speech encoder). The decoder keeps its KV cache
and runs a whole step on one queue, returning only the token id (or the logits for beam
search). Also on the device: the T2U decoder, the batched prefill pass for T2U and the
Q8_0 → fp16 dequantization. Still on the CPU: fbank (1.5 ms for 5 s, 27 ms for 62 s, so
not worth moving), the tokenizer, the T2U duration predictor (3–5 ms), embeddings and
beam bookkeeping.

### Not covered / caveats

* Only the F16 GGUF was checked end to end; Q8_0 was checked on the speech encoder only,
  and Q8_0/F32 GGUFs do not get the lazy-weight memory savings.
* Q8_0 GGUFs were checked for consistency (lazy upload gives the same tokens as the eager
  fp32 expansion, and works through Gufo) but not against the HF reference, which is F32.
* Beam search was verified on 11 cases (4 of which differ from greedy output in HF) with
  transformers 5.27.1; other versions changed this algorithm before, so a transformers
  upgrade may require regenerating the data.
* Chunking has no reference implementation; it was evaluated by WER on three 18-24 min recordings (see Benchmarks) and qualitatively on a 41 s concatenation.
* Single clip per speech case; no WER/BLEU evaluation, only exact agreement with the
  reference implementation on the listed cases.
* Benchmarks are single runs on one machine. No end-to-end CPU-only HTTP ASR run was
  timed; for a 5 s clip it can be estimated as encoder (~0.5 s) plus 25 × 74 ms
  decoder (~2.4 s in total). CPU-only numbers for the new features (beams, chunking) were
  checked for correctness (0 failures) but not timed.
* T2U character counts use an approximation of Python's `isalpha`/`isnumeric` for rare
  non-Latin single-character pieces.

## Get the model

The extension does not download anything: it loads a GGUF that you produce once from the
original Hugging Face weights (`facebook/seamless-m4t-v2-large`, CC-BY-NC 4.0, non-commercial
use only; the GGUF inherits that license). Python 3 and numpy are enough; steps and details
are in [`tools/SEAMLESS_GGUF.md`](../../tools/SEAMLESS_GGUF.md):

    hf download facebook/seamless-m4t-v2-large \
      model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
      config.json generation_config.json preprocessor_config.json \
      sentencepiece.bpe.model spm_char_lang38_tc.model --local-dir SRC
    python3 -I tools/seamless_to_gguf.py convert SRC models/seamless-m4t-v2-large-f16.gguf --type f16
    python3 -I tools/seamless_to_gguf.py verify  SRC models/seamless-m4t-v2-large-f16.gguf

`--type` is `f32`, `f16` (4.4 GiB, recommended) or `q8_0` (2.6 GiB, same transcripts in the
tests). Put the GGUF in a directory of its own and pass that directory to
`gufo serve asr --model DIR` (see "Try it"). Do not commit the weights or the GGUF.

## Build and install

The Gufo image already ships the compiler, CMake and the SDK; nothing needs to be
installed on the host. Tested with Gufo 0.44.0 (extension API 0.3.122).

    EXT=$HOME/.local/share/gufo/extensions        # or your engine's extensions directory
    mkdir -p "$EXT"
    podman run --rm --userns=keep-id:uid=1000,gid=1000 \
      -e GUFO_EXTENSIONS_DIR=/ext-out \
      -v "$PWD/extensions/seamless_m4t_v2:/src/seamless_m4t_v2:z" \
      -v "$EXT:/ext-out:z" \
      ghcr.io/gufo-org/toolboxes/gufo-runtime:latest \
      gufo extension install /src/seamless_m4t_v2 --yes

Rebuild it after updating Gufo. When the Gufo SDK provides HIP, `src/gpu.hip` is
compiled in; otherwise `src/gpu_stub.cpp` is used and everything runs on the CPU.

## Try it

    gufo extension list                         # seamless_m4t_v2 [installed, ready]
    gufo diagnose | grep seamless               # provider seamless-m4t-v2: available
    gufo serve asr --model /path/to/dir         # directory containing the .gguf
    curl -F file=@audio.wav -F language=es -F model=seamless-m4t-v2 \
      http://127.0.0.1:8080/v1/audio/transcriptions
    gufo serve tts --model /path/to/dir         # text to speech (separate port)

## Next

1. fp16 attention in the speech encoder. Measured on the 62 s clip: attention is ~0.55 s
   of ~1.6 s of encoder time, so the upper bound is well under 0.5 s; packed fp16 dot
   products would need a numerical study against the fp32 reference (matrix-core tiles
   would be the real fix). Deliberately not done.
2. More recordings (other domains, other languages) to confirm the chunk length. A
   "cut at the first strong pause" variant (>= 300-500 ms pause after 30-40 % of a 9-12 s
   maximum) was tried and gave the same mean WER (19.7-21.0 % vs 19.3 %), so the simple
   longest-pause rule stays; a neural VAD or sentence-level segmentation is untested.
3. Per-request beam count through Gufo: not possible today, its API has no
   extension-specific options. Beams are set with `SEAMLESS_M4T_NUM_BEAMS` or, in
   `seamless_server`, with `beams=`.
