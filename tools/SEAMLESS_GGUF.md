# SeamlessM4T v2 → GGUF

`seamless_to_gguf.py` converts `facebook/seamless-m4t-v2-large` (Hugging Face
safetensors) to GGUF. It only needs Python 3 and numpy.

> **License:** the weights are CC-BY-NC 4.0 (non-commercial use only, with attribution).
> The GGUF is a copy of the weights and inherits that license, which is stored in
> `general.license`. The converter's code does not change the model's license.

## Usage

    hf download facebook/seamless-m4t-v2-large \
      model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
      config.json generation_config.json preprocessor_config.json \
      sentencepiece.bpe.model spm_char_lang38_tc.model --local-dir SRC

    python3 -I tools/seamless_to_gguf.py inspect SRC
    python3 -I tools/seamless_to_gguf.py convert SRC OUT.gguf --type f16   # f32 | f16 | q8_0
    python3 -I tools/seamless_to_gguf.py verify  SRC OUT.gguf

## Result (tested on 2026-12-23)

| Type | Size | Tensors | Max error |
|---|---|---|---|
| f16 | 4.39 GiB | 2232 (1474 F32, 758 F16) | 3e-8 (F16 rounding only) |
| q8_0 | 2.59 GiB | 2232 (1474 F32, 86 F16, 672 Q8_0) | 0.031 |

Conversion takes about 5 seconds with the weights already in the disk cache.

## What it contains

- **Tensors:** all 2232, with their Hugging Face names, not renamed or fused. Vectors,
  the vocoder and the duration predictors stay in F32. No tensor has more than 3
  dimensions.
- **Metadata** (prefix `seamless_m4t_v2.`): the configuration and preprocessing, the
  text vocabulary (256,102 pieces, including the language tokens), the character
  vocabulary, the special tokens, the language tables (text decoder, T2U and vocoder)
  and the original sentencepiece models as bytes.

## What `verify` checks, and what it does not

It checks that every tensor in the GGUF matches the original (shape, alignment and
values within the type's expected error). It does **not** check that the model
translates well; that is covered by the inference engine in
`extensions/seamless_m4t_v2`, whose `tools/verify_pipeline.sh` compares tokenization,
text, speech-to-text, T2U units and waveforms against `transformers` (see that README).

## Using the GGUF

The Gufo extension in `extensions/seamless_m4t_v2` reads this GGUF and implements the
w2v-BERT 2.0 speech encoder, the text encoder and decoder, the text-to-unit model (T2U)
and the HiFi-GAN vocoder, exposing speech to text and text to speech. Gufo has no
speech-to-speech capability, so that path is served by `tools/seamless_server`.
