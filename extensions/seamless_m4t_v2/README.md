# seamless_m4t_v2: extensión de Gufo

Proveedor de reconocimiento de voz (`seamless-m4t-v2`) para el GGUF que genera
`tools/seamless_to_gguf.py`.

> Los pesos de SeamlessM4T v2 son CC-BY-NC 4.0 (solo uso no comercial). El código de
> esta extensión es MIT (ver `LICENSE`).

## Estado

| Parte | Estado |
|---|---|
| Reconocer el GGUF y registrar el proveedor | hecho |
| Extractor de características fbank (Kaldi, 80 bandas, apilado x2) | hecho, coincide con transformers a 1e-7 |
| Encoder de voz w2v-BERT 2.0 (24 capas conformer + adaptador x8) | hecho, verificado capa a capa |
| Decodificador de texto (texto a texto, ASR, voz a texto) | **pendiente** |
| T2U y vocoder (voz a voz) | **pendiente** |

Hoy `/v1/audio/transcriptions` ejecuta el encoder completo y responde con un error
que lo dice: sin decodificador no hay texto. La respuesta incluye frames, estados
obtenidos y tiempos.

## Verificación contra transformers

`tools/verify_encoder.sh` construye la extensión, la carga en `gufo serve asr`, envía
un audio y compara cada etapa (fbank, proyección, las 24 capas, adaptador, salida) con
`SeamlessM4Tv2SpeechEncoder` de HuggingFace, sin red:

    tools/verify_encoder.sh MODELO_HF MODELO.gguf audio.wav        # F16
    tools/verify_encoder.sh MODELO_HF MODELO-q8_0.gguf audio.wav --q8

Necesita podman, la imagen de Gufo y una imagen con torch + transformers
(`REF_IMAGE`, por defecto `localhost/seamless-m4t-api:latest`). Resultados medidos
(Gufo 0.44.0, Ryzen AI Max+ 395):

| Pesos | Error relativo RMS de la salida | Coseno |
|---|---|---|
| F16 | 4,7e-6 (ruido de float32) | 1,000000 |
| Q8_0 | 7,0e-3 | 0,99998 |

Con `SEAMLESS_M4T_DUMP_DIR=/ruta` el servidor escribe cada etapa como float32 crudo.
`SEAMLESS_M4T_PROFILE=1` imprime el tiempo por categoría y `SEAMLESS_M4T_THREADS=N`
fuerza el número de hilos.

## Rendimiento (solo CPU, 16 hilos)

| Audio | Encoder |
|---|---|
| 5 s | 0,6 s |
| 62 s | 14 s (GEMM 3 s, atención 10 s) |

La GEMM llega a ~1,3 TFLOPs. En audios largos domina la atención (cuadrática), que
todavía no está optimizada. El encoder usa CPU: pasarlo a la GPU (hipBLASLt) es una
mejora pendiente. Se limita a 300 s de audio.

## Construir e instalar

La imagen de Gufo ya trae el compilador, CMake y el SDK; no hay que instalar nada en
el equipo. Probado con Gufo 0.44.0 (API de extensiones 0.3.122).

    EXT=$HOME/.local/share/gufo/extensions        # o el directorio de extensiones de tu motor
    mkdir -p "$EXT"
    podman run --rm --userns=keep-id:uid=1000,gid=1000 \
      -e GUFO_EXTENSIONS_DIR=/ext-out \
      -v "$PWD/extensions/seamless_m4t_v2:/src/seamless_m4t_v2:z" \
      -v "$EXT:/ext-out:z" \
      ghcr.io/gufo-org/toolboxes/gufo-runtime:latest \
      gufo extension install /src/seamless_m4t_v2 --yes

Hay que reconstruirla tras actualizar Gufo.

## Probar

    gufo extension list                         # seamless_m4t_v2 [installed, ready]
    gufo diagnose | grep seamless               # provider seamless-m4t-v2: available
    gufo serve asr --model /ruta/a/la/carpeta   # carpeta con el .gguf
    curl -F file=@audio.wav -F model=seamless-m4t-v2 \
      http://127.0.0.1:8080/v1/audio/transcriptions

## Siguiente

1. Codificador de texto y decodificador de texto (NLLB, 24 + 24 capas) con los tokens
   de idioma: ASR y traducción voz a texto.
2. Tokenizador SentencePiece (el GGUF ya lleva el modelo en `tokenizer.text.spm_model`).
3. T2U (no autoregresivo) y vocoder HiFi-GAN para voz a voz.
4. Mover el encoder a la GPU y optimizar la atención.
