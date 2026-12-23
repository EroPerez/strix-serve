# seamless_m4t_v2: extensión de Gufo

Proveedores de voz de Gufo para SeamlessM4T v2 large, a partir del GGUF que genera
`tools/seamless_to_gguf.py`:

* `seamless-m4t-v2` (reconocimiento de voz, `/v1/audio/transcriptions`): voz a texto,
  transcripción o traducción a otro idioma.
* `seamless-m4t-v2-tts` (síntesis, `/v1/audio/speech`): texto a voz, con traducción
  opcional (texto a voz en otro idioma).

La inferencia está escrita en C++ propio (sin ggml ni torch): tokenizador, encoder de
voz, codificador/decodificador de texto, T2U y vocoder. Con GPU AMD se acelera con HIP.

> Los pesos de SeamlessM4T v2 son CC-BY-NC 4.0 (solo uso no comercial). El código de
> esta extensión es MIT (ver `LICENSE`).

## Estado

| Parte | Estado |
|---|---|
| Tokenizador SentencePiece BPE + normalización `nmt_nfkc` (tabla precompilada del modelo) | hecho; 614 cadenas idénticas a sentencepiece |
| Extractor fbank + encoder de voz w2v-BERT 2.0 (24 capas conformer + adaptador x8) | hecho, verificado capa a capa |
| Codificador y decodificador de texto NLLB (24 + 24 capas, caché KV, búsqueda voraz) | hecho; 11 casos idénticos token a token |
| T2U (codificador 6 capas + predictor de duración + decodificador no autorregresivo) | hecho; unidades idénticas |
| Vocoder HiFi-GAN de unidades (CodeHiFiGAN) | hecho; onda con error RMS relativo < 2e-5 |
| GPU (HIP): capas lineales, atención y decodificador residente | hecho, ver abajo |

### Qué se expone en Gufo

* **Voz a texto** (`/v1/audio/transcriptions`): el parámetro `language` es el idioma
  de **salida**. Si coincide con el hablado es una transcripción; si no, una
  traducción. Acepta `es`, `spa`, `Spanish`, `es-MX`... Sin `language` se usa
  `SEAMLESS_M4T_DEFAULT_LANGUAGE` o `eng` (el modelo no detecta el idioma hablado).
* **Texto a voz** (`/v1/audio/speech`): `language` = idioma del texto (por defecto
  inglés); `voice` = idioma de salida y hablante opcional, p. ej. `spa`, `fra:12`
  (0-199) o `same` (el mismo idioma). Devuelve WAV a 16 kHz.
* **Voz a voz** no tiene endpoint en Gufo (la API de extensiones no define una
  capacidad de traducción de voz a voz). Está implementada y verificada en la
  biblioteca (`SeamlessModel::SpeechToSpeech`) y en `tools/seamless_cli s2st`.

Ejemplo:

    curl -s http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
      -d '{"model":"seamless-m4t-v2-tts","input":"Hello, how are you today?",
           "voice":"spa","language":"en","response_format":"wav"}' -o hola.wav

### Límites conocidos

* Solo búsqueda voraz (como `generate` por defecto de transformers), máximo 256
  tokens nuevos.
* Una cadena de entrada por petición; los audios se limitan a 300 s (el encoder usa
  atención completa; el modo por trozos de transformers no se implementa).
* El conteo de caracteres de T2U usa una aproximación de `str.isalpha/isnumeric`
  para piezas de un solo carácter no latinas (`src/t2u.cpp`); solo afecta a la
  duración de signos de puntuación raros.
* La carga convierte los pesos a float32 en RAM (~13,5 GB de RSS). Con GPU hay una
  segunda copia en el dispositivo (fp32 para hipBLAS y fp16 para el decodificador).
* La GPU se descarta sola ante cualquier error de HIP, `SEAMLESS_M4T_GPU=0` la
  desactiva y `SEAMLESS_M4T_GPU_DECODER=0` solo apaga el decodificador residente.

## Verificación contra transformers

`tools/verify_pipeline.sh` genera los datos dorados con `SeamlessM4Tv2Model` (F32, sin
red), compila `tools/seamless_cli` con el compilador de la imagen de Gufo y compara
todo: tokenizador (14 casos + 600 cadenas al azar contra sentencepiece), texto a texto
(6 pares), voz a texto (5), y texto a voz y voz a voz (4: ids, unidades y onda).

    tools/verify_pipeline.sh MODELO_HF MODELO.gguf carpeta_con_es_en_short.wav          # CPU
    tools/verify_pipeline.sh MODELO_HF MODELO.gguf carpeta_con_es_en_short.wav --gpu    # GPU

Resultado medido (GGUF F16, Gufo 0.44.0, Ryzen AI Max+ 395 / Radeon 8060S), CPU y GPU:
**0 fallos**. Ids de texto y unidades idénticos; onda con error RMS relativo
1e-6 a 2e-6 en CPU y 5e-6 a 1e-5 en GPU. Ejemplos: «Hola, ¿cómo estás hoy? Espero que
todo vaya bien.» (eng→spa), «I'd like a glass of water, please.» (deu→eng), «非常感谢
您的帮助.» (eng→cmn). Ida y vuelta: la voz sintetizada se transcribe de nuevo al texto
original.

`tools/verify_encoder.sh` sigue comparando el encoder de voz etapa por etapa (fbank,
24 capas, adaptador) con `SeamlessM4Tv2SpeechEncoder`:

    tools/verify_encoder.sh MODELO_HF MODELO.gguf audio.wav        # F16
    tools/verify_encoder.sh MODELO_HF MODELO-q8_0.gguf audio.wav --q8

| Pesos | Error relativo RMS de la salida del encoder | Coseno |
|---|---|---|
| F16 | 2,7e-6 (ruido de float32) | 1,000000 |
| Q8_0 | 7,0e-3 | 0,99998 |

Ambos scripts necesitan podman, la imagen de Gufo y una imagen con torch +
transformers + sentencepiece (`REF_IMAGE`, por defecto `localhost/seamless-m4t-api:latest`).
`tools/seamless_cli` (`tokenize`, `t2tt`, `s2tt`, `t2st`, `s2st`, `tensors`) se compila
con `tools/build_cli.sh` (CPU) o `tools/build_cli_gpu.sh` (HIP) y no depende de Gufo.

Variables de depuración: `SEAMLESS_M4T_DUMP_DIR=/ruta` (etapas del encoder como float32
crudo), `SEAMLESS_M4T_PROFILE=1` (tiempo por categoría), `SEAMLESS_M4T_THREADS=N`.

## Rendimiento

Radeon 8060S (gfx1151) frente a 16 hilos de CPU, mismo modelo F16:

| Operación | CPU | GPU |
|---|---|---|
| Decodificación de texto | ~74 ms/token | ~12 ms/token |
| Voz a texto, audio de 5 s (end to end, HTTP) | ~2,4 s | ~0,7 s |
| Encoder de voz, 62 s de audio | 14 s | 4,1 s |
| Texto a voz, frase corta (T2U + vocoder) | ~0,35 s | ~0,35 s |

La primera petición tras cargar incluye subir los pesos a la GPU. En la GPU las
capas lineales usan hipBLAS (fp32) y la atención un kernel propio tipo flash; el
decodificador de texto es residente (pesos fp16, caché KV y todos los kernels en una
sola cola, solo vuelve el id del token). Lo que sigue en la CPU: fbank, normalizaciones,
convolución depthwise y las operaciones elementwise del encoder.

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
    curl -F file=@audio.wav -F language=es -F model=seamless-m4t-v2 \
      http://127.0.0.1:8080/v1/audio/transcriptions
    gufo serve tts --model /ruta/a/la/carpeta   # texto a voz (puerto aparte)

## Siguiente

1. Mantener el encoder de voz residente en la GPU (hoy solo GEMM y atención van allí) y
   usar fp16 en hipBLASLt para las matrices grandes.
2. Búsqueda con haz (`num_beams`) y troceado de audios largos.
3. Liberar los pesos fp32 del host una vez subidos a la GPU (RSS ~13,5 GB).
