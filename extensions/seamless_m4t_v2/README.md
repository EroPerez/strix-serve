# seamless_m4t_v2: extensión de Gufo (esqueleto)

Proveedor de reconocimiento de voz (`seamless-m4t-v2`) para el GGUF que genera
`tools/seamless_to_gguf.py`. **Todavía no hace inferencia**: reconoce el GGUF,
comprueba que tiene los cinco componentes (`speech_encoder`, `text_encoder`,
`text_decoder`, `t2u_model`, `vocoder`) y responde a `/v1/audio/transcriptions`
con un error que lo dice claramente.

> Los pesos de SeamlessM4T v2 son CC-BY-NC 4.0 (solo uso no comercial). El código de
> esta extensión es MIT (ver `LICENSE`).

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

    # una carpeta con el GGUF (puede ser un enlace duro al archivo)
    gufo extension list                         # seamless_m4t_v2 [installed, ready]
    gufo diagnose | grep seamless               # provider seamless-m4t-v2: available
    gufo serve asr --model /ruta/a/la/carpeta   # carga y escucha
    curl -F file=@audio.wav -F model=seamless-m4t-v2 \
      http://127.0.0.1:8080/v1/audio/transcriptions

## Siguiente

1. Leer los tensores del GGUF y subirlos a la GPU.
2. Extractor de características (fbank de 80 bandas, 16 kHz) y encoder de voz w2v-BERT.
3. Decodificador de texto con los tokens de idioma → ASR y traducción voz a texto.
4. Después: texto a texto, T2U y vocoder (voz a voz).
