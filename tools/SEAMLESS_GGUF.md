# SeamlessM4T v2 → GGUF

`seamless_to_gguf.py` convierte `facebook/seamless-m4t-v2-large` (safetensors de
Hugging Face) a GGUF. Solo necesita Python 3 y numpy.

> **Licencia:** los pesos son CC-BY-NC 4.0 (solo uso no comercial, con atribución).
> El GGUF es una copia de los pesos y hereda esa licencia, que va en
> `general.license`. El código del conversor no cambia la licencia del modelo.

## Uso

    hf download facebook/seamless-m4t-v2-large \
      model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
      config.json generation_config.json preprocessor_config.json \
      sentencepiece.bpe.model spm_char_lang38_tc.model --local-dir SRC

    python3 -I tools/seamless_to_gguf.py inspect SRC
    python3 -I tools/seamless_to_gguf.py convert SRC OUT.gguf --type f16   # f32 | f16 | q8_0
    python3 -I tools/seamless_to_gguf.py verify  SRC OUT.gguf

## Resultado (probado el 23-12-2026)

| Tipo | Tamaño | Tensores | Error máximo |
|---|---|---|---|
| f16 | 4,39 GiB | 2232 (1474 F32, 758 F16) | 3e-8 (solo el redondeo a F16) |
| q8_0 | 2,59 GiB | 2232 (1474 F32, 86 F16, 672 Q8_0) | 0,031 |

Se convierte en unos 5 segundos con los pesos ya en caché de disco.

## Qué contiene

- **Tensores:** los 2232 con sus nombres de Hugging Face, sin renombrar ni fusionar.
  Vectores, vocoder y predictores de duración se quedan en F32. Ningún tensor tiene
  más de 3 dimensiones.
- **Metadatos** (prefijo `seamless_m4t_v2.`): la configuración y el preprocesado,
  el vocabulario de texto (256 102 piezas, con los tokens de idioma), el vocabulario
  de caracteres, los tokens especiales, las tablas de idiomas (decodificador de texto,
  T2U y vocoder) y los modelos sentencepiece originales como bytes.

## Qué verifica `verify` y qué no

Comprueba que cada tensor del GGUF coincide con el original (forma, alineación y
valores dentro del error esperado del tipo). **No** comprueba que el modelo traduzca
bien: para eso hace falta un motor de inferencia, que todavía no existe. Tampoco se
ha comprobado la tokenización contra `sentencepiece`, que no está instalado.

## Qué falta para la extensión de Gufo

Una extensión C++ (plantilla `examples/extension_template` de Gufo) que lea este
GGUF e implemente: encoder de voz w2v-BERT 2.0, encoder y decodificador de texto,
modelo de texto a unidades (T2U) y vocoder HiFi-GAN. Gufo no tiene endpoint de
traducción de voz; habría que elegir uno (por ejemplo `/v1/audio/translations`).
