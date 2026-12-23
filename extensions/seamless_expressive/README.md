# seamless_expressive: extensión de Gufo

Esqueleto para `facebook/seamless-expressive` (traducción de voz a voz que conserva
estilo y prosodia). Reutiliza de `seamless_m4t_v2`: lector GGUF, kernels, transformer,
encoder de voz w2v-BERT, decodificador de texto y tokenizador (copiados aquí porque
`gufo extension install` empaqueta solo esta carpeta).

## Estado

Pendiente: el acceso al modelo está **en revisión** (gated, manual). Sin los pesos no se
puede verificar la arquitectura ni escribir el conversor.

Piezas del modelo (checkpoints fairseq2 `.pt`): `m2m_expressive_unity.pt` (UnitY),
`pretssel*.pt` (acústico PRETSSEL), `vocoder_mel.pt`, `unity2_aligner.pt`,
`tokenizer.model`, `spm_char_lang38_tc.model`.

## Descargar el modelo

    tools/download_model.sh      # -> /home/michel/Proyectos/voxbridge_seamless_m4t/models/seamless-expressive

Licencia de los pesos: "other" (Seamless Expressive License, no comercial).
