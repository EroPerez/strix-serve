"""Referencia de HuggingFace para el encoder de voz de SeamlessM4T v2.

Vuelca a disco (float32 crudo) la entrada y cada etapa del encoder para que la
implementacion C++ de la extension se compare etapa a etapa.

Uso (dentro de una imagen con torch + transformers, sin red):
    python3 reference_encoder.py MODELO_HF AUDIO.wav SALIDA/

Genera en SALIDA/: fbank.f32 (T,160), proj.f32, layer00.f32 ... layer23.f32,
enc_norm.f32, ffn_res.f32, adapter.f32, final.f32, meta.json
"""
import json
import os
import sys
import wave

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoFeatureExtractor, SeamlessM4Tv2Config
from transformers.models.seamless_m4t_v2.modeling_seamless_m4t_v2 import (
    SeamlessM4Tv2SpeechEncoder,
)


def read_wav16k(path):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def main():
    model_dir, wav_path, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    torch.set_grad_enabled(False)

    config = SeamlessM4Tv2Config.from_pretrained(model_dir)
    encoder = SeamlessM4Tv2SpeechEncoder(config).eval()
    state = {}
    for shard in sorted(os.listdir(model_dir)):
        if shard.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, shard), "pt") as f:
                for key in f.keys():
                    if key.startswith("speech_encoder."):
                        state[key[len("speech_encoder."):]] = f.get_tensor(key)
    missing, unexpected = encoder.load_state_dict(state, strict=True), None
    print("pesos cargados:", len(state))

    audio = read_wav16k(wav_path)
    fe = AutoFeatureExtractor.from_pretrained(model_dir)
    feats = fe(audio, sampling_rate=16000, return_tensors="pt")
    x = feats["input_features"]
    mask = feats["attention_mask"]
    print("input_features", tuple(x.shape), "mask", tuple(mask.shape), int(mask.sum()))

    dumps = {}

    def save(name, t):
        arr = t.detach().float().cpu().numpy()
        arr.astype("<f4").tofile(os.path.join(out_dir, name + ".f32"))
        dumps[name] = list(arr.shape)

    save("fbank", x[0])
    hooks = [
        encoder.feature_projection.register_forward_hook(
            lambda m, i, o: save("proj", o[0])
        ),
        encoder.encoder.layer_norm.register_forward_hook(
            lambda m, i, o: save("enc_norm", o[0])
        ),
        encoder.adapter.register_forward_hook(
            lambda m, i, o: save("adapter", o[0])
        ),
    ]
    for idx, layer in enumerate(encoder.encoder.layers):
        hooks.append(
            layer.register_forward_hook(
                lambda m, i, o, idx=idx: save("layer%02d" % idx, o[0])
            )
        )
    out = encoder(x, attention_mask=mask).last_hidden_state
    save("final", out[0])

    meta = {
        "audio_samples": int(audio.shape[0]),
        "mask_sum": int(mask.sum()),
        "shapes": dumps,
    }
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    print("listo:", {k: v for k, v in dumps.items() if k in ("fbank", "proj", "final")})


if __name__ == "__main__":
    main()
