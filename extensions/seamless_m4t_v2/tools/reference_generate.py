"""Datos dorados de HuggingFace para SeamlessM4T v2 (texto, T2U y vocoder).

    python3 reference_generate.py MODELO_HF AUDIO_DIR SALIDA/

Genera en SALIDA/ un cases.json con:
  tokenization : texto -> ids segun sentencepiece (y segun HF, para comparar)
  stress       : 600 cadenas al azar con sus ids de sentencepiece
  t2tt         : traduccion texto a texto (ids y texto)
  s2tt         : voz a texto (ASR si el idioma de salida es el hablado)
  t2tt_beam / s2tt_beam : lo mismo con busqueda con haz (num_beams = 5)
  t2st / s2st  : texto/voz a voz: ids de texto, unidades y forma de onda
y las formas de onda como float32 crudo (SALIDA/<caso>.wav.f32).
Todo en modo determinista (greedy, sin muestreo), igual que `generate` por defecto.
"""
import json
import os
import random
import sys
import wave

import numpy as np
import sentencepiece as spm
import torch
from transformers import AutoProcessor, SeamlessM4Tv2Model

TOK_TEXTS = [
    "Hello, world!",
    "  extra   spaces  ",
    "Hola, ¿cómo estás? Esto es una prueba del traductor.",
    "Ñandú çàé 日本語 ½ ﬁ ＡＢＣ",
    "école  à la carte\t\ttab\nnewline",
    "مرحبا بكم في العالم",
    "नमस्ते दुनिया",
    "今天天气很好，我们去公园吧。",
    "Привет, мир! Это тест.",
    "The quick brown fox jumps over the lazy dog 1234567890 times.",
    "Emoji \U0001f600 and symbols © ™ … — “quotes”",
    "",
    "   ",
    "a",
]

BEAMS = 5

T2TT = [
    ("eng", "spa", "Hello, how are you today? I hope everything is going well."),
    ("spa", "eng", "Hola, esta es una prueba del traductor de voz que se ejecuta en mi equipo."),
    ("eng", "fra", "The weather is nice and we are going to the park this afternoon."),
    ("deu", "eng", "Ich möchte ein Glas Wasser, bitte."),
    ("eng", "cmn", "Thank you very much for your help."),
    ("spa", "por", "Me gustaría reservar una mesa para dos personas."),
]

S2TT = [  # (archivo, idioma de salida)
    ("es.wav", "spa"),
    ("es.wav", "eng"),
    ("en.wav", "eng"),
    ("en.wav", "spa"),
    ("short.wav", "eng"),
]

T2ST = [("eng", "spa", "Hello, how are you today?"),
        ("spa", "eng", "Hola, esta es una prueba.")]
S2ST = [("en.wav", "spa"), ("es.wav", "eng")]


def read_wav16k(path):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def main():
    model_dir, audio_dir, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    torch.set_grad_enabled(False)
    sp = spm.SentencePieceProcessor()
    sp.Load(os.path.join(model_dir, "sentencepiece.bpe.model"))
    proc = AutoProcessor.from_pretrained(model_dir)
    tok = proc.tokenizer
    print("cargando el modelo completo (F32)...", flush=True)
    model = SeamlessM4Tv2Model.from_pretrained(model_dir, torch_dtype=torch.float32).eval()

    cases = {"tokenization": [], "stress": [], "t2tt": [], "s2tt": [], "t2tt_beam": [], "s2tt_beam": [],
             "t2st": [], "s2st": []}

    # Cadenas al azar (piezas, espacios raros, compatibilidad Unicode...) para
    # contrastar el tokenizador de C++ con sentencepiece.
    rng = random.Random(7)
    junk = ["\u00a0", "\u200b", "\t", " ", "  ", "\n", "\ufb01", "\u2460", "\uff21",
            "\u00bd", "\u0301", "\u3000", "\r", "\u2028", "\u00e9", "\U0001f600", "\ufffd"]
    for _ in range(600):
        parts = []
        for _ in range(rng.randint(1, 14)):
            r = rng.random()
            if r < 0.7:
                parts.append(sp.IdToPiece(rng.randrange(3, sp.GetPieceSize())).replace("\u2581", " "))
            elif r < 0.9:
                parts.append(rng.choice(junk))
            else:
                parts.append(chr(rng.randrange(0x20, 0x2FFF)))
        text = "".join(parts).replace("\x00", "")
        cases["stress"].append({"text": text, "spm": [i + 1 for i in sp.EncodeAsIds(text)]})

    for text in TOK_TEXTS:
        spm_ids = [i + 1 for i in sp.EncodeAsIds(text)]  # desplazamiento de fairseq
        hf_ids = tok(text, add_special_tokens=False)["input_ids"]
        cases["tokenization"].append({"text": text, "spm": spm_ids, "hf": hf_ids})

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True)

    for src, tgt, text in T2TT:
        tok.src_lang = src
        inputs = tok(text, return_tensors="pt")
        seq = model.generate(**inputs, tgt_lang=tgt, generate_speech=False)
        ids = seq[0][0].tolist() if isinstance(seq, tuple) else seq.sequences[0].tolist()
        cases["t2tt"].append({"src": src, "tgt": tgt, "text": text,
                              "input_ids": inputs["input_ids"][0].tolist(),
                              "ids": ids, "out": decode(ids)})
        print("t2tt", src, tgt, "->", cases["t2tt"][-1]["out"], flush=True)

    for name, tgt in S2TT:
        audio = read_wav16k(os.path.join(audio_dir, name))
        inputs = proc(audio=audio, sampling_rate=16000, return_tensors="pt")
        seq = model.generate(**inputs, tgt_lang=tgt, generate_speech=False)
        ids = seq[0][0].tolist() if isinstance(seq, tuple) else seq.sequences[0].tolist()
        cases["s2tt"].append({"audio": name, "tgt": tgt, "ids": ids, "out": decode(ids)})
        print("s2tt", name, tgt, "->", cases["s2tt"][-1]["out"], flush=True)

    # Busqueda con haz (num_beams = BEAMS): los mismos casos de texto y de voz.
    for src, tgt, text in T2TT:
        tok.src_lang = src
        inputs = tok(text, return_tensors="pt")
        seq = model.generate(**inputs, tgt_lang=tgt, generate_speech=False, num_beams=BEAMS)
        ids = seq[0][0].tolist() if isinstance(seq, tuple) else seq.sequences[0].tolist()
        cases["t2tt_beam"].append({"src": src, "tgt": tgt, "text": text, "ids": ids,
                                   "out": decode(ids), "beams": BEAMS})
        print("t2tt beam", src, tgt, "->", cases["t2tt_beam"][-1]["out"], flush=True)
    for name, tgt in S2TT:
        audio = read_wav16k(os.path.join(audio_dir, name))
        inputs = proc(audio=audio, sampling_rate=16000, return_tensors="pt")
        seq = model.generate(**inputs, tgt_lang=tgt, generate_speech=False, num_beams=BEAMS)
        ids = seq[0][0].tolist() if isinstance(seq, tuple) else seq.sequences[0].tolist()
        cases["s2tt_beam"].append({"audio": name, "tgt": tgt, "ids": ids,
                                   "out": decode(ids), "beams": BEAMS})
        print("s2tt beam", name, tgt, "->", cases["s2tt_beam"][-1]["out"], flush=True)

    def speech_case(kind, label, tgt, inputs, extra):
        res = model.generate(**inputs, tgt_lang=tgt, return_intermediate_token_ids=True)
        full = res.waveform[0].float().numpy()
        n = int(res.waveform_lengths.reshape(-1)[0])
        wav = full[:n]
        fname = "%s_%d.wav.f32" % (kind, len(cases[kind]))
        wav.astype("<f4").tofile(os.path.join(out, fname))
        ids = res.sequences[0].tolist()
        units = res.unit_sequences[0].tolist()
        cases[kind].append(dict(extra, tgt=tgt, ids=ids, text=decode(ids), units=units,
                                wav=fname, wav_samples=n, wav_full_samples=int(full.shape[0])))
        print(kind, label, tgt, "->", cases[kind][-1]["text"], len(units), "unidades", n, "muestras", flush=True)

    for src, tgt, text in T2ST:
        tok.src_lang = src
        inputs = tok(text, return_tensors="pt")
        speech_case("t2st", src, tgt, inputs, {"src": src, "text_in": text})
    for name, tgt in S2ST:
        audio = read_wav16k(os.path.join(audio_dir, name))
        inputs = proc(audio=audio, sampling_rate=16000, return_tensors="pt")
        speech_case("s2st", name, tgt, inputs, {"audio": name})

    json.dump(cases, open(os.path.join(out, "cases.json"), "w"), ensure_ascii=False, indent=1)
    print("listo")


if __name__ == "__main__":
    main()
