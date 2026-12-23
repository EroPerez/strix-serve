"""Compara el pipeline de C++ (tools/seamless_cli) con los datos dorados de HF.

    check_pipeline.py CASOS_DIR CLI MODELO AUDIO_CLI SALIDA_CLI SALIDA_HOST [--only a,b]

  CASOS_DIR    carpeta con cases.json y *.wav.f32 (tools/reference_generate.py)
  CLI          comando que ejecuta seamless_cli (p. ej. un script con podman)
  MODELO       ruta del GGUF tal como la ve el CLI
  AUDIO_CLI    carpeta con los WAV tal como la ve el CLI
  SALIDA_CLI   carpeta donde el CLI escribe las ondas (vista del CLI)
  SALIDA_HOST  la misma carpeta vista desde aqui

Comprueba: tokenizacion (14 casos + estres), t2tt, s2tt, t2st, s2st. Texto y
unidades deben coincidir exactamente; la onda se compara por error RMS relativo.
"""
import json
import os
import shlex
import subprocess
import sys

import numpy as np

WAV_TOL = 1e-3


def run(cli, args, stdin=b"", env=None):
    r = subprocess.run(shlex.split(cli) + args, input=stdin, capture_output=True,
                       env=dict(os.environ, **(env or {})))
    return r.stdout.decode(errors="replace"), r.stderr.decode(errors="replace")


def main():
    cases_dir, cli, model, audio, out_cli, out_host = sys.argv[1:7]
    only = set(sys.argv[sys.argv.index("--only") + 1].split(",")) if "--only" in sys.argv else None
    cases = json.load(open(os.path.join(cases_dir, "cases.json")))
    failures = 0

    def report(name, ok, detail=""):
        nonlocal failures
        failures += 0 if ok else 1
        print(("OK  " if ok else "MAL ") + name + (" | " + detail if detail else ""))

    def want(k):
        return only is None or k in only

    if want("tokenize"):
        for key in [k for k in ("tokenization", "stress") if k in cases]:
            texts = [c["text"] for c in cases[key]]
            data = b"\0".join(t.encode("utf-8", "surrogatepass") for t in texts)
            out, _ = run(cli, ["tokenize", model], data)
            lines = out.split("\n")[: len(texts)]
            bad = [t for t, l, c in zip(texts, lines, cases[key])
                   if [int(x) for x in l.split()] != c["spm"]]
            report("tokenizador %s: %d casos" % (key, len(texts)), not bad,
                   "%d fallos, p. ej. %r" % (len(bad), bad[0]) if bad else "")

    if want("t2tt"):
        cs = cases["t2tt"]
        inp = "".join("%s\t%s\t%s\n" % (c["src"], c["tgt"], c["text"]) for c in cs)
        out, err = run(cli, ["t2tt", model], inp.encode())
        for c, l in zip(cs, out.strip().split("\n")):
            ids, _, txt = l.partition("\t")
            ok = [int(x) for x in ids.split()] == c["ids"]
            report("t2tt %s->%s" % (c["src"], c["tgt"]), ok, txt)

    if want("beam") and cases.get("t2tt_beam"):
        env = {"SEAMLESS_M4T_NUM_BEAMS": "5"}
        cs = cases["t2tt_beam"]
        inp = "".join("%s\t%s\t%s\n" % (c["src"], c["tgt"], c["text"]) for c in cs)
        out, _ = run(cli, ["t2tt", model], inp.encode(), env)
        for c, l in zip(cs, out.strip().split("\n")):
            ids, _, txt = l.partition("\t")
            report("t2tt beam=5 %s->%s" % (c["src"], c["tgt"]),
                   [int(x) for x in ids.split()] == c["ids"], txt)
        for tgt in sorted({c["tgt"] for c in cases["s2tt_beam"]}):
            sel = [c for c in cases["s2tt_beam"] if c["tgt"] == tgt]
            out, _ = run(cli, ["s2tt", model, tgt] + [audio + "/" + c["audio"] for c in sel], b"", env)
            for c, l in zip(sel, out.strip().split("\n")):
                ids, _, txt = l.partition("\t")
                ok = not ids.startswith("ERR") and [int(x) for x in ids.split()] == c["ids"]
                report("s2tt beam=5 %s->%s" % (c["audio"], tgt), ok, txt)

    if want("s2tt"):
        for tgt in sorted({c["tgt"] for c in cases["s2tt"]}):
            sel = [c for c in cases["s2tt"] if c["tgt"] == tgt]
            out, _ = run(cli, ["s2tt", model, tgt] + [audio + "/" + c["audio"] for c in sel])
            for c, l in zip(sel, out.strip().split("\n")):
                ids, _, txt = l.partition("\t")
                ok = not ids.startswith("ERR") and [int(x) for x in ids.split()] == c["ids"]
                report("s2tt %s->%s" % (c["audio"], tgt), ok, txt)

    def compare_speech(label, line, ref, idx):
        p = line.rstrip("\n").split("\t")
        ids = [int(x) for x in p[0].split()]
        units = [int(x) for x in p[1].split()]
        got = np.fromfile(os.path.join(out_host, "out_%d.f32" % idx), dtype="<f4")
        want_wav = np.fromfile(os.path.join(cases_dir, ref["wav"]), dtype="<f4")
        n = min(len(got), len(want_wav))
        rel = float(np.sqrt(np.mean((got[:n] - want_wav[:n]) ** 2)) /
                    (np.sqrt(np.mean(want_wav[:n] ** 2)) + 1e-12))
        ok = ids == ref["ids"] and units == ref["units"] and int(p[3]) == ref["wav_samples"] \
            and len(got) == ref["wav_full_samples"] and rel < WAV_TOL
        report(label, ok, "%d unidades, %d muestras, error RMS relativo %.1e" % (len(units), len(got), rel))

    if want("t2st"):
        cs = cases["t2st"]
        inp = "".join("%s\t%s\t%s\n" % (c["src"], c["tgt"], c["text_in"]) for c in cs)
        out, _ = run(cli, ["t2st", model, out_cli], inp.encode())
        for i, (c, l) in enumerate(zip(cs, out.strip().split("\n"))):
            compare_speech("t2st %s->%s" % (c["src"], c["tgt"]), l, c, i)

    if want("s2st"):
        for c in cases["s2st"]:
            out, _ = run(cli, ["s2st", model, out_cli, c["tgt"], audio + "/" + c["audio"]])
            compare_speech("s2st %s->%s" % (c["audio"], c["tgt"]), out.strip().split("\n")[0], c, 0)

    print("fallos:", failures)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
