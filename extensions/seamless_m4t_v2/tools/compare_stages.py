"""Compara los volcados del encoder C++ con los de la referencia de transformers.

    python3 compare_stages.py REF_DIR GOT_DIR [--final-tol 1e-4] [--fbank-tol 1e-5]

Sale con codigo 0 si el fbank y la salida final estan dentro de tolerancia.
Con pesos F16 el error esperado es ~1e-5 (ruido de float32); con Q8_0 ~1e-2.
"""
import argparse
import json
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("got")
    ap.add_argument("--fbank-tol", type=float, default=1e-5)
    ap.add_argument("--final-tol", type=float, default=1e-4)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    shapes = json.load(open(os.path.join(a.ref, "meta.json")))["shapes"]
    names = (["fbank", "proj"] + ["layer%02d" % i for i in range(24)] +
             ["enc_norm", "adapter", "final"])
    if not a.quiet:
        print("%-9s %-14s %10s %10s %10s" % ("etapa", "forma", "max|dif|", "rel.RMS", "cos"))
    rel_of = {}
    for n in names:
        shp = shapes[n]
        r = np.fromfile(os.path.join(a.ref, n + ".f32"), dtype="<f4")
        p = os.path.join(a.got, n + ".f32")
        if not os.path.exists(p):
            print("%-9s FALTA" % n)
            rel_of[n] = float("inf")
            continue
        g = np.fromfile(p, dtype="<f4")
        if g.size != r.size:  # HF conserva el frame de relleno enmascarado
            r = r.reshape(shp)[: g.size // shp[1]].ravel()
        if g.size != r.size:
            print("%-9s tamano %d != %d" % (n, g.size, r.size))
            rel_of[n] = float("inf")
            continue
        d = g - r
        rel = float(np.sqrt((d ** 2).mean()) / (np.sqrt((r ** 2).mean()) + 1e-12))
        cos = float(np.dot(g, r) / (np.linalg.norm(g) * np.linalg.norm(r) + 1e-12))
        rel_of[n] = rel
        if not a.quiet:
            print("%-9s %-14s %10.3e %10.3e %10.6f" % (n, str(shp), np.abs(d).max(), rel, cos))
    ok = rel_of["fbank"] <= a.fbank_tol and rel_of["final"] <= a.final_tol
    print("RESULTADO: %s (fbank %.2e <= %.0e, final %.2e <= %.0e)" % (
        "CORRECTO" if ok else "FALLO", rel_of["fbank"], a.fbank_tol,
        rel_of["final"], a.final_tol))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
