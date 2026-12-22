#!/usr/bin/env python3
"""Convierte facebook/seamless-m4t-v2-large (safetensors de Hugging Face) a GGUF.

Solo necesita Python 3 y numpy: lee los safetensors y escribe el GGUF a mano.

    seamless_to_gguf.py inspect SRC                 # resumen de tensores
    seamless_to_gguf.py convert SRC OUT.gguf [--type f16|f32|q8_0]
    seamless_to_gguf.py verify  SRC OUT.gguf        # compara el GGUF con los safetensors

Decisiones de diseno (ver tools/SEAMLESS_GGUF.md):
  * Los tensores conservan los nombres de Hugging Face: nada se renombra ni se
    fusiona, asi la conversion es reversible y la extension decide como usarlos.
  * Los pesos van a F16 (o Q8_0) solo si son matrices 2D/3D; vectores, vocoder y
    predictores de duracion se quedan en F32.
  * Los metadatos llevan la configuracion, los idiomas, el vocabulario de texto
    y de caracteres, y el modelo sentencepiece original (bytes) para tokenizar
    exactamente igual que el original.
  * Licencia de los pesos: CC-BY-NC 4.0 (solo uso no comercial). Se escribe en
    general.license y el GGUF resultante hereda esa licencia.

Orden de dimensiones: GGUF guarda ne[0] = dimension contigua, es decir, la forma
de numpy invertida. Los escalares se guardan como [1]. Ningun tensor supera 3 D
(el cargador de Gufo rechaza mas).
"""
import argparse
import glob
import json
import mmap
import os
import struct
import sys

import numpy as np

ALIGN = 32
MAGIC = b"GGUF"
VERSION = 3

# tipos de valor GGUF
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
# tipos de tensor GGUF
G_F32, G_F16, G_Q8_0 = 0, 1, 8
GTYPE = {"f32": G_F32, "f16": G_F16, "q8_0": G_Q8_0}
FTYPE = {"f32": 0, "f16": 1, "q8_0": 7}          # general.file_type (convencion llama.cpp)
QK8_0 = 32
CHUNK = 1 << 24                                   # elementos por trozo al convertir

SRC_URL = "https://huggingface.co/facebook/seamless-m4t-v2-large"


# ----------------------------------------------------------------- safetensors
class Safetensors:
    """Lector minimo de safetensors con mmap (sin dependencias)."""

    NP = {"F32": np.float32, "F16": np.float16, "F64": np.float64,
          "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
          "U8": np.uint8, "BOOL": np.bool_}

    def __init__(self, src):
        self.tensors = {}                          # nombre -> (dtype, shape, fichero, inicio, fin)
        self.maps = {}
        files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
        if not files:
            raise SystemExit(f"no hay *.safetensors en {src}")
        for path in files:
            fh = open(path, "rb")
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
            base = 8 + n
            self.maps[path] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                a, b = meta["data_offsets"]
                if name in self.tensors:
                    raise SystemExit(f"tensor repetido entre ficheros: {name}")
                self.tensors[name] = (meta["dtype"], tuple(meta["shape"]), path, base + a, base + b)

    def load(self, name):
        """Devuelve el tensor como ndarray de solo lectura (BF16 -> F32)."""
        dtype, shape, path, a, b = self.tensors[name]
        buf = self.maps[path][a:b]
        if dtype == "BF16":
            u = np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape)
        return np.frombuffer(buf, dtype=self.NP[dtype]).reshape(shape)


# ------------------------------------------------------------------ cuantizar
def to_f16_bytes(x):
    return np.ascontiguousarray(x, dtype=np.float32).astype(np.float16).tobytes()


def q8_0_blocks(x):
    """x: float32 plano con len % 32 == 0 -> (escalas f16, cuantos int8)."""
    b = x.reshape(-1, QK8_0)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    d16 = d.astype(np.float16)
    dd = d16.astype(np.float32)                    # la escala que vera el lector
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(dd != 0, 1.0 / dd, 0.0)
    q = np.rint(b * inv[:, None]).clip(-127, 127).astype(np.int8)
    return d16, q


def q8_0_bytes(x):
    d16, q = q8_0_blocks(np.ascontiguousarray(x, dtype=np.float32).reshape(-1))
    out = np.empty((d16.size, 2 + QK8_0), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def tensor_bytes(arr, gtype):
    """Convierte por trozos para no duplicar tensores enormes en memoria."""
    flat = arr.reshape(-1)
    step = CHUNK - CHUNK % QK8_0
    for i in range(0, flat.size, step):
        piece = flat[i:i + step]
        if gtype == G_F32:
            yield np.ascontiguousarray(piece, dtype=np.float32).tobytes()
        elif gtype == G_F16:
            yield to_f16_bytes(piece)
        else:
            yield q8_0_bytes(piece)


def nbytes(n_elems, gtype):
    if gtype == G_F32:
        return n_elems * 4
    if gtype == G_F16:
        return n_elems * 2
    return n_elems // QK8_0 * (2 + QK8_0)


def choose_type(name, shape, want):
    """F32 para vectores, vocoder y duracion; el resto, el tipo pedido."""
    n = int(np.prod(shape)) if shape else 1
    if want == "f32" or len(shape) < 2:
        return G_F32
    if name.startswith("vocoder.") or "duration_predictor" in name or "variance" in name:
        return G_F32
    if want == "q8_0" and shape[-1] % QK8_0 != 0:
        return G_F16
    if n < 1024:
        return G_F32
    return GTYPE[want]


def gguf_dims(shape):
    if len(shape) == 0:
        return [1]
    if len(shape) > 3:
        raise SystemExit(f"tensor de {len(shape)} dimensiones (Gufo admite hasta 3): {shape}")
    return [int(d) for d in reversed(shape)]


# ------------------------------------------------------------------ escritor
def w_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def w_kv(key, value, kind=None):
    """kind: 'u32','i32','f32','bool','str','u64', o ('arr', elemento)."""
    out = bytearray(w_str(key))
    if kind is None:
        if isinstance(value, bool):
            kind = "bool"
        elif isinstance(value, int):
            kind = "u32" if 0 <= value < 2**32 else ("i32" if -2**31 <= value < 2**31 else "i64")
        elif isinstance(value, float):
            kind = "f32"
        else:
            kind = "str"
    if isinstance(kind, tuple):
        elem = kind[1]
        tcode = {"u8": T_U8, "u32": T_U32, "i32": T_I32, "str": T_STR, "f32": T_F32}[elem]
        out += struct.pack("<I", T_ARR) + struct.pack("<IQ", tcode, len(value))
        if elem == "str":
            for v in value:
                out += w_str(v)
        elif elem == "u8":
            out += bytes(value)
        else:
            fmt = {"u32": "I", "i32": "i", "f32": "f"}[elem]
            out += struct.pack("<%d%s" % (len(value), fmt), *value)
        return bytes(out)
    code, fmt = {"u32": (T_U32, "<I"), "i32": (T_I32, "<i"), "f32": (T_F32, "<f"),
                 "bool": (T_BOOL, "<?"), "u64": (T_U64, "<Q"), "i64": (T_I64, "<q")}.get(kind, (None, None))
    if kind == "str":
        return bytes(out) + struct.pack("<I", T_STR) + w_str(value)
    return bytes(out) + struct.pack("<I", code) + struct.pack(fmt, value)


def scalar_items(d, prefix):
    for k, v in d.items():
        if isinstance(v, (bool, int, float, str)):
            yield f"{prefix}{k}", v


def load_json(src, name):
    p = os.path.join(src, name)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def build_metadata(src, want):
    cfg = load_json(src, "config.json")
    gen = load_json(src, "generation_config.json")
    kv = []
    A = "seamless_m4t_v2."
    kv.append(w_kv("general.architecture", "seamless_m4t_v2"))
    kv.append(w_kv("general.type", "model"))
    kv.append(w_kv("general.name", "SeamlessM4T v2 Large"))
    kv.append(w_kv("general.basename", "seamless-m4t-v2"))
    kv.append(w_kv("general.size_label", "2.3B"))
    kv.append(w_kv("general.file_type", FTYPE[want], "u32"))
    kv.append(w_kv("general.license", "cc-by-nc-4.0"))
    kv.append(w_kv("general.license.name", "Creative Commons Attribution-NonCommercial 4.0"))
    kv.append(w_kv("general.license.link", "https://creativecommons.org/licenses/by-nc/4.0/"))
    kv.append(w_kv("general.source.url", SRC_URL))
    kv.append(w_kv("general.source.huggingface.repository", "facebook/seamless-m4t-v2-large"))
    kv.append(w_kv("general.description",
                   "Conversion sin cambios de nombres de facebook/seamless-m4t-v2-large. "
                   "Pesos bajo CC-BY-NC 4.0: solo uso no comercial."))
    if want == "q8_0":
        kv.append(w_kv("general.quantization_version", 2, "u32"))
    for k, v in scalar_items(cfg, A):
        kv.append(w_kv(k, v))
    pre = os.path.join(src, "preprocessor_config.json")
    if os.path.exists(pre):
        for k, v in scalar_items(load_json(src, "preprocessor_config.json"), A + "preproc."):
            kv.append(w_kv(k, v))

    # vocabulario de texto: id -> pieza (ya incluye los tokens de idioma __xxx__)
    id2text = gen["id_to_text"]
    n = len(id2text)
    tokens = [""] * n
    for k, v in id2text.items():
        tokens[int(k)] = v
    if any(t == "" for t in tokens[4:]):
        raise SystemExit("id_to_text tiene huecos")
    kv.append(w_kv(A + "tokenizer.text.tokens", tokens, ("arr", "str")))
    for key, name in (("bos", "bos_token_id"), ("eos", "eos_token_id"), ("pad", "pad_token_id"),
                      ("decoder_start", "decoder_start_token_id")):
        kv.append(w_kv(A + f"tokenizer.{key}_id", gen[name], "u32"))
    kv.append(w_kv(A + "tokenizer.unk_id", 1, "u32"))
    kv.append(w_kv(A + "generation.max_new_tokens", gen["max_new_tokens"], "u32"))

    # idiomas: nombre -> id para cada familia
    for fam, field in (("text_decoder", "text_decoder_lang_to_code_id"),
                       ("t2u", "t2u_lang_code_to_id"),
                       ("vocoder", "vocoder_lang_code_to_id")):
        m = gen[field]
        names = sorted(m, key=lambda k: m[k])
        kv.append(w_kv(A + f"lang.{fam}.names", names, ("arr", "str")))
        kv.append(w_kv(A + f"lang.{fam}.ids", [m[k] for k in names], ("arr", "u32")))

    # vocabulario de caracteres (entrada del modelo texto->unidades)
    c = gen["char_to_id"]
    chars = sorted(c, key=lambda k: c[k])
    kv.append(w_kv(A + "tokenizer.char.tokens", chars, ("arr", "str")))
    kv.append(w_kv(A + "tokenizer.char.ids", [c[k] for k in chars], ("arr", "u32")))

    # modelos sentencepiece originales, para tokenizar exactamente como el original
    for tag, fname in (("text", "sentencepiece.bpe.model"), ("char", "spm_char_lang38_tc.model")):
        p = os.path.join(src, fname)
        if os.path.exists(p):
            with open(p, "rb") as f:
                kv.append(w_kv(A + f"tokenizer.{tag}.spm_model", f.read(), ("arr", "u8")))
    return kv


def plan_tensors(st, want):
    entries, off = [], 0
    for name in sorted(st.tensors):
        dtype, shape, *_ = st.tensors[name]
        gtype = choose_type(name, shape, want)
        n = int(np.prod(shape)) if shape else 1
        size = nbytes(n, gtype)
        off = (off + ALIGN - 1) // ALIGN * ALIGN
        entries.append((name, shape, gtype, off, size))
        off += size
    return entries, off


def cmd_inspect(a):
    st = Safetensors(a.src)
    groups = {}
    for name, (dtype, shape, *_r) in st.tensors.items():
        g = name.split(".")[0]
        n = int(np.prod(shape)) if shape else 1
        c, p = groups.get(g, (0, 0))
        groups[g] = (c + 1, p + n)
    for g, (c, p) in sorted(groups.items()):
        print(f"{g:24s} {c:5d} tensores {p / 1e6:9.1f} M parametros")
    dts = sorted({v[0] for v in st.tensors.values()})
    nd = {len(v[1]) for v in st.tensors.values()}
    print("tipos:", dts, "| dimensiones:", sorted(nd), "| total:", len(st.tensors), "tensores")


def cmd_convert(a):
    st = Safetensors(a.src)
    kv = build_metadata(a.src, a.type)
    entries, total = plan_tensors(st, a.type)
    info = bytearray()
    for name, shape, gtype, off, _ in entries:
        dims = gguf_dims(shape)
        info += w_str(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims)
        info += struct.pack("<IQ", gtype, off)
    head = bytearray(MAGIC + struct.pack("<IQQ", VERSION, len(entries), len(kv)))
    for k in kv:
        head += k
    head += info
    data_start = (len(head) + ALIGN - 1) // ALIGN * ALIGN
    tmp = a.out + ".part"
    with open(tmp, "wb") as f:
        f.write(head)
        f.write(b"\0" * (data_start - len(head)))
        pos = 0
        for i, (name, shape, gtype, off, size) in enumerate(entries):
            f.write(b"\0" * (off - pos))
            written = 0
            for blob in tensor_bytes(st.load(name), gtype):
                f.write(blob)
                written += len(blob)
            if written != size:
                raise SystemExit(f"{name}: escritos {written} bytes, esperados {size}")
            pos = off + size
            if i % 100 == 0:
                print(f"  {i}/{len(entries)} {name}", flush=True)
    os.replace(tmp, a.out)
    counts = {}
    for e in entries:
        counts[e[2]] = counts.get(e[2], 0) + 1
    names = {G_F32: "F32", G_F16: "F16", G_Q8_0: "Q8_0"}
    print(f"escrito {a.out}: {len(entries)} tensores "
          f"({', '.join(f'{names[k]}={v}' for k, v in sorted(counts.items()))}), "
          f"{(data_start + total) / 2**30:.2f} GiB")


# ------------------------------------------------------------------- lector
class Reader:
    def __init__(self, data):
        self.d, self.o = data, 0

    def take(self, fmt):
        v = struct.unpack_from(fmt, self.d, self.o)
        self.o += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.take("<Q")
        s = bytes(self.d[self.o:self.o + n]).decode("utf-8")
        self.o += n
        return s

    def value(self, t):
        sizes = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i",
                 T_F32: "<f", T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}
        if t in sizes:
            return self.take(sizes[t])
        if t == T_STR:
            return self.string()
        if t == T_ARR:
            et, n = self.take("<IQ")
            if et in sizes and struct.calcsize(sizes[et]) == 1:
                v = bytes(self.d[self.o:self.o + n])
                self.o += n
                return v
            return [self.value(et) for _ in range(n)]
        raise SystemExit(f"tipo GGUF desconocido {t}")


def read_gguf(path):
    f = open(path, "rb")
    data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    r = Reader(data)
    if bytes(data[:4]) != MAGIC:
        raise SystemExit("no es GGUF")
    r.o = 4
    ver, nt, nkv = r.take("<I"), r.take("<Q"), r.take("<Q")
    kv = {}
    for _ in range(nkv):
        k = r.string()
        kv[k] = r.value(r.take("<I"))
    tens = {}
    for _ in range(nt):
        name = r.string()
        nd = r.take("<I")
        dims = list(struct.unpack_from("<%dQ" % nd, data, r.o))
        r.o += 8 * nd
        gt, off = r.take("<I"), r.take("<Q")
        tens[name] = (dims, gt, off)
    align = kv.get("general.alignment", ALIGN)
    start = (r.o + align - 1) // align * align
    return data, ver, kv, tens, start


def dequant(blob, gtype, n):
    if gtype == G_F32:
        return np.frombuffer(blob, dtype=np.float32, count=n)
    if gtype == G_F16:
        return np.frombuffer(blob, dtype=np.float16, count=n).astype(np.float32)
    b = np.frombuffer(blob, dtype=np.uint8).reshape(-1, 2 + QK8_0)
    d = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(-1)


def cmd_verify(a):
    st = Safetensors(a.src)
    data, ver, kv, tens, start = read_gguf(a.out)
    bad = 0
    print(f"GGUF v{ver}: {len(tens)} tensores, {len(kv)} metadatos, alineacion "
          f"{kv.get('general.alignment', ALIGN)}")
    missing = set(st.tensors) - set(tens)
    extra = set(tens) - set(st.tensors)
    if missing or extra:
        print("faltan:", sorted(missing)[:5], "sobran:", sorted(extra)[:5])
        bad += 1
    worst = {}
    for name in sorted(set(st.tensors) & set(tens)):
        dims, gt, off = tens[name]
        src = st.load(name)
        shape = tuple(src.shape)
        if dims != gguf_dims(shape):
            print(f"forma distinta {name}: {dims} vs {shape}")
            bad += 1
            continue
        n = int(np.prod(shape)) if shape else 1
        if len(dims) > 3:
            print(f"{name}: mas de 3 dimensiones")
            bad += 1
        if (start + off) % ALIGN:
            print(f"{name}: offset sin alinear")
            bad += 1
        blob = data[start + off:start + off + nbytes(n, gt)]
        got = dequant(blob, gt, n)
        ref = np.ascontiguousarray(src, dtype=np.float32).reshape(-1)
        if gt == G_F32:
            ok = np.array_equal(got, ref)
            err = 0.0 if ok else float(np.abs(got - ref).max())
        elif gt == G_F16:
            ok = np.array_equal(got, ref.astype(np.float16).astype(np.float32))
            err = float(np.abs(got - ref).max())
        else:
            blocks = ref.reshape(-1, QK8_0)
            scale = np.abs(blocks).max(axis=1) / 127.0
            e = np.abs(got.reshape(-1, QK8_0) - blocks).max(axis=1)
            ok = bool(np.all(e <= scale * 0.5 * 1.01 + 1e-12))
            err = float(e.max())
        key = {G_F32: "F32", G_F16: "F16", G_Q8_0: "Q8_0"}[gt]
        w = worst.setdefault(key, [0, 0.0])
        w[0] += 1
        w[1] = max(w[1], err)
        if not ok:
            print(f"DIFIERE {name} ({key}) error max {err}")
            bad += 1
    for k, (c, e) in sorted(worst.items()):
        print(f"  {k}: {c} tensores, error absoluto maximo {e:.3g}")
    # metadatos imprescindibles
    for key in ("general.architecture", "general.license", "seamless_m4t_v2.hidden_size",
                "seamless_m4t_v2.vocab_size"):
        print(f"  {key} = {kv.get(key)!r}")
    ntok = len(kv.get("seamless_m4t_v2.tokenizer.text.tokens", []))
    print(f"  tokens de texto: {ntok} (esperado {kv.get('seamless_m4t_v2.vocab_size')})")
    if ntok != kv.get("seamless_m4t_v2.vocab_size"):
        bad += 1
    print("RESULTADO:", "CORRECTO" if bad == 0 else f"{bad} problemas")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect"); p.add_argument("src"); p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("convert"); p.add_argument("src"); p.add_argument("out")
    p.add_argument("--type", choices=sorted(GTYPE), default="f16"); p.set_defaults(fn=cmd_convert)
    p = sub.add_parser("verify"); p.add_argument("src"); p.add_argument("out"); p.set_defaults(fn=cmd_verify)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
