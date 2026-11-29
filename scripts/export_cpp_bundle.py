"""Write one language's scoring data as a single flat file for the C++ core (cpp/, docs/CPP_PORT.md).

    python scripts/export_cpp_bundle.py --lang en [--out DIR]

Output: DIR/pronunciada-<lang>.bin (default DIR: ~/.cache/pronunciada/cpp/bundles). The C++ reader
(cpp/pronunciada/csrc/pronunciation-bundle.cc) maps the file and hands out typed arrays by name; it
reads no .npz, zip or JSON.

File layout (little-endian):
    bytes 0-7    b"PRNCBNDL"
    uint32       format version (1)
    uint32       number of entries
    per entry    uint16 name length, name (UTF-8), uint8 type, uint8 ndim, uint32 dims[ndim],
                 uint64 offset of the data from the start of the file, uint64 byte length
    data         each array aligned to 8 bytes
Types: 0 text (UTF-8 bytes; a list of strings is joined with "\\n"), 1 float32, 2 float64, 3 int16,
4 int32, 5 int64, 6 uint8, 7 uint32.

Everything is copied from the packaged data files without change (same dtypes), so the C++ core
computes with the numbers the Python scorer uses. The entries are listed in docs/CPP_PORT.md.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAGIC = b"PRNCBNDL"
FORMAT_VERSION = 1
DEFAULT_OUT = Path("~/.cache/pronunciada/cpp/bundles").expanduser()
TYPES = {"text": 0, "<f4": 1, "<f8": 2, "<i2": 3, "<i4": 4, "<i8": 5, "|u1": 6, "<u4": 7}
NATIVE_FEATURES = ("llr_sub", "llr_del", "n_frames")


class Bundle:
    def __init__(self):
        self.entries: list[tuple[str, int, tuple, bytes]] = []
        self.names: set[str] = set()

    def _add(self, name: str, code: int, shape: tuple, data: bytes) -> None:
        if name in self.names:
            raise ValueError(f"duplicate entry {name!r}")
        self.names.add(name)
        self.entries.append((name, code, tuple(int(s) for s in shape), data))

    def text(self, name: str, value: str) -> None:
        b = value.encode("utf-8")
        self._add(name, 0, (len(b),), b)

    def lines(self, name: str, values) -> None:
        values = [str(v) for v in values]
        if any("\n" in v for v in values):
            raise ValueError(f"{name}: a value contains a newline")
        self.text(name, "\n".join(values))

    def array(self, name: str, a, dtype: str | None = None) -> None:
        a = np.asarray(a)
        if dtype is not None:
            a = a.astype(dtype)
        a = np.ascontiguousarray(a)
        key = a.dtype.str if a.dtype.str in TYPES else {"|b1": "|u1", "|i1": None}.get(a.dtype.str)
        if a.dtype.str == "|b1":
            a = a.astype("|u1")
        if key is None or key not in TYPES:
            raise ValueError(f"{name}: unsupported dtype {a.dtype}")
        self._add(name, TYPES[key], a.shape if a.ndim else (1,), a.tobytes())

    def scalar(self, name: str, v: float) -> None:
        self.array(name, np.array([v], np.float64))

    def write(self, path: Path) -> int:
        head = 8 + 4 + 4 + sum(2 + len(n.encode()) + 2 + 4 * len(s) + 16 for n, _, s, _ in self.entries)
        off = (head + 7) // 8 * 8
        table, blobs = [], []
        for name, code, shape, data in self.entries:
            nb = name.encode("utf-8")
            table.append(struct.pack("<H", len(nb)) + nb + struct.pack("<BB", code, len(shape))
                         + struct.pack(f"<{len(shape)}I", *shape) + struct.pack("<QQ", off, len(data)))
            pad = (-len(data)) % 8
            blobs.append(data + b"\0" * pad)
            off += len(data) + pad
        out = MAGIC + struct.pack("<II", FORMAT_VERSION, len(self.entries)) + b"".join(table)
        out += b"\0" * ((-len(out)) % 8)
        assert len(out) == (head + 7) // 8 * 8
        out += b"".join(blobs)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(out)
        return len(out)


def add_level_model(b: Bundle, role: str, name: str, calib_dir: Path) -> None:
    """A calibrator (<name>.npz) under model/<role>/: its input columns, heads and tree arrays."""
    with np.load(calib_dir / f"{name}.npz", allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    meta = json.loads(bytes(arr.pop("meta")).decode("utf-8"))
    p = f"model/{role}/"
    b.text(p + "name", name)
    b.lines(p + "num", meta["num"])
    b.lines(p + "cat", meta["cat"])
    b.text(p + "encoding", meta.get("encoding", "codes"))
    for c in meta["cat"]:
        b.lines(p + f"vocab/{c}", meta["vocab"][c])
    b.lines(p + "heads", list(meta["heads"]))
    for h, hm in meta["heads"].items():
        q = p + h + "/"
        b.text(q + "kind", hm["kind"])
        if hm["kind"] == "prob":
            b.text(q + "calib", hm["calib"]["kind"])
            if hm["calib"].get("params"):
                b.array(q + "params", np.asarray(hm["calib"]["params"], np.float64))
        if hm.get("clip"):
            b.array(q + "clip", np.asarray(hm["clip"], np.float64))
        for k, v in arr.items():
            if k.startswith(h + "/"):
                b.array(q + k[len(h) + 1:], v)


def add_native(b: Bundle, lang: str, data: Path) -> None:
    """Native statistics as one sorted key table: "P\\tphone\\tposition\\tfeature", "H\\tphone\\tfeature",
    "C\\tclass\\tfeature", "G\\tfeature" -> count, mean, std (the three features the tables read)."""
    f = data / "native" / f"{lang}.json"
    if not f.exists():
        return
    s = json.loads(f.read_text(encoding="utf-8"))["stats"]
    rows = {}
    for ph, by_pos in s["phone_pos"].items():
        for pos, feats in by_pos.items():
            for ft in NATIVE_FEATURES:
                if ft in feats:
                    rows[f"P\t{ph}\t{pos}\t{ft}"] = feats[ft]
    for ph, feats in s["phone"].items():
        for ft in NATIVE_FEATURES:
            if ft in feats:
                rows[f"H\t{ph}\t{ft}"] = feats[ft]
    for cl, feats in s["class"].items():
        for ft in NATIVE_FEATURES:
            if ft in feats:
                rows[f"C\t{cl}\t{ft}"] = feats[ft]
    for ft in NATIVE_FEATURES:
        rows[f"G\t{ft}"] = s["global"][ft]
    keys = sorted(rows)
    b.lines("native/keys", keys)
    for col in ("count", "mean", "std"):
        b.array(f"native/{col}", np.array([float(rows[k][col]) for k in keys], np.float64))


def add_caps(b: Bundle, lang: str, calib_dir: Path) -> None:
    f = calib_dir / "contrast_caps.json"
    c = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    caps = list(c.get("langs", {}).get(lang, {}).items())
    b.array("caps/count", np.array([len(caps)], np.int32))
    if not caps:
        return
    b.lines("caps/features", c["features"])
    for k, (cls, off) in enumerate(caps):
        m = c["classes"][cls]
        p = f"caps/{k}/"
        b.text(p + "class", cls)
        b.lines(p + "members", m["members"][lang])
        # gate: expected sound (or "*") -> the competing tokens that make the cap fire
        b.lines(p + "gate", [f"{key}\t{' '.join(v)}" for key, v in m["gate"].items()])
        b.array(p + "coef", np.asarray(m["coef"], np.float64))
        b.scalar(p + "b", float(m["b"]))
        b.scalar(p + "offset", float(off))


def data_file(rel: str) -> Path:
    import pronunciada

    return Path(pronunciada.__file__).resolve().parent / "data" / rel


def build(lang: str) -> Bundle:
    import pronunciada
    from pronunciada import audio as AU
    from pronunciada import calibrate as C
    from pronunciada import variants as V
    from pronunciada.text import ipa as IPA

    data = Path(pronunciada.__file__).resolve().parent / "data"
    calib = data / "calib"
    cfg = json.loads((calib / "config.json").read_text(encoding="utf-8"))
    b = Bundle()
    b.text("meta/lang", lang)
    b.text("meta/package_version", pronunciada.__version__)
    tokens = list(IPA.load_tokens())
    b.lines("meta/tokens", tokens)
    b.lines("phones/modifiers", sorted(IPA.MODIFIERS))
    for nm, attr in (("vowels", "_VOWELS"), ("stops", "_STOPS"), ("fricatives", "_FRICS"), ("nasals", "_NASALS"),
                     ("liquids", "_LIQ")):
        b.lines(f"phones/{nm}", sorted(getattr(V, attr)))
    b.lines("phones/affricates", sorted(a + c for a, c in V._AFFR))
    # acoustic stage
    b.scalar("meta/edge_target_s", AU.EDGE_TARGET_S)
    b.scalar("meta/edge_trigger_s", AU.EDGE_TRIGGER_BY_LANG.get(lang, AU.EDGE_TRIGGER_S))
    b.scalar("meta/edge_rel_db", AU.EDGE_REL_DB)
    b.scalar("meta/edge_noise_db", AU.EDGE_NOISE_DB)
    af = data / "adapters" / f"{lang}.npz"
    if af.exists():
        with np.load(af, allow_pickle=False) as z:
            b.text("adapter/kind", str(z["kind"]))
            b.scalar("adapter/floor", float(z["floor"]))
            b.scalar("adapter/scale", float(z["scale"]))
            for k in z.files:
                if k not in ("kind", "floor", "scale", "meta"):
                    b.array(f"adapter/{k}", z[k].astype(np.float32))
    add_native(b, lang, data)
    with np.load(calib / "phone_dist.npz", allow_pickle=False) as z:
        if list(z["tokens"]) != tokens:
            raise ValueError("phone_dist.npz is not in token order")
        b.array("dist", z["dist"].astype(np.float32))
    # calibrators: the shown sound model, the universal one, word, word 0-10, sentence
    uni = cfg["universal_sound_model"]
    name, bias = C.sound_model_for(lang)
    b.scalar("meta/universal_bias", float(cfg.get("bias", {}).get(lang, 0.0)))
    b.scalar("meta/sound_bias", float(bias))
    add_level_model(b, "universal", uni, calib)
    if name != uni:
        add_level_model(b, "sound", name, calib)
    add_level_model(b, "word", "word", calib)
    add_level_model(b, "word_reg", "word_reg", calib)
    # the posteriors-only sentence trees (config "sentence_model"); the newer English trees read
    # delivery features and internal layers and give the same sentence probability
    add_level_model(b, "sentence", cfg.get("sentence_model", {}).get(lang, "sentence"), calib)
    add_caps(b, lang, calib)
    om = json.loads((calib / "omission.json").read_text(encoding="utf-8"))
    b.array("omission/coef", np.asarray(om["coef"], np.float64))
    b.scalar("omission/clip", float(om["clip"]))
    from pronunciada import r20 as R20

    # round 20: weak words are re-scored against the other readings the target gives (Spanish numbers)
    b.array("meta/word_alternatives", np.array([1 if R20.any_on(lang) else 0], np.int32))
    shift = cfg.get("uncertain_word", {}).get(lang)
    b.scalar("meta/uncertain_shift", float("nan") if shift is None else float(shift))
    add_prosody(b, lang, cfg, data)
    add_scores(b, lang, cfg, calib)
    add_heads(b, lang)
    return b


def _attr_head(b: Bundle, prefix: str, name: str) -> None:
    """One coaching attribute head (pronunciada/attr_heads.py): columns, standardisation, softmax layer."""
    from pronunciada import attr_heads as AH

    m = AH.shipped().heads[name]
    b.array(prefix + "cols", m["cols"].astype(np.int32))
    b.array(prefix + "ctx", np.array([1 if m["ctx"] else 0], np.int32))
    for k in ("mu", "sd", "W", "b"):
        b.array(prefix + k, m[k].astype(np.float32))
    b.lines(prefix + "classes", m["classes"])


def _mlp_head(b: Bundle, prefix: str, path: Path) -> None:
    """A sound-class head: one GELU hidden layer, or a linear softmax."""
    with np.load(path, allow_pickle=False) as z:
        b.lines(prefix + "classes", [str(c) for c in z["classes"].tolist()])
        for q in ("mu", "sd", "W1", "b1", "W2", "b2", "W", "b"):
            if q in z.files:
                b.array(prefix + q, z[q].astype(np.float32))


def add_length(b: Bundle, lang: str) -> None:
    """Japanese: the length channel (pronunciada/length.py with the round-19 model of length_r19.py)."""
    from pronunciada import attr_heads as AH
    from pronunciada import length as L
    from pronunciada.ja_round19 import on

    par = L.params(lang)
    if par is None:
        return
    if lang != "ja" or not par.get("r19"):
        raise ValueError("the C++ core has the Japanese round-19 length model only")
    b.text("length/lang", lang)
    b.array("length/r19_labels", np.array([1 if on("labels") else 0], np.int32))
    for c in ("v", "c"):
        M = par["model"][c]
        if "feat" not in M:
            raise ValueError("length model: trees expected")
        p = f"length/model/{c}/"
        b.lines(p + "features", M["features"])
        b.scalar(p + "init", float(M["init"]))
        b.scalar(p + "learning_rate", float(M["learning_rate"]))
        b.array(p + "feat", np.asarray(M["feat"], np.int32))
        b.array(p + "thr", np.asarray(M["thr"], np.float64))
        b.array(p + "leaf", np.asarray(M["leaf"], np.float64))
    W = par["word"]
    b.array("length/word/knee", np.asarray(W["knee"], np.float64))
    b.scalar("length/word/width", float(W["width"]))
    b.scalar("length/word/floor", float(W["floor"]))
    H = par.get("head")
    if H:
        mem, cls = [], []
        for ipa in H["members"]:
            c = AH.labels(ipa).get("long")
            if c is not None:
                mem.append(ipa)
                cls.append(c)
        b.lines("length/head/members", mem)
        b.lines("length/head/member_class", cls)
        _attr_head(b, "length/head/attr/", "long")


def add_carriers(b: Bundle, lang: str) -> None:
    """French: the short native recordings a short clip is heard after (pronunciada/audio.py carriers)."""
    from pronunciada import audio as AU

    cars = AU.carriers(lang)
    b.array("carrier/count", np.array([len(cars)], np.int32))
    if not cars:
        return
    b.scalar("carrier/max_speech_s", float(AU.CARRIER_MAX_SPEECH_S))
    b.scalar("carrier/gap_s", float(AU.CARRIER_GAP_S))
    for k, c in enumerate(cars):
        b.array(f"carrier/{k}", np.asarray(c, np.float32))


def add_lang_identity(b: Bundle, lang: str) -> None:
    """The language-specific identity channels of round 19: German (knee factor), Korean (a word
    log-odds change that also reads the extra-sound evidence), Japanese (the word step), and the
    German word recalibration."""
    calib = data_file("calib")
    if lang == "de":
        _mlp_head(b, "lang_id/", data_file("coach/de_identity.npz"))
        c = json.loads((calib / "de_identity_word.json").read_text(encoding="utf-8"))
        b.lines("lang_id/offset_classes", list(c.get("offset", {})))
        b.array("lang_id/offset", np.asarray(list(c.get("offset", {}).values()), np.float64))
        b.array("lang_id/knee", np.asarray(c["knee"], np.float64))
        b.scalar("lang_id/width", float(c["width"]))
        b.scalar("lang_id/floor", float(c["floor"]))
        w = json.loads((calib / "word_lang" / "de.json").read_text(encoding="utf-8"))
        if w["features"][0] != "z_word":
            raise ValueError("word_lang/de.json: unexpected first feature")
        b.lines("word_lang/features", w["features"][1:])
        b.array("word_lang/coef", np.asarray(w["coef"], np.float64))
        b.scalar("word_lang/b0", float(w["b0"]))
        b.scalar("word_lang/clip", float(w.get("clip", 12.0)))
        b.scalar("word_lang/oov_shift", float(w.get("oov_shift", 0.0)))
    elif lang == "ko":
        _mlp_head(b, "lang_id/", data_file("coach/ko_identity.npz"))
        c = json.loads((calib / "ko_identity_word.json").read_text(encoding="utf-8"))
        if c.get("form") != "delta" or c.get("rivals") or c.get("offset"):
            raise ValueError("ko_identity_word.json: the C++ core has the delta form without rivals or offsets")
        b.array("lang_id/coef", np.asarray(c["coef"], np.float64))
        b.scalar("lang_id/cap_up", float(c.get("cap_up", float("inf"))))
        b.scalar("lang_id/ins_c", float(c.get("ins_c", 2.0)))
        nr = c.get("no_raise_below")
        b.scalar("lang_id/no_raise_below", float("nan") if nr is None else float(nr))
        b.lines("lang_id/thr_keys", list(c["thr"]))
        b.array("lang_id/thr", np.asarray(list(c["thr"].values()), np.float64))
    elif lang == "ja":
        from pronunciada import word_step as WS

        P = WS.params("ja")
        if P is None:
            return
        _mlp_head(b, "lang_id/", data_file("coach/ja_identity.npz"))
        cfg = P["cfg"]
        for k in ("c0", "a_id", "k_id", "a_len", "k_len", "a_mm", "cap"):
            b.scalar(f"word_step/{k}", float(cfg[k]))
        for k in ("a_long", "k_long", "a_ins", "k_ins"):
            b.scalar(f"word_step/{k}", float(cfg.get(k, 0.0)))
        b.lines("word_step/offset_keys", list(P["offsets"]))
        b.array("word_step/offsets", np.asarray(list(P["offsets"].values()), np.float64))
        b.scalar("word_step/offset_global", float(P["offset_global"]))


def add_heads(b: Bundle, lang: str) -> None:
    """The channels that read the speech model's internal layers per sound: the round-17 contrast heads
    (a cap on the shown sound log-odds) and the round-19 sound-identity head with its word rule."""
    from pronunciada import attr_heads as AH
    from pronunciada import contrast_heads as CH
    from pronunciada import identity as ID

    entries = CH.entries(lang)
    b.array("heads/count", np.array([len(entries)], np.int32))
    for k, e in enumerate(entries):
        p = f"heads/{k}/"
        b.text(p + "contrast", e["contrast"])
        b.array(p + "cap", np.array([1 if e.get("cap") else 0], np.int32))
        b.scalar(p + "s0", float(e["s0"]))
        b.scalar(p + "slope", float(e["slope"]))
        if e["contrast"] == "tense":
            # the Korean lax / tense head; members are the sounds with a "tense" mark in the target
            with np.load(data_file("coach/ko_tense.npz"), allow_pickle=False) as z:
                for q in ("mu", "sd", "W", "b"):
                    b.array(p + "tense/" + q, z[q].astype(np.float32))
            continue
        # the head class of each member's expected value (its articulatory label)
        mem, cls = [], []
        for ipa in e["members"]:
            c = AH.labels(ipa).get(e["head"])
            if c is not None:
                mem.append(ipa)
                cls.append(c)
        b.lines(p + "members", mem)
        b.lines(p + "member_class", cls)
        b.text(p + "head", e["head"])
        _attr_head(b, p + "attr/", e["head"])
    add_lang_identity(b, lang)
    add_carriers(b, lang)
    add_length(b, lang)
    if lang == "de" or not ID.enabled(lang):
        return
    H, cal = ID._head(lang), ID._cal(lang)
    rule = ID.rule(lang)
    p = "identity/"
    b.lines(p + "classes", [str(c) for c in H["classes"].tolist()])
    for q in ("mu", "sd", "W1", "b1", "W2", "b2"):
        b.array(p + q, H[q].astype(np.float32))
    b.lines(p + "merge", [f"{k}\t{v}" for k, v in cal.get("merge", {}).items()])
    b.lines(p + "skip", list(cal.get("skip", ())))
    sd = cal.get("skip_deletable")
    b.scalar(p + "skip_deletable", float("nan") if sd is None else float(sd))
    off = cal.get("offset", {})
    b.lines(p + "offset_classes", list(off))
    b.array(p + "offset", np.asarray([float(v) for v in off.values()], np.float64))
    b.text(p + "form", rule.get("form", "knee"))
    b.text(p + "on", rule.get("on") or "prob")
    if rule.get("form", "knee") == "knee":
        b.array(p + "knee", np.asarray(rule["knee"], np.float64))
        b.scalar(p + "width", float(rule["width"]))
        b.scalar(p + "floor", float(rule["floor"]))
    else:
        b.array(p + "coef", np.asarray(rule["coef"], np.float64))
        b.scalar(p + "cap", float(rule.get("cap", 3.0)))
    for q in ("no_raise_below", "tone_gate", "no_raise_ins_below"):
        v = rule.get(q)
        b.scalar(p + q, float("nan") if v is None else float(v))
    if rule.get("tone_ramp") is not None:
        b.array(p + "tone_ramp", np.asarray(rule["tone_ramp"], np.float64))
    nr = rule.get("no_raise_cls") or {}
    b.lines(p + "no_raise_cls", list(nr))
    b.array(p + "no_raise_cls_below", np.asarray([float(v) for v in nr.values()], np.float64))


def _projection(b: Bundle, prefix: str, name: str, calib: Path) -> bool:
    """The linear projection of pooled internal layers shipped inside a level file."""
    with np.load(calib / f"{name}.npz", allow_pickle=False) as z:
        if "proj/W" not in z.files:
            return False
        meta = json.loads(bytes(z["meta"]).decode("utf-8"))["projection"]
        b.lines(prefix + "layers", meta["layers"])
        b.lines(prefix + "names", meta["names"])
        for k in ("mu", "sd", "W", "b"):
            b.array(prefix + k, z[f"proj/{k}"].astype(np.float64))
    return True


def add_scores(b: Bundle, lang: str, cfg: dict, calib: Path) -> None:
    """What the human-scale scores read: the 0-10 word score model with its projection of the
    word's pooled layer, the nativeness model; for English the 0-2 sound score models with their
    per-sound layer inputs, the sentence trees with the delivery inputs and the sequence head.
    (English's coaching model sound_E is not written: no score reads it.)"""
    from pronunciada import acoustic as A

    keys = list(A.ALL_LAYER_OUTPUTS)
    b.lines("layers/keys", keys)
    b.lines("layers/outputs", [A.ALL_LAYER_OUTPUTS[k] for k in keys])
    ws = cfg.get("word_score_model", {}).get(lang)
    if ws and (calib / f"{ws}.npz").exists():
        add_level_model(b, "word_score", ws, calib)
        _projection(b, "word_score_proj/", ws, calib)
    sname = cfg.get("sound_score_model", {}).get(lang)
    if sname:
        add_level_model(b, "sound_score", sname, calib)
        meta = json.loads(bytes(np.load(calib / f"{sname}.npz")["meta"]).decode("utf-8"))
        b.scalar("sound_score/blend", float(meta.get("blend", 0.0)))
        with np.load(calib / f"{sname}_ctx.npz", allow_pickle=False) as z:
            for k in ("mu", "sd", "W", "b"):
                b.array(f"sound_ctx/{k}", z[k].astype(np.float32))
        # native prototypes of the expected sound (the file of the detail model)
        dname = cfg.get("sound_detail_model", {}).get(lang)
        with np.load(calib / f"{dname}_emb.npz", allow_pickle=False) as z:
            b.array("sound_proto/mu", z["proto_mu"].astype(np.float32))
            b.array("sound_proto/sd", z["proto_sd"].astype(np.float32))
            b.array("sound_proto/P", z["proto_P"].astype(np.float32))
            b.lines("sound_proto/phones", z["proto_phones"].tolist())
        rname = cfg.get("sound_rank_model", {}).get(lang)
        if rname:
            add_level_model(b, "sound_rank", rname, calib)
            meta = json.loads(bytes(np.load(calib / f"{rname}.npz")["meta"]).decode("utf-8"))
            b.scalar("sound_rank/weight", float(meta.get("weight", 0.0)))
    sh = cfg.get("sentence_head", {}).get(lang)
    if sh:
        # the product's sentence trees replace the posteriors-only ones written above
        for name in [n for n in b.names if n.startswith("model/sentence/")]:
            b.names.discard(name)
        b.entries = [e for e in b.entries if not e[0].startswith("model/sentence/")]
        add_level_model(b, "sentence", sh["trees"], calib)
        _projection(b, "sentence_proj/", sh["trees"], calib)
        if sh.get("seq"):
            with np.load(calib / f"{sh['seq']}.npz", allow_pickle=False) as z:
                b.array("seq/onnx", np.frombuffer((calib / f"{sh['seq']}.onnx").read_bytes(), np.uint8))
                b.lines("seq/layers", [str(x) for x in z["layers"]])
                b.lines("seq/tab_cols", [str(x) for x in z["tab_cols"]])
                b.lines("seq/utt_cols", [str(x) for x in z["utt_cols"]])
                b.lines("seq/vocab", [str(x) for x in z["vocab"]])
                for k in ("tab_mu", "tab_sd", "utt_mu", "utt_sd"):
                    b.array(f"seq/{k}", z[k].astype(np.float64))
                b.scalar("seq/tab_clip", float(z["tab_clip"][0]))
                b.scalar("seq/utt_clip", float(z["utt_clip"][0]))
                for k in z["layers"]:
                    b.array(f"seq/lay_{k}_mu", z[f"lay_{k}_mu"].astype(np.float32))
                    b.array(f"seq/lay_{k}_sd", z[f"lay_{k}_sd"].astype(np.float32))
            b.scalar("seq/weight", float(sh["seq_weight"]))
            b.scalar("seq/sound_weight", float(sh.get("sound_weight", 0.0)))
            b.scalar("seq/word_weight", float(sh.get("word_weight", 0.0)))
    nv = cfg.get("nativeness", {})
    if nv.get("model") and (calib / f"{nv['model']}.npz").exists():
        with np.load(calib / f"{nv['model']}.npz", allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta"]).decode("utf-8"))
            if lang in meta["reference"]:
                b.lines("nativeness/layers", meta["layers"])
                for k in ("mu", "sd", "W"):
                    b.array(f"nativeness/{k}", z[k].astype(np.float64))
                b.scalar("nativeness/b", float(z["b"][0]))
                b.array("nativeness/reference", np.asarray(meta["reference"][lang], np.float64))
                b.array("nativeness/calibration", np.asarray(meta.get("calibration", (1.0, 0.0)), np.float64))
                adj = nv.get("langs", {}).get(lang)
                if adj:
                    b.array("nativeness/penalty", np.array([adj["start"], adj["width"], adj["max"]], np.float64))
    rc = calib / f"sentence_{lang}_recal.json"
    if rc.exists():
        c = json.loads(rc.read_text(encoding="utf-8"))
        if c["inputs"] != ["accuracy", "fluency", "prosodic", "total", "mean_tone_prob", "mean_log_tone_prob",
                           "share_tone_prob_below_0.5"]:
            raise ValueError(f"{rc}: unexpected inputs")
        b.lines("sentence_recal/scores", list(c["scores"]))
        for k, m in c["scores"].items():
            b.array(f"sentence_recal/{k}", np.asarray(m["coef"], np.float64))


def add_prosody(b: Bundle, lang: str, cfg: dict, data: Path) -> None:
    """Tones (Mandarin) or word stress: the model with what it reads, the word-level factor, the
    stress reliability rule; for Mandarin also the word-level contrast factor's partner, the
    per-character score. The word-level contrast factor itself is written for every language
    that has one."""
    from pronunciada import _resample as RS
    from pronunciada import acoustic as A
    from pronunciada import prosody as PR
    from pronunciada.prosody import features as PF

    calib = data / "calib"
    cw = calib / "contrast_word" / f"{lang}.json"
    if cw.exists():
        c = json.loads(cw.read_text(encoding="utf-8"))
        b.array("contrast_word/knee", np.asarray(c["knee"], np.float64))
        b.scalar("contrast_word/width", float(c["width"]))
        b.scalar("contrast_word/floor", float(c["floor"]))
    # 16 kHz -> 8 kHz low-pass of the pitch tracker (scipy's resample_poly design), with the
    # leading zeros that centre it, as pronunciada/_resample.py builds it for float32 input;
    # every language: the delivery measures read the pitch track too
    h, half_len = RS.lowpass(1, 2)
    h = h.astype(np.float32).astype(np.float64)
    b.array("pitch/resample_taps", np.concatenate([np.zeros(2 - half_len % 2), h]))
    b.array("pitch/resample_skip", np.array([(half_len + 2 - half_len % 2) // 2], np.int32))
    kind = PR.kind_of(lang)
    if kind is None:
        return
    stem = PR.default_model(lang)
    meta = json.loads((data / "prosody" / f"{stem}.json").read_text(encoding="utf-8"))
    b.text("prosody/kind", kind)
    b.text("prosody/model", stem)
    b.array("prosody/onnx", np.frombuffer((data / "prosody" / f"{stem}.onnx").read_bytes(), np.uint8))
    b.array("prosody/ctx_len", np.array([int(meta["ctx_len"])], np.int32))
    if kind == "tone":
        if not meta.get("sequence"):
            raise ValueError("the C++ core runs the utterance-level tone model only")
        b.scalar("prosody/temperature", float(meta["temperature"]))
        b.array("prosody/platt", np.asarray(meta["platt"], np.float64))
        b.lines("prosody/leniency", meta.get("leniency", ["neutral4"]))
    else:
        langs = meta["langs"]
        b.array("prosody/platt", np.asarray(meta["platt"].get(lang, meta["platt"].get("all")), np.float64))
        lang_id = (langs.index(lang) if lang in langs else 0) if meta.get("n_lang") else -1
        b.array("prosody/lang_id", np.array([lang_id], np.int32))
    inputs = meta.get("inputs", {})
    b.lines("prosody/inputs", [k for k in ("reg", "lowmel", "zemb") if inputs.get(k)])
    if inputs.get("zemb"):
        with np.load(data / "prosody" / f"{stem}.zemb.npz", allow_pickle=False) as z:
            b.array("prosody/zemb_mu", z["mu"].astype(np.float32))
            b.array("prosody/zemb_W", z["W"].astype(np.float32))
        # the model outputs (internal layers) whose per-syllable mean is projected
        b.lines("prosody/zemb_outputs", [A.ALL_LAYER_OUTPUTS[k] for k in meta["zemb_layers"]])
    if inputs.get("lowmel"):
        W, hb = PF._low_mel_bank()                      # [bins, 20] float32
        b.array("prosody/lowmel_bank", np.ascontiguousarray(W, np.float32))
        win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85
        b.array("prosody/lowmel_window", win.astype(np.float32))
    pc = calib / "prosody" / f"{lang}.json"
    if pc.exists():
        c = json.loads(pc.read_text(encoding="utf-8"))
        if c.get("kind") != kind or (kind == "tone" and c.get("tone_model", stem) != stem):
            raise ValueError(f"{pc} was not fitted on {stem}")
        b.array("prosody_word/coef", np.asarray(c["coef"], np.float64))
        b.scalar("prosody_word/c_len", float(c["c_len"]))
        b.scalar("prosody_word/c_str", float(c["c_str"]))
    sr = calib / "stress_rel" / f"{lang}.json"
    if kind == "stress" and sr.exists():
        c = json.loads(sr.read_text(encoding="utf-8"))
        if c["rel"] != ["voiced_share", "voicing", "energy_db", "log_nsyl", "snr_db", "rate"]:
            raise ValueError(f"{sr}: unexpected reliability inputs")
        for k in ("rel_mu", "rel_sd", "rel_median", "coef"):
            b.array(f"stress_rel/{k}", np.asarray(c[k], np.float64))
        b.scalar("stress_rel/b0", float(c["b0"]))
        b.scalar("stress_rel/shift", float(c["shift"]))
    name = cfg.get("char_score", {}).get(lang)
    if name:
        add_level_model(b, "char", name, calib)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    b = build(a.lang)
    dest = a.out / f"pronunciada-{a.lang}.bin"
    n = b.write(dest)
    print(f"{dest}  {n / 1e6:.2f} MB  {len(b.entries)} entries")


if __name__ == "__main__":
    main()
