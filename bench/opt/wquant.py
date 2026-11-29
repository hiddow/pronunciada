"""Weight-only quantisation of the backbone's MatMul weights in NumPy, written as MatMulNBits.

    # input second moments H = mean x x^T of every MatMul input, fp32 model, calibration clips
    python bench/opt/wquant.py stats [--n 120]
    # sensitivity: one group (or one MatMul) at a time quantised, the rest fp32, on 40 parity clips
    python bench/opt/wquant.py sweep g4a g4a64 g4a128 g4a16 g8 [--offset 0|1]
    python bench/opt/wquant.py sweep g4a --unit node [--offset 0|1]
    # mixed-precision layout for a file-size budget (greedy knapsack over the sweeps)
    python bench/opt/wquant.py plan <name> --budget 52 --options g4a128,g4a64,g4a,g4a16,g8 \
        --extra '{"sequential": true, "other_fp16": true}'
    # fake-quant screen (no file written): dequantised weights fed to the fp32 graph as overrides;
    # --n -2 = the 120 parity clips that neither sweep offset used
    python bench/opt/wquant.py screen <recipe> [...] [--n 40 | --n -1 | --n -2]
    # build a candidate from a recipe (a name in RECIPES, a JSON file, bench/opt/wq_recipes/<name>.json
    # or $PRONUNCIADA_CACHE/opt/wq/recipes/<name>.json)
    python bench/opt/wquant.py build <recipe> [...]

The two candidates proposed for the gate are committed as recipes (bench/opt/wq_recipes/wq-u52.json,
wq-u50.json): `stats` then `build wq-u52` rebuilds them without the sweeps.

Runs in the main virtualenv (numpy, onnx, onnxruntime; nothing else; WQ_THREADS / OMP_NUM_THREADS
limit the threads, 3 by default). Model files go to $PRONUNCIADA_CACHE/opt/candidates/<name>/model.onnx
+ build.json, as in build_small.py, and are measured with the same tools (sensitivity.py posterr,
candidates parity, profile).

Data. Tuning data are practice clips only (FLEURS train): the second moments come from the 120
calibration clips of bench/opt/sensitivity.py feats (calib_feats.npz, 12 FLEURS-train recordings per
language, disjoint from the 200 parity clips). Sweeps read 2 x 40 of the 200 parity clips (every 5th
clip from offset 0 and 1); layouts were checked on the other 120 parity clips. Nothing held out is
read.

How it was tuned (all on the practice clips above, fake-quant, mean per-frame KL(fp32 || candidate)):
- all MatMuls at 4 bits, block 32: RTN 9.9e-3, MSE scales 9.0e-3, GPTQ 4.5e-3, GPTQ asymmetric
  3.3e-3 (40 clips). Damping 0.001 / 0.01 / 0.1, act-order and the diag(H) weighting of the scale
  search changed nothing beyond the noise of the measure (about +-30 % per group); asymmetric was
  kept. Sequential GPTQ (stage by stage, statistics re-collected after the earlier stages are
  quantised) took another 8 % off. GPTQ also halves the 8-bit error (all-8-bit: 5.8e-5 RTN, 2.3e-5).
- 2 bits costs about 30 x the 4-bit error per group (stack-3 feed-forward alone: 9e-4); not used.
- errors add up across groups (sum of the 28 single-group KLs 3.1e-3, all together 3.3e-3), which is
  what the knapsack in `plan` relies on. A layout chosen on one 40-clip sweep came out 1.3 to 1.5 x
  worse on clips it was not chosen on (winner's curse), so the final layouts average two sweeps.
- graph: the six encoder_pos If nodes carry the same 384 KB table (dedupe_if_constants, lossless,
  -1.9 MB); the non-MatMul float tensors (convolutions, biases, 2.1 MB) in float16 change the
  posteriors by KL 9e-8 (other_fp16, about -1 MB).

Methods, per MatMul weight W [K, N] (y = x W; MatMulNBits blocks run along K, one scale and
optional zero point per output column and block):
  rtn      round to nearest with min/max scale (symmetric: scale = max|w| / (2^(b-1) - 1); the
           reference point for the existing nb4 candidates)
  mse      round to nearest with the scale (and, asymmetric, the range) chosen per block from a
           grid of clip ratios to minimise the squared weight error, each input row weighted by
           diag(H) (the mean square of that input), so large-activation rows count more
  gptq     GPTQ (Frantar et al. 2022): quantise the K rows one at a time in order and spread each
           row's rounding error over the rows not yet quantised through the Cholesky factor of
           H^-1 (H damped by `damp` x mean diag); block scales chosen with the mse grid at the start
           of each block from the already-updated weights. `actorder` processes rows in order of
           decreasing diag(H) with block scales fixed beforehand (static groups).
Layout: a recipe gives a default {bits, block, sym, method} and overrides by MatMul group (the
groups of sensitivity.py: enc<s>/<module>, ctc_output, encoder_embed) or by node-name prefix.
Bits 2, 4 and 8 run in ONNX Runtime 1.32 CPU (MatMulNBits, block 16 to 256, with and without zero
points, checked bit-exact against a NumPy dequantisation); 3 bits was not tried.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
CACHE = Path(os.environ.get("PRONUNCIADA_CACHE") or Path.home() / ".cache" / "pronunciada")
WQ = CACHE / "opt" / "wq"
SENS = CACHE / "opt" / "sensitivity"
THREADS = int(os.environ.get("WQ_THREADS", "3"))


# ----------------------------------------------------------------------------- model helpers

def fp32_path() -> Path:
    """model.onnx (fp32), restored by common.default_backbone and kept as a hard link under opt/wq/,
    because other processes sharing the cache remove the plain download file after use."""
    from build_candidates import sha1
    from common import default_backbone

    keep = WQ / "fp32_model.onnx"
    if keep.exists():
        return keep
    WQ.mkdir(parents=True, exist_ok=True)
    src = default_backbone("fp32")
    os.link(src, keep)
    (WQ / "fp32_model.sha1").write_text(sha1(keep))
    return keep


def matmuls(m):
    """[(node, weight initializer name)] for every MatMul whose second input is an initializer."""
    init = {t.name for t in m.graph.initializer}
    return [(n, n.input[1]) for n in m.graph.node if n.op_type == "MatMul" and n.input[1] in init]


def group_of(node_name: str) -> str:
    """The group key of sensitivity.py groups(), for one MatMul node name."""
    import re

    parts = node_name.strip("/").split("/")
    if parts[0] == "encoder" and len(parts) > 3:
        mod = parts[4] if parts[2] == "encoder" and len(parts) > 4 else parts[2]
        return f"enc{parts[1]}/{re.sub(r'[0-9]+$', '', mod)}"
    return parts[0]


def session(model, threads=THREADS, overrides=None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    so.enable_mem_pattern = False
    keep = []
    for k, v in (overrides or {}).items():
        ov = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(v, dtype=np.float32))
        keep.append(ov)
        so.add_initializer(k, ov)
    s = ort.InferenceSession(model if isinstance(model, (bytes, str)) else str(model), so,
                             providers=["CPUExecutionProvider"])
    s._keep = keep
    return s


# ----------------------------------------------------------------------------- statistics

def stats(n: int | None) -> None:
    """H = sum over frames of x x^T (float64) and sum of x, per distinct MatMul input tensor."""
    import onnx

    WQ.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(fp32_path()))
    mm = matmuls(m)
    ins = sorted({n.input[0] for n, _ in mm})
    have = {o.name for o in m.graph.output}
    for t in ins:
        if t not in have:
            m.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
    s = session(m.SerializeToString())
    z = np.load(SENS / "calib_feats.npz")
    keys = sorted(z.files)[:n] if n else sorted(z.files)
    H, S, C = {}, {}, {}
    t0 = time.time()
    for i, k in enumerate(keys):
        x = z[k].astype(np.float32)
        outs = s.run(ins, {"x": x[None], "x_lens": np.array([len(x)], np.int64)})
        for name, a in zip(ins, outs):
            a = a.reshape(-1, a.shape[-1]).astype(np.float32)
            h = (a.T @ a).astype(np.float64)
            if name in H:
                H[name] += h
                S[name] += a.sum(0, dtype=np.float64)
                C[name] += len(a)
            else:
                H[name], S[name], C[name] = h, a.sum(0, dtype=np.float64), len(a)
        if i % 20 == 0:
            print(f"{i + 1}/{len(keys)} clips {time.time() - t0:.0f} s", flush=True)
    idx = {name: f"t{j:03d}" for j, name in enumerate(ins)}
    np.savez(WQ / "hessians.npz", **{idx[k] + "_H": (H[k] / C[k]).astype(np.float32) for k in ins},
             **{idx[k] + "_mu": (S[k] / C[k]).astype(np.float32) for k in ins})
    (WQ / "hessians.json").write_text(json.dumps({"clips": len(keys), "source": "calib_feats.npz (FLEURS train)",
                                                  "index": idx, "rows": {k: int(C[k]) for k in ins},
                                                  "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    print(f"stats: {len(ins)} inputs, {len(keys)} clips, {time.time() - t0:.0f} s -> {WQ / 'hessians.npz'}")


class Stats:
    def __init__(self):
        self.meta = json.loads((WQ / "hessians.json").read_text())
        self.z = np.load(WQ / "hessians.npz")

    def H(self, inp):
        return self.z[self.meta["index"][inp] + "_H"].astype(np.float64)


# ----------------------------------------------------------------------------- quantisers
# All work on Wt = W.T [N, K] (one row per output column), K padded to a multiple of the block.

GRID = np.linspace(1.0, 0.55, 19)


def _params(Wg, bits, sym, mse, wrow=None):
    """Scale and zero point per output column for one block Wg [N, g]; wrow [g] row weights."""
    maxq = 2 ** bits - 1
    if sym:
        half = 2 ** (bits - 1)
        amax = np.maximum(np.abs(Wg).max(1), 1e-12)
        cands = GRID if mse else np.array([1.0])
        best_s, best_e = None, None
        for r in cands:
            sc = amax * r / (half - 1)
            q = np.clip(np.round(Wg / sc[:, None]) + half, 0, maxq)
            e = (((q - half) * sc[:, None] - Wg) ** 2 * (1 if wrow is None else wrow)).sum(1)
            if best_s is None:
                best_s, best_e = sc, e
            else:
                b = e < best_e
                best_s, best_e = np.where(b, sc, best_s), np.where(b, e, best_e)
        return best_s, np.full(len(Wg), float(half))
    lo0, hi0 = np.minimum(Wg.min(1), 0), np.maximum(Wg.max(1), 0)
    cands = GRID if mse else np.array([1.0])
    best = None
    for r in cands:
        lo, hi = lo0 * r, hi0 * r
        sc = np.maximum(hi - lo, 1e-12) / maxq
        zp = np.clip(np.round(-lo / sc), 0, maxq)
        q = np.clip(np.round(Wg / sc[:, None]) + zp[:, None], 0, maxq)
        e = (((q - zp[:, None]) * sc[:, None] - Wg) ** 2 * (1 if wrow is None else wrow)).sum(1)
        if best is None:
            best = [sc, zp, e]
        else:
            b = e < best[2]
            best = [np.where(b, sc, best[0]), np.where(b, zp, best[1]), np.where(b, e, best[2])]
    return best[0], best[1]


def _q(w, sc, zp, maxq):
    return np.clip(np.round(w / sc) + zp, 0, maxq)


def quantise(W, cfg, H=None):
    """W [K, N] float -> (codes [N, kb, bs] uint8, scales [N, kb] f32, zps [N, kb] uint8, dequantised W)."""
    bits, bs, sym, meth = cfg["bits"], cfg["block"], cfg["sym"], cfg["method"]
    maxq = 2 ** bits - 1
    K, N = W.shape
    kb = (K + bs - 1) // bs
    Kp = kb * bs
    Wt = np.zeros((N, Kp))
    Wt[:, :K] = W.T
    d = np.ones(Kp)
    if H is not None:
        d[:K] = np.maximum(np.diag(H), 0)
    scales = np.zeros((N, kb))
    zps = np.zeros((N, kb))
    codes = np.zeros((N, Kp))
    wdiag = cfg.get("wdiag", True)
    if meth in ("rtn", "mse"):
        for b in range(kb):
            sl = slice(b * bs, (b + 1) * bs)
            sc, zp = _params(Wt[:, sl], bits, sym, meth == "mse", d[sl] if (wdiag and H is not None) else None)
            scales[:, b], zps[:, b] = sc, zp
            codes[:, sl] = _q(Wt[:, sl], sc[:, None], zp[:, None], maxq)
    elif meth == "gptq":
        Hp = np.eye(Kp)
        Hp[:K, :K] = H
        dead = np.diag(Hp) <= 0
        Hp[dead, dead] = 1.0
        Wt[:, dead] = 0.0
        Hp += np.eye(Kp) * cfg.get("damp", 0.01) * np.mean(np.diag(Hp)[:K])
        order = np.arange(Kp)
        if cfg.get("actorder"):
            # static groups: block scales from the original weights, then rows by decreasing diag(H)
            for b in range(kb):
                sl = slice(b * bs, (b + 1) * bs)
                scales[:, b], zps[:, b] = _params(Wt[:, sl], bits, sym, True, d[sl] if wdiag else None)
            order = np.argsort(-np.diag(Hp), kind="stable")
        Wp = Wt[:, order].copy()
        Hq = Hp[np.ix_(order, order)]
        Hinv = np.linalg.cholesky(np.linalg.inv(Hq)).T          # upper U, U^T U = H^-1
        lazy = max(bs, 128 // bs * bs)
        Qp = np.zeros_like(Wp)
        for i1 in range(0, Kp, lazy):
            i2 = min(i1 + lazy, Kp)
            W1 = Wp[:, i1:i2].copy()
            E1 = np.zeros_like(W1)
            U1 = Hinv[i1:i2, i1:i2]
            for i in range(i2 - i1):
                col = order[i1 + i]
                b = col // bs
                if not cfg.get("actorder") and (i1 + i) % bs == 0:
                    g = W1[:, i:i + bs]
                    scales[:, b], zps[:, b] = _params(g, bits, sym, True, d[col:col + bs] if wdiag else None)
                w = W1[:, i]
                q = _q(w, scales[:, b], zps[:, b], maxq)
                Qp[:, i1 + i] = q
                dq = (q - zps[:, b]) * scales[:, b]
                err = (w - dq) / U1[i, i]
                W1[:, i:] -= np.outer(err, U1[i, i:])
                E1[:, i] = err
            Wp[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
        codes[:, order] = Qp
    else:
        raise ValueError(meth)
    scales = scales.astype(np.float32)
    zps = zps.astype(np.uint8)
    codes = codes.astype(np.uint8)
    deq = ((codes.reshape(N, kb, bs).astype(np.float32) - zps[..., None]) * scales[..., None]).reshape(N, Kp)[:, :K].T
    return codes.reshape(N, kb, bs), scales, zps, np.ascontiguousarray(deq)


def _pack(v, bits):
    per = 8 // bits
    v = v.astype(np.uint8)
    pad = (-v.shape[-1]) % per
    if pad:
        v = np.pad(v, [(0, 0)] * (v.ndim - 1) + [(0, pad)])
    v = v.reshape(*v.shape[:-1], v.shape[-1] // per, per)
    out = np.zeros(v.shape[:-1], np.uint8)
    for j in range(per):
        out |= (v[..., j] << (bits * j)).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- recipes

DEFAULT = {"bits": 4, "block": 32, "sym": True, "method": "gptq", "damp": 0.01}
RECIPES = {
    # data-free and data-aware all-4-bit references
    "wq-rtn4-b32": {"default": {"method": "rtn"}},
    "wq-mse4-b32": {"default": {"method": "mse"}},
    "wq-gptq4-b32": {"default": {}},
}


def load_recipe(r: str) -> tuple[str, dict]:
    if r in RECIPES:
        return r, RECIPES[r]
    p = Path(r)
    for alt in (Path(__file__).resolve().parent / "wq_recipes" / f"{r}.json", WQ / "recipes" / f"{r}.json"):
        if not p.exists():
            p = alt
    d = json.loads(p.read_text())
    return d.get("name", p.stem), d


def cfg_for(node_name: str, rec: dict) -> dict | None:
    """The quantiser settings of one MatMul (None = stays fp32): DEFAULT, then the recipe's default
    ("fp32" keeps every MatMul fp32 unless a group or node entry says otherwise), then group entries
    (group key or node-name prefix), then exact node-name entries."""
    d = rec.get("default", {})
    c = None if d in ("fp32", None) else {**DEFAULT, **d}
    g = group_of(node_name)
    for sel, exact in ((rec.get("groups", {}), False), (rec.get("nodes", {}), True)):
        for key, ov in sel.items():
            if node_name == key if exact else (g == key or node_name.startswith(key)):
                c = None if ov in ("fp32", None) else {**(c or DEFAULT), **ov}
    return c


def quantise_all(m, rec, st=None, verbose=False):
    """{weight name: (node, cfg, codes, scales, zps, deq)} for the recipe."""
    from onnx import numpy_helper

    init = {t.name: t for t in m.graph.initializer}
    out = {}
    t0 = time.time()
    for n, wname in matmuls(m):
        c = cfg_for(n.name, rec)
        if c is None:
            continue
        W = numpy_helper.to_array(init[wname]).astype(np.float64)
        H = st.H(n.input[0]) if st is not None else None
        out[wname] = (n, c, *quantise(W, c, H))
    if verbose:
        print(f"quantised {len(out)} MatMuls in {time.time() - t0:.0f} s", flush=True)
    return out


STAGES = ("/encoder_embed/", "/encoder/0/", "/encoder/1/", "/encoder/2/", "/encoder/3/", "/encoder/4/",
          "/encoder/5/", "")


class _DictStats:
    def __init__(self, H):
        self._H = H

    def H(self, inp):
        return self._H[inp]


def quantise_sequential(m, rec, n=None, verbose=True):
    """Sequential GPTQ: the stages of STAGES in order; each stage's input second moments are collected
    on the calibration clips with every earlier stage already replaced by its dequantised weights, so
    later stages are fitted to the inputs they will see. Same output format as quantise_all."""
    import onnx

    mm = matmuls(m)
    stage = {nd.name: next(i for i, p in enumerate(STAGES) if nd.name.startswith(p)) for nd, _ in mm}
    m2 = onnx.ModelProto()
    m2.CopyFrom(m)
    ins = sorted({nd.input[0] for nd, _ in mm})
    have = {o.name for o in m2.graph.output}
    for t in ins:
        if t not in have:
            m2.graph.output.append(onnx.helper.make_tensor_value_info(t, onnx.TensorProto.FLOAT, None))
    mb = m2.SerializeToString()
    del m2
    z = np.load(SENS / "calib_feats.npz")
    keys = sorted(z.files)[:n] if n else sorted(z.files)
    Q = {}
    t0 = time.time()
    for si in range(len(STAGES)):
        nodes = [(nd, w) for nd, w in mm if stage[nd.name] == si and cfg_for(nd.name, rec) is not None]
        if not nodes:
            continue
        need = sorted({nd.input[0] for nd, _ in nodes})
        s = session(mb, overrides={w: v[-1] for w, v in Q.items()})
        H, C = {}, {}
        for k in keys:
            x = z[k].astype(np.float32)
            for name, a in zip(need, s.run(need, {"x": x[None], "x_lens": np.array([len(x)], np.int64)})):
                a = a.reshape(-1, a.shape[-1]).astype(np.float32)
                H[name] = H.get(name, 0) + (a.T @ a).astype(np.float64)
                C[name] = C.get(name, 0) + len(a)
        del s
        sub = {**rec, "nodes": dict(rec.get("nodes", {}))}
        for nd, _ in mm:
            if stage[nd.name] != si:
                sub["nodes"][nd.name] = "fp32"
        Q.update(quantise_all(m, sub, _DictStats({k: H[k] / C[k] for k in H})))
        if verbose:
            print(f"stage {STAGES[si] or 'rest'}: {len(nodes)} MatMuls, {time.time() - t0:.0f} s", flush=True)
    return Q


def write_model(m, Q):
    import onnx
    from onnx import helper, numpy_helper

    from build_candidates import strip_outputs, with_outputs

    m = with_outputs(m)
    g = m.graph
    new_nodes = []
    drop = set()
    for n in g.node:
        if n.op_type == "MatMul" and n.input[1] in Q:
            _, c, codes, scales, zps, _ = Q[n.input[1]]
            K, N = [d for d in next(t for t in g.initializer if t.name == n.input[1]).dims]
            base = n.input[1]
            B = _pack(codes, c["bits"])
            inits = [numpy_helper.from_array(B, base + f"_Q{c['bits']}"), numpy_helper.from_array(scales, base + "_scales")]
            ins = [n.input[0], inits[0].name, inits[1].name]
            if not c["sym"]:
                zp = zps if c["bits"] == 8 else _pack(zps, c["bits"])
                inits.append(numpy_helper.from_array(zp, base + "_zero_points"))
                ins.append(inits[-1].name)
            g.initializer.extend(inits)
            drop.add(base)
            new_nodes.append(helper.make_node("MatMulNBits", ins, list(n.output), name=n.name + f"_Q{c['bits']}",
                                              domain="com.microsoft", K=K, N=N, bits=c["bits"], block_size=c["block"]))
        else:
            new_nodes.append(n)
    keep = [t for t in g.initializer if t.name not in drop]
    del g.initializer[:]
    g.initializer.extend(keep)
    del g.node[:]
    g.node.extend(new_nodes)
    if not any(o.domain == "com.microsoft" for o in m.opset_import):
        m.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return strip_outputs(m)


def estimate_mb(m, rec) -> float:
    """File size estimate: quantised MatMul weights + everything else at its current size."""
    init = {t.name: t for t in m.graph.initializer}
    total = 0
    for n, w in matmuls(m):
        K, N = init[w].dims
        c = cfg_for(n.name, rec)
        if c is None:
            total += K * N * 4
            continue
        kb = (K + c["block"] - 1) // c["block"]
        total += N * kb * c["block"] * c["bits"] / 8 + N * kb * 4 + (0 if c["sym"] else N * kb * c["bits"] / 8)
    return total / 1e6


def build(r: str) -> dict:
    import onnx

    import onnxruntime as ort
    from build_candidates import KEEP, OUT, sha1

    name, rec = load_recipe(r)
    src = fp32_path()
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = onnx.load(str(src))
    st = Stats() if any(cfg_for(n.name, rec) and cfg_for(n.name, rec)["method"] in ("gptq", "mse")
                        for n, _ in matmuls(m)) else None
    Q = quantise_sequential(m, rec) if rec.get("sequential") else quantise_all(m, rec, st, verbose=True)
    m = write_model(m, Q)
    if rec.get("dedupe", True):
        m = dedupe_if_constants(m)
    if rec.get("other_fp16"):
        m = other_fp16(m, rec.get("other_fp16_min", 256))
    p = d / "model.onnx"
    onnx.save(m, str(p))
    mm = onnx.load(str(p), load_external_data=False)
    produced = {o for n in mm.graph.node for o in n.output}
    from collections import Counter

    info = {"name": name, "recipe": rec, "source": src.name, "source_sha1": sha1(src),
            "onnx": onnx.__version__, "onnxruntime": ort.__version__, "date": time.strftime("%Y-%m-%d %H:%M"),
            "stats": None if st is None else {k: st.meta[k] for k in ("clips", "source", "date")},
            "missing_kept_tensors": [n for n in KEEP if n not in produced], "bytes": p.stat().st_size,
            "sha1": sha1(p), "bits": dict(Counter(f"{c['bits']}b/{c['block']}" for (_, c, *_r) in Q.values())),
            "ops": dict(Counter(n.op_type for n in mm.graph.node if n.op_type in ("MatMul", "MatMulNBits", "Cast"))),
            "build_s": round(time.time() - t0, 1)}
    (d / "build.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("name", "bytes", "missing_kept_tensors", "bits", "ops", "build_s")}), flush=True)
    return info


def dedupe_if_constants(m):
    """The six encoder_pos If nodes each hold the same 1999 x 48 float32 table as a Constant in their
    then-branch (6 x 384 KB). Keep one copy as a main-graph initializer and let every branch read it
    through Identity (subgraphs may use outer-scope values). Lossless: the same bytes reach the same
    tensor names."""
    import hashlib

    from onnx import helper, numpy_helper

    seen = {}
    for n in m.graph.node:
        if n.op_type != "If":
            continue
        for a in n.attribute:
            if a.name != "then_branch" or len(a.g.node) != 1 or a.g.node[0].op_type != "Constant":
                continue
            c = a.g.node[0]
            t = next((x.t for x in c.attribute if x.name == "value"), None)
            if t is None or len(t.raw_data) < 4096:
                continue
            key = hashlib.sha1(t.raw_data).hexdigest() + str(list(t.dims)) + str(t.data_type)
            if key not in seen:
                arr = numpy_helper.to_array(t)
                seen[key] = f"shared_const_{len(seen)}"
                m.graph.initializer.append(numpy_helper.from_array(arr, seen[key]))
            out = c.output[0]
            del a.g.node[:]
            a.g.node.append(helper.make_node("Identity", [seen[key]], [out], name=out + "__shared"))
    return m


def other_fp16(m, min_size=256):
    """Every remaining float32 initializer with >= min_size values stored as float16 + Cast."""
    import onnx
    from onnx import numpy_helper

    g = m.graph
    new, casts = [], []
    for t in g.initializer:
        if t.data_type == onnx.TensorProto.FLOAT and int(np.prod(t.dims)) >= min_size:
            a = numpy_helper.to_array(t)
            h = numpy_helper.from_array(a.astype(np.float16), t.name + "__f16")
            new.append(h)
            casts.append(onnx.helper.make_node("Cast", [h.name], [t.name], to=onnx.TensorProto.FLOAT, name=t.name + "__cast"))
        else:
            new.append(t)
    del g.initializer[:]
    g.initializer.extend(new)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    return m


# ----------------------------------------------------------------------------- screening

def _sweep_feats(S, offset=0):
    """Sweep clips: every 5th parity clip from `offset` (offset 0 = sensitivity.py _load_feats(40))."""
    z = np.load(S.SENS / "parity_feats.npz")
    return [z[k] for k in sorted(z.files)[offset::5]]


def _other_feats(S, offsets=(0,)):
    """The parity clips NOT used by any sweep (sweep offsets `offsets`, every 5th clip each): layouts
    are chosen on the sweep clips, so they are checked on the others to avoid a winner's curse.
    n = -1: offsets (0,) -> 160 clips; n = -2: offsets (0, 1) -> 120 clips."""
    z = np.load(S.SENS / "parity_feats.npz")
    return [z[k] for i, k in enumerate(sorted(z.files)) if i % 5 not in offsets]


def screen(recipes, n: int, out: str | None) -> None:
    """Fake-quant: the fp32 graph with every quantised weight replaced by its dequantised value.
    n > 0: the first-n parity subset of sensitivity.py; n < 0: the 160 parity clips the sweeps did not use."""
    import onnx

    import sensitivity as S

    S.FP32 = fp32_path()
    X = _other_feats(S, tuple(range(-n))) if n < 0 else S._load_feats(n)
    R = S._ref(X)
    m = onnx.load(str(S.FP32))
    st = Stats()
    res = json.loads(Path(out).read_text()) if out and Path(out).exists() else {}
    for r in recipes:
        name, rec = load_recipe(r)
        t0 = time.time()
        Q = quantise_sequential(m, rec, verbose=False) if rec.get("sequential") else quantise_all(m, rec, st)
        ov = {w: v[-1] for w, v in Q.items()}
        if rec.get("other_fp16"):
            from onnx import numpy_helper

            for t in m.graph.initializer:
                if t.name not in ov and t.data_type == 1 and int(np.prod(t.dims)) >= rec.get("other_fp16_min", 256):
                    ov[t.name] = numpy_helper.to_array(t).astype(np.float16).astype(np.float32)
        sess = session(str(S.FP32), overrides=ov)
        v = S.compare(sess, X, R)
        v.update(est_mb=estimate_mb(m, rec), n_clips=len(X), s=round(time.time() - t0, 1), recipe=rec)
        res[name] = v
        print(f"{name:34s} ~{v['est_mb']:5.1f} MB  mean|dlogp| {v['mean_abs_dlogp']:.4f}  KL {v['mean_kl']:.2e}  "
              f"top {100 * v['top_token_changed_share']:.2f} %  max {v['max_abs_dlogp']:.2f}  ({v['s']:.0f} s)", flush=True)
        if out:
            Path(out).write_text(json.dumps(res, indent=1))
        del sess


SWEEP = {"g4a": {"method": "gptq", "sym": False, "bits": 4, "block": 32},
         "g4a64": {"method": "gptq", "sym": False, "bits": 4, "block": 64},
         "g4a128": {"method": "gptq", "sym": False, "bits": 4, "block": 128},
         "g4a16": {"method": "gptq", "sym": False, "bits": 4, "block": 16},
         "g2a": {"method": "gptq", "sym": False, "bits": 2, "block": 32},
         "r8": {"method": "rtn", "sym": True, "bits": 8, "block": 128},
         "g8": {"method": "gptq", "sym": True, "bits": 8, "block": 128}}


def sweep(labels, n: int, out: str, unit: str = "group", offset: int = 0) -> None:
    """Sensitivity with the better quantiser: one group (or one node) at a time quantised with each
    SWEEP config, everything else fp32, fake-quant on the first n parity clips."""
    import onnx

    import sensitivity as S

    S.FP32 = fp32_path()
    X = S._load_feats(n) if offset == 0 else _sweep_feats(S, offset)[:n]
    R = S._ref(X)
    m = onnx.load(str(S.FP32))
    st = Stats()
    init = {t.name: t for t in m.graph.initializer}
    units: dict = {}
    for nd, w in matmuls(m):
        units.setdefault(group_of(nd.name) if unit == "group" else nd.name, []).append((nd.name, w))
    res = json.loads(Path(out).read_text()) if Path(out).exists() else {"n_clips": len(X), "units": {}}
    for lab in labels:
        Q = quantise_all(m, {"default": SWEEP[lab]}, st)
        for u, nodes in sorted(units.items()):
            r = res["units"].setdefault(u, {"nodes": [x for x, _ in nodes],
                                            "fp32_bytes": sum(int(np.prod(init[w].dims)) * 4 for _, w in nodes)})
            if lab in r:
                continue
            sess = session(str(S.FP32), overrides={w: Q[w][-1] for _, w in nodes})
            v = S.compare(sess, X, R)
            r[lab] = {k: v[k] for k in ("mean_kl", "mean_abs_dlogp", "max_abs_dlogp", "top_token_changed_share")}
            print(f"{lab:6s} {u:40s} {r['fp32_bytes'] / 1e6:6.2f} MB  KL {v['mean_kl']:.2e}  top "
                  f"{100 * v['top_token_changed_share']:.2f} %", flush=True)
            Path(out).write_text(json.dumps(res, indent=1))
        del Q


OVERHEAD_MB = 4.3      # the rest of the file after dedupe_if_constants (graph, convolutions, biases); measured on r55


def _cfg_mb(K, N, c) -> float:
    kb = (K + c["block"] - 1) // c["block"]
    return (N * kb * c["block"] * c["bits"] / 8 + N * kb * 4 + (0 if c["sym"] else N * kb * c["bits"] / 8)) / 1e6


def plan(budget_mb: float, name: str, options=("g4a", "g4a16", "r8"), ref="g4a", extra=None, use_offsets=True) -> dict:
    """Mixed-precision layout from the node sweep (sweep_node.json, g4a per MatMul) and the group sweep
    (sweep_group.json, every SWEEP config per group): each MatMul's error under a config is its own
    g4a KL scaled by its group's KL ratio config / g4a (errors were found to add up across groups:
    sum of the 28 group KLs 3.1e-3 against 3.3e-3 for all groups together). Greedy multiple-choice
    knapsack: start with every MatMul at its smallest option, then take the upgrade with the largest KL saved per
    extra MB until the file estimate reaches budget_mb. Written to opt/wq/recipes/<name>.json."""
    import onnx

    m = onnx.load(str(fp32_path()), load_external_data=True)
    init = {t.name: t for t in m.graph.initializer}
    def merged(kind):
        # every sweep file of this kind (offset 0 = sweep_<kind>.json, offset k = sweep_<kind>_o<k>.json):
        # per unit and config, the mean of the KLs over the files that have it
        files = [WQ / f"sweep_{kind}.json"] + sorted(WQ.glob(f"sweep_{kind}_o*.json")) if use_offsets else \
            [WQ / f"sweep_{kind}.json"]
        out = {}
        for f in files:
            for u, r in json.loads(f.read_text())["units"].items():
                o = out.setdefault(u, {"fp32_bytes": r["fp32_bytes"], "_acc": {}})
                for lab, v in r.items():
                    if isinstance(v, dict) and "mean_kl" in v:
                        o["_acc"].setdefault(lab, []).append(v["mean_kl"])
        for o in out.values():
            for lab, xs in o.pop("_acc").items():
                o[lab] = {"mean_kl": float(np.mean(xs))}
        return out

    Gs, Ns = merged("group"), merged("node")
    items = []
    for nd, w in matmuls(m):
        K, N = init[w].dims
        g = Gs[group_of(nd.name)]
        kl_base = Ns[nd.name][ref]["mean_kl"] if nd.name in Ns else g[ref]["mean_kl"] * int(K * N * 4) / g["fp32_bytes"]
        opts = {}
        for o in options:
            ratio = g[o]["mean_kl"] / max(g[ref]["mean_kl"], 1e-12)
            opts[o] = (_cfg_mb(K, N, SWEEP[o]), max(kl_base, 0.0) * ratio)
        items.append((nd.name, opts))
    choice = {n: min(o, key=lambda k: o[k][0]) for n, o in items}
    extra = extra or {}
    size = OVERHEAD_MB - (2.65 if extra.get("other_fp16") else 0.0) + sum(o[choice[n]][0] for n, o in items)
    total_kl = sum(o[choice[n]][1] for n, o in items)
    while True:
        best = None
        for n, o in items:
            cur = o[choice[n]]
            for lab, (mb, kl) in o.items():
                dmb, dkl = mb - cur[0], cur[1] - kl
                if dmb <= 0 or dkl <= 0 or size + dmb > budget_mb:
                    continue
                if best is None or dkl / dmb > best[0]:
                    best = (dkl / dmb, n, lab, dmb, dkl)
        if best is None:
            break
        _, n, lab, dmb, dkl = best
        choice[n], size, total_kl = lab, size + dmb, total_kl - dkl
    rec = {"name": name, "rule": f"greedy KL-per-MB knapsack to {budget_mb} MB over {list(options)} (node sweep, "
                                 f"40 practice clips)", "predicted_kl": total_kl, "predicted_mb": size,
           "default": "fp32", "nodes": {n: SWEEP[c] for n, c in choice.items()}, **extra}
    from collections import Counter

    rec["counts"] = dict(Counter(choice.values()))
    (WQ / "recipes").mkdir(parents=True, exist_ok=True)
    (WQ / "recipes" / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(f"{name}: ~{size:.1f} MB predicted KL {total_kl:.2e} {rec['counts']}")
    return rec


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("stats", "build", "screen", "sweep", "plan"))
    ap.add_argument("--budget", type=float, default=50.0)
    ap.add_argument("--options", default="g4a,g4a16,r8")
    ap.add_argument("--extra", default="{}", help='recipe keys added by plan, e.g. {"sequential": true}')
    ap.add_argument("--unit", default="group", choices=("group", "node"))
    ap.add_argument("--offset", type=int, default=0, help="sweep clips: every 5th parity clip from this offset")
    ap.add_argument("recipes", nargs="*")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "stats":
        stats(a.n)
    elif a.cmd == "build":
        for r in a.recipes:
            build(r)
    elif a.cmd == "plan":
        plan(a.budget, a.recipes[0], tuple(a.options.split(",")), extra=json.loads(a.extra))
    elif a.cmd == "sweep":
        sweep(a.recipes or list(SWEEP), a.n or 40, a.out or str(WQ / (f"sweep_{a.unit}.json" if not a.offset else f"sweep_{a.unit}_o{a.offset}.json")), a.unit, a.offset)
    else:
        screen(a.recipes, a.n or 40, a.out)


if __name__ == "__main__":
    main()
