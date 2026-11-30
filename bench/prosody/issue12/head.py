"""Isolated-syllable tone head: features, speaker-grouped CV on TRAIN, frozen test (prereg2.md).
usage: python -I head.py REPO cv|test [--model lr|gb] [--C 1.0]"""
import sys, glob, pickle, json, collections
repo = sys.argv[1]; mode = sys.argv[2]
sys.path.insert(0, repo)
import numpy as np
from pronunciada import prosody as PR
META = json.load(open(PR.DATA / f"{PR.TONE_MODEL}.json"))
args = sys.argv[3:]
opt = {args[i].lstrip("-"): args[i + 1] for i in range(0, len(args) - 1, 2)}
MODEL = opt.get("model", "lr"); C = float(opt.get("C", 1.0))

def runs(v, gap=3):
    idx = np.flatnonzero(v)
    if not len(idx): return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p > gap + 1: out.append((s, p + 1)); s = i
        p = i
    out.append((s, p + 1)); return out

def contour(d):
    f0, v = d["f0"], d["voiced"] & (d["f0"] > 0)
    lo = d["seg"][0]; ws, we = d["win"][0] - lo, d["win"][1] - lo
    rs = [r for r in runs(v) if r[1] > ws - 5 and r[0] < we + 5]
    if not rs: return None
    a, b = rs[0][0], rs[-1][1]
    st = 12 * np.log2(np.maximum(f0[a:b], 1.0) / 100.0); vv = v[a:b]
    if vv.sum() < 5: return None
    st = np.interp(np.arange(b - a), np.flatnonzero(vv), st[vv])
    # octave repair against a running median
    pad = np.pad(st, 7, mode="edge"); med = np.array([np.median(pad[i:i + 15]) for i in range(len(st))])
    st = np.where(st - med > 9, st - 12, np.where(med - st > 9, st + 12, st))
    pad = np.pad(st, 2, mode="edge"); st = np.array([np.median(pad[i:i + 5]) for i in range(len(st))])
    return st, vv, d["voicing"][a:b]

def feats(d):
    P = np.log(np.clip(d["P_off"], 1e-4, 1)).reshape(-1)
    Q = np.log(np.clip(d["P_off"].max(0), 1e-4, 1))
    c = contour(d)
    if c is None:
        return np.concatenate([P, Q, np.zeros(31), [1.0]])
    st, vv, vp = c
    x = st - st.mean(); n = len(x); t = np.linspace(0, 1, n)
    pts = np.interp(np.linspace(0, n - 1, 12), np.arange(n), x)
    third = max(2, n // 3)
    sl = lambda y: np.polyfit(np.arange(len(y)) * 0.01, y, 1)[0] if len(y) >= 2 else 0.0
    im = int(np.argmin(x))
    extra = [x.max() - x.min(), im / n, np.argmax(x) / n, x[:third].mean() - x.min(), x[-third:].mean() - x.min(),
             sl(x[:third]) / 50, sl(x[third:2 * third]) / 50, sl(x[-third:]) / 50, np.log(n), vv.mean(), vp.mean(),
             pts[-1] - pts[0], (x[im:].max() - x[im]) if im < n - 1 else 0.0, (x[:im + 1].max() - x[im])]
    return np.concatenate([P, Q, pts, np.diff(pts)[:5], extra, [0.0]])

def load():
    items = []
    for p in sorted(glob.glob("cap/all_*.pkl")): items += pickle.load(open(p, "rb"))
    out = []
    for d in items:
        if "P_off" not in d or len(d["P_off"]) == 0: continue
        r = d["rec"]; t = r["tone"]
        if d["exp"] != t: continue                      # isolated reading differs from the label
        sp = r["split"]
        grp = "TRAIN" if sp in ("dev", "a3train") else {"test": "T1", "a3test": "T2", "issue": "T3"}.get(sp)
        out.append(dict(d=d, y=t, grp=grp, spk=r["engine"] + ":" + str(r["voice"]), ch=r["text"], x=feats(d)))
    return out

def current_tp(d, t):
    """shipped (register path) tone_prob if tone t were expected."""
    q = min(1.0, float(d["P_off"].max(0)[t - 1]))
    return float(PR._platt(q, META["platt"]))

def fit(rows):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if MODEL == "lr":
        from sklearn.linear_model import LogisticRegression
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(max_iter=int(opt.get("iters", 200)), learning_rate=float(opt.get("lr", 0.05)),
                                           max_leaf_nodes=int(opt.get("leaves", 15)), l2_regularization=1.0)
    X = np.array([r["x"] for r in rows]); y = np.array([r["y"] for r in rows])
    w = np.array([1.0 / cnt for cnt in [collections.Counter(y)[k] for k in y]]) * len(y) / 4   # balance tones
    if MODEL == "lr": m.fit(X, y, logisticregression__sample_weight=w)
    else: m.fit(X, y, sample_weight=w)
    return m

B = float(opt.get("b", 0.0))
def shift(P, b):
    P = np.clip(P, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(np.log(P / (1 - P)) + b)))

def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    r = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="stable")) + 1.0
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def evaluate(rows, P):
    """P: [n, 4] head probabilities (or None for current)."""
    tp, wr, byt = [], [], collections.defaultdict(list)
    for i, r in enumerate(rows):
        t = r["y"]
        if P is None:
            a = current_tp(r["d"], t); w = [current_tp(r["d"], u) for u in (1, 2, 3, 4) if u != t]
        else:
            a = float(P[i, t - 1]); w = [float(P[i, u - 1]) for u in (1, 2, 3, 4) if u != t]
        tp.append(a); wr += w; byt[t].append(a)
    tp = np.array(tp)
    return dict(n=len(tp), FA=float((tp < 0.5).mean()), WA=float((np.array(wr) >= 0.5).mean()), AUC=float(auc(tp, wr)), mean=float(tp.mean()),
                FA_t={t: round(float((np.array(v) < 0.5).mean()), 3) for t, v in sorted(byt.items())})

def fmt(e):
    return f"n={e['n']:5d} FA={e['FA']:.3f} WA={e['WA']:.3f} AUC={e['AUC']:.3f} mean={e['mean']:.3f} FA by tone={e['FA_t']}"

rows = load()
train = [r for r in rows if r["grp"] == "TRAIN"]
print("rows", collections.Counter(r["grp"] for r in rows), "| train tones", collections.Counter(r["y"] for r in train))
if mode == "cv":
    spk = sorted({r["spk"] for r in train}); rng = np.random.default_rng(7); fold = {s: int(rng.integers(5)) for s in spk}
    P = np.zeros((len(train), 4))
    for f in range(5):
        tr = [r for r in train if fold[r["spk"]] != f]; te_i = [i for i, r in enumerate(train) if fold[r["spk"]] == f]
        m = fit(tr); P[te_i] = m.predict_proba(np.array([train[i]["x"] for i in te_i]))
    cur = evaluate(train, None)["WA"]
    lo, hi = -6.0, 6.0
    for _ in range(40):
        b = (lo + hi) / 2
        if evaluate(train, shift(P, b))["WA"] > cur: hi = b
        else: lo = b
    print(f"calibration: current wrong-acceptance on TRAIN {cur:.3f} -> b = {b:.3f}")
    P = shift(P, b)
    for src in ("cv", "aishell3"):
        idx = [i for i, r in enumerate(train) if r["d"]["rec"]["engine"] == src]
        sub = [train[i] for i in idx]
        print(f"CV-in-TRAIN {src:9s} current", fmt(evaluate(sub, None)))
        print(f"CV-in-TRAIN {src:9s} head   ", fmt(evaluate(sub, P[idx])))
else:
    m = fit(train)
    pickle.dump(m, open(f"cap/head_{MODEL}.pkl", "wb"))
    for g in ("T1", "T2", "T3"):
        te = [r for r in rows if r["grp"] == g]
        Ph = shift(m.predict_proba(np.array([r["x"] for r in te])), B)
        print(g, "current", fmt(evaluate(te, None))); print(g, "head   ", fmt(evaluate(te, Ph)))
        if g == "T3":
            for r, p in zip(te, Ph): print("   ", r["d"]["rec"]["voice"], r["y"], "current %.3f head %.3f" % (current_tp(r["d"], r["y"]), p[r["y"] - 1]))
    for ch in ("五", "九", "否"):
        m2 = fit([r for r in train if r["ch"] != ch])
        te = [r for r in rows if r["grp"] == "T1" and r["ch"] == ch]
        print("T4", ch, "current", fmt(evaluate(te, None)), "| head", fmt(evaluate(te, shift(m2.predict_proba(np.array([r["x"] for r in te])), B))))
