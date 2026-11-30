"""Fill the generated parts of site/index.html: the key figures and the charts.

    python scripts/graphics/make_site.py

The page is static HTML. Everything between `<!-- gen:NAME -->` and `<!-- /gen:NAME -->` is
rewritten here from the tables in results/SCOREBOARD.md, so the figures on the page cannot
drift from the published results.
"""
from __future__ import annotations

import html
import json
import re

from common import ROOT
from make_charts import detection, english, system_tally, systems, table, tally, zipa

PAGE = ROOT / "site/index.html"
esc = html.escape
NUMBER = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def stats() -> str:
    """The figures under the headline, read from the scoreboard and the timing run."""
    rows = tally()
    total, better, same = (sum(r[k] for r in rows) for k in (1, 2, 3))
    quiet = ROOT / "results/tables/learner_benchmark_cost/quiet/pronunciada-q4__t4.json"       # the benchmark page's own timing
    q = json.loads(quiet.read_text(encoding="utf-8"))
    ms = round(q["p50_s"] * 1000)
    size = round(next(w["mb"] for w in q["weight_files"] if w["file"].startswith("model")))
    st = system_tally()
    wins, losses = sum(r[2] for r in st), sum(r[4] for r in st)
    cells = [
        (f"{wins}–{losses}", "significant wins and losses against five other systems"),
        (f"{len(rows)}", "languages"),
        (f"{size}<small> MB</small>", "model"),
        (f"{ms}<small> ms</small>", "per sentence on a laptop CPU"),
    ]
    return '<div class="stats">' + "".join(f"<div><b>{n}</b><span>{label}</span></div>" for n, label in cells) + "</div>"


# ---- charts -------------------------------------------------------------------------------

def pairs(title: str, rows: list[dict], other: str, foot: str) -> str:
    """Two bars per metric: Pronunciada and one other system, on a 0 to 1 scale."""
    groups = []
    for r in rows:
        a, b = r["ours"][0], r["azure"][0]
        ns = "" if r["sig"] else '<sup>n.s.</sup>'
        groups.append(
            f'<div class="ch-g"><div class="ch-name">{r["label"]}<small>{r["what"]}</small></div><div class="ch-bars">'
            f'<div class="ch-row own"><span class="ch-track"><i style="width:{a * 100:.1f}%"></i></span><b>{a:.2f}{ns}</b></div>'
            f'<div class="ch-row"><span class="ch-track"><i style="width:{b * 100:.1f}%"></i></span><b>{b:.2f}</b></div>'
            f'</div></div>')
    if all(r["sig"] for r in rows):
        sig = f"All {NUMBER[len(rows)]} differences are statistically significant."
    else:
        sig = "Differences are statistically significant except where marked n.s."
    key = f'<span><i class="own"></i>Pronunciada</span><span><i></i>{other}</span>'
    return (f'<figure class="chart"><div class="ch-head"><figcaption>{title}</figcaption><div class="ch-key">{key}</div></div>'
            f'{"".join(groups)}<p class="ch-foot">{foot} {sig}</p></figure>')


def pick(rows: list[dict], label: str, name: str, what: str) -> dict:
    r = next(r for r in rows if r["label"] == label)
    return {**r, "label": name, "what": what}


def chart_azure() -> str:
    e, d = english(), detection()
    rows = [
        pick(e, "Phoneme", "English sounds", "agreement with expert scores"),
        pick(e, "Sentence accuracy", "English sentences", "agreement with expert scores"),
        pick(d, "English phonemes, L2-ARCTIC", "English mispronunciations", "finding the sounds experts marked"),
        pick(d, "Mandarin words, tone errors", "Mandarin tones", "finding the tones teachers marked"),
        pick(e, "Sentence prosody", "English intonation", "agreement with expert scores"),
    ]
    return pairs("Learner speech scored by experts", rows, "Azure",
                 "Higher is better. Agreement is the Pearson correlation with expert scores, and finding errors is the area under the ROC curve. "
                 "Test sets: speechocean762, L2-ARCTIC and OMPAL.")


def chart_zipa() -> str:
    z = zipa()
    rows = [
        pick(z, "English phonemes, expert scores (r)", "English sounds", "agreement with expert scores"),
        pick(z, "English sentences, expert scores (r)", "English sentences", "agreement with expert scores"),
        pick(z, "English errors, L2-ARCTIC (AUC)", "English mispronunciations", "finding the sounds experts marked"),
        pick(z, "Mandarin errors, tone (AUC)", "Mandarin tones", "finding the tones teachers marked"),
    ]
    return pairs("The same tests, against ZIPA alone", rows, "ZIPA alone",
                 "Higher is better. ZIPA alone is the unmodified model with the standard goodness-of-pronunciation score.")


def chart_systems() -> str:
    return pairs("Overall score on real learner speech", systems(), "The other system",
                 "Higher is better. The score is how often a system puts two learner recordings in the same order as human judges. It is averaged over the "
                 "languages both systems cover and computed on the same recordings. A score of 0.5 is chance.")


def chart_headtohead() -> str:
    rows = system_tally()
    top = max(r[1] for r in rows)
    out = []
    for label, n, ahead, same, behind in rows:
        seg = "".join(f'<i class="{cls}" style="width:{count / top * 100:.2f}%">{count}</i>'
                      for count, cls in ((ahead, "own"), (same, "same"), (behind, "behind")) if count)
        out.append(f'<div class="tl-row"><span class="tl-name">{label}</span><span class="tl-bar">{seg}</span><span class="tl-n">of {n}</span></div>')
    total = [sum(r[k] for r in rows) for k in (1, 2, 3, 4)]
    key = ('<span><i class="own"></i>Pronunciada significantly better</span><span><i class="same"></i>No significant difference</span>'
           '<span><i class="behind"></i>Other system significantly better</span>')
    return (f'<figure class="chart"><div class="ch-head stack"><figcaption>Every comparison, by system</figcaption><div class="ch-key">{key}</div></div>'
            f'<div class="tl sys">{"".join(out)}</div><p class="ch-foot">Of {total[0]} comparisons on recordings of real learners, Pronunciada is significantly '
            f'better in {total[1]} and significantly worse in {total[3]}. The other {total[2]} show no significant difference. Significance is from paired tests at p &lt; 0.05.</p></figure>')


def chart_tally() -> str:
    rows = tally()
    top = max(r[1] for r in rows)
    out = []
    for label, n, ahead, same, behind in rows:
        seg = "".join(f'<i class="{cls}" style="width:{count / top * 100:.2f}%">{count}</i>'
                      for count, cls in ((ahead, "own"), (same, "same"), (behind, "behind")) if count)
        out.append(f'<div class="tl-row"><span class="tl-name">{label}</span><span class="tl-bar">{seg}</span><span class="tl-n">of {n}</span></div>')
    total = [sum(r[k] for r in rows) for k in (1, 2, 3, 4)]
    key = ('<span><i class="own"></i>Pronunciada significantly better</span><span><i class="same"></i>No significant difference</span>'
           '<span><i class="behind"></i>Azure significantly better</span>')
    return (f'<figure class="chart"><div class="ch-head stack"><figcaption>Comparisons with Azure, by language</figcaption><div class="ch-key">{key}</div></div>'
            f'<div class="tl">{"".join(out)}</div><p class="ch-foot">{total[0]} comparisons on held-out public test sets. '
            'Significance is from paired tests at p &lt; 0.05.</p></figure>')


def speed() -> tuple[float, float, float]:
    """English row of the long-clip table: (Pronunciada seconds, Azure seconds, clip length in seconds)."""
    row = next(r for r in table("Longer clips next to Azure") if r[0] == "en")
    ours = re.match(r"(\d+) ms \((\d+\.\d+) s\)", row[1])
    azure = re.match(r"(\d+\.\d+) s", row[2])
    return int(ours.group(1)) / 1000, float(azure.group(1)), float(ours.group(2))


def chart_speed() -> str:
    ours, azure, clip = speed()
    top = max(ours, azure)
    row = lambda cls, who, sub, v: (f'<div class="sp-row {cls}"><span class="sp-who">{who}<small>{sub}</small></span>'
                                    f'<span class="ch-track"><i style="width:{v / top * 100:.1f}%"></i></span><b>{v:.2f} s</b></div>')
    return (f'<figure class="chart"><div class="ch-head"><figcaption>Time to score a {clip:.0f}-second recording</figcaption></div>'
            f'{row("own", "Pronunciada", "on the laptop, one CPU thread", ours)}{row("", "Azure", "request to the cloud and back", azure)}'
            f'<p class="ch-foot">Lower is better. The figures are medians over English recordings of about {clip:.0f} seconds from the FLEURS test set. The two systems '
            'were timed on different recordings of similar length. The Azure time covers the whole request from the same laptop and includes the upload.</p></figure>')


def figure_word() -> str:
    """One word of the learner recording, sound by sound: expected, recognized instead, probability."""
    word = next(w for w in json.loads((ROOT / "site/samples/en-learner-1.json").read_text(encoding="utf-8"))["result"]["words"] if w["prob"] < 0.5)
    phones = word["phones"]
    def heard(p):
        if p["heard"] is None:
            return '<span class="h">–</span>'
        return f'<span class="h sub">{esc(p["heard"]) or "nothing"}</span>'
    rows = ['<span class="l">Expected sound</span>' + "".join(f'<span class="s">{esc(p["ipa"])}</span>' for p in phones),
            '<span class="l">Recognized instead</span>' + "".join(heard(p) for p in phones),
            '<span class="l">Probability a rater accepts it</span>' + "".join(
                f'<span><span class="n{" low" if p["prob"] < 0.5 else ""}">{p["prob"]:.2f}</span></span>' for p in phones)]
    return (f'<figure class="chart wf"><div class="ch-head"><figcaption>How one word is scored</figcaption>'
            f'<div class="ch-key">“{esc(word["text"])}”, said without its “l”</div></div>'
            f'<div class="wf-grid">{"".join(rows)}</div>'
            f'<p class="ch-foot">The speech model heard no “l” and a different vowel, so those two sounds score low and the word as a whole '
            f'gets {word["prob"]:.2f}.</p></figure>')


CARD_CSS = """
*{box-sizing:border-box;margin:0}
body{margin:0;font-family:'Geist',sans-serif;color:#fff;-webkit-font-smoothing:antialiased}
.card{position:relative;width:920px;background:linear-gradient(rgba(4,6,10,.40),rgba(4,6,10,.40)),#06080c url(GRADIENT) center/cover}
.stats{display:grid;grid-template-columns:1.25fr .8fr 1fr 1.15fr;gap:0 36px;padding:40px 44px 38px}
.stats b{display:block;font-weight:300;font-size:58px;line-height:1;letter-spacing:-.04em;white-space:nowrap;font-variant-numeric:tabular-nums}
.stats b small{font-size:25px;letter-spacing:-.02em;color:rgba(255,255,255,.72);margin-left:5px}
.stats span{display:block;margin-top:14px;font-size:14.5px;line-height:20px;color:rgba(255,255,255,.78)}
"""
# the pipeline card: one line with names, no boxes and no pictures
PIPE_CSS = (".pl{position:absolute;left:40px;top:36px;display:flex;align-items:center;gap:14px;font:300 19px 'Geist',sans-serif;color:rgba(255,255,255,.6);letter-spacing:-.01em}"
            ".pl svg{height:15px;display:block}.lb{font:300 21px 'Geist',sans-serif;letter-spacing:-.02em}"
            ".fz{font:400 11px 'Geist Mono',monospace;fill:rgba(255,255,255,.55);letter-spacing:.08em}.lg{font:400 12.5px 'Inter',sans-serif;fill:rgba(255,255,255,.7)}")


def figure_pipeline() -> str:
    """The signal path as one line. A filled dot is a part Pronunciada adds; an open dot is something it is given."""
    from make_logo import wordmark

    W, H = 920, 400
    y, yt, yb = 214, 128, 300
    X = dict(audio=70, zipa=196, adapter=322, lattice=520, calib=694, scores=850)
    own, given = "#fff", "rgba(255,255,255,.62)"
    line = "stroke='rgba(255,255,255,.5)' stroke-width='1.2' fill='none'"
    s = [f"<path d='M{X['audio']} {y} H{X['scores']}' {line}/>",
         f"<path d='M{X['zipa']} {y} V{yt + 14} Q{X['zipa']} {yt} {X['zipa'] + 14} {yt} H{X['calib'] - 14} Q{X['calib']} {yt} {X['calib']} {yt + 14} V{y}' {line}/>",
         f"<path d='M{X['audio']} {yb} H{X['lattice'] - 14} Q{X['lattice']} {yb} {X['lattice']} {yb - 14} V{y}' {line}/>"]

    def dot(x, yy, mine):
        return (f"<circle cx='{x}' cy='{yy}' r='5.5' fill='#fff'/>" if mine else
                f"<circle cx='{x}' cy='{yy}' r='5.5' fill='#0a1440' stroke='rgba(255,255,255,.8)' stroke-width='1.3'/>")

    def label(x, yy, text, mine, anchor="middle"):
        return f"<text x='{x}' y='{yy}' text-anchor='{anchor}' class='lb' fill='{own if mine else given}'>{text}</text>"

    for key, name, mine in (("audio", "Audio", 0), ("zipa", "ZIPA", 0), ("adapter", "Adapter", 1), ("lattice", "Lattice scoring", 1),
                            ("calib", "Calibration", 1), ("scores", "Scores", 0)):
        s.append(dot(X[key], y, mine))
        if key == "lattice":            # the line from the lexicon comes up into this dot: the name sits to its left
            s.append(label(X[key] - 14, y + 34, name, mine, "end"))
        else:
            s.append(label(X[key], y + 34, name, mine, "start" if key == "audio" else "end" if key == "scores" else "middle"))
    mid = (X["zipa"] + X["calib"]) // 2
    s += [dot(mid, yt, 1), label(mid, yt - 16, "Prosody heads", 1), dot(X["audio"], yb, 0), label(X["audio"], yb + 34, "Text", 0, "start"),
          dot(X["adapter"], yb, 1), label(X["adapter"], yb + 34, "Lexicon", 1),
          f"<text x='{X['zipa']}' y='{y + 54}' text-anchor='middle' class='fz'>frozen</text>",
          f"<circle cx='{W - 300}' cy='{H - 34}' r='4.5' fill='#fff'/><text x='{W - 288}' y='{H - 30}' class='lg'>added by Pronunciada</text>",
          f"<circle cx='{W - 132}' cy='{H - 34}' r='4.5' fill='none' stroke='rgba(255,255,255,.8)' stroke-width='1.2'/>"
          f"<text x='{W - 120}' y='{H - 30}' class='lg'>as given</text>"]
    return (f'<div class="card" style="height:{H}px"><div class="pl">{wordmark("#ffffff")}<span>How it works</span></div>'
            f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" style="position:absolute;inset:0">{"".join(s)}</svg></div>')


IPHONE_TIMES_REAL_TIME = 22     # measured 29 November 2026: an 11.2 s recording scored in 510 ms in Chrome on an iPhone, 4 threads (the browser page of cpp/wasm)
COST = ROOT / "results/tables/learner_benchmark_cost"


def figure_runs() -> str:
    """Where it runs, in the key-figures strip's own form."""
    quiet = json.loads((COST / "quiet/pronunciada-q4__t4.json").read_text(encoding="utf-8"))
    cells = [(f"{round(quiet['p50_s'] * 1000)}<small>ms</small>", "per sentence on a laptop CPU"),
             (f"{IPHONE_TIMES_REAL_TIME}<small>×</small>", "faster than real time on an iPhone, in the browser"),
             ("0<small>bytes</small>", "of audio leave the device")]
    return ('<div class="card stats" style="grid-template-columns:1fr 1.15fr 1fr">'
            + "".join(f"<div><b>{n}</b><span>{label}</span></div>" for n, label in cells) + "</div>")


def hero_wave() -> str:
    """The opener: the learner recording as a waveform cut at its word boundaries, each word with its probability.
    Real output (site/samples/en-learner-1). Two sizes are drawn, for wide and for narrow screens; the page's script
    plays the recording and moves the clip rectangle of each."""
    import numpy as np
    import soundfile as sf

    sample = ROOT / "site/samples/en-learner-1"
    words = json.loads(sample.with_suffix(".json").read_text(encoding="utf-8"))["result"]["words"]
    audio, sr = sf.read(str(sample.with_suffix(".mp3")), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    t0, t1 = words[0]["start"] - 0.10, words[-1]["end"] + 0.10

    def svg(width: int, height: int, fw: float, fp: float, bar: float, gap: float, cls: str) -> str:
        n = int(width // (bar + gap))
        edges = np.linspace(t0, t1, n + 1)
        level = np.array([np.abs(mono[int(a * sr):max(int(b * sr), int(a * sr) + 1)]).max() for a, b in zip(edges, edges[1:])])
        level = (level / level.max()) ** 0.7
        px = lambda t: (t - t0) / (t1 - t0) * n * (bar + gap)
        top, bot = fw + 22, fp + 20
        H = top + height + bot
        bounds = [px(t0)] + [px((a["end"] + b["start"]) / 2) for a, b in zip(words, words[1:])] + [px(t1)]
        centre = [(x0 + x1) / 2 for x0, x1 in zip(bounds, bounds[1:])]
        gapmin = fp * 3.3
        num = list(centre)
        for i in range(1, len(num)):
            num[i] = max(num[i], num[i - 1] + gapmin)
        for i in range(len(num) - 2, -1, -1):
            if words[i + 1]["prob"] < 0.5 <= words[i]["prob"]:
                num[i] = min(num[i], bounds[i + 1] - fp * 1.4 - 6)
            num[i] = min(num[i], num[i + 1] - gapmin)
        o = [f'<svg class="{cls}" viewBox="0 0 {width} {H:.0f}" role="img" aria-label="The waveform of a learner saying: It was a beautiful day for a float. '
             f'Each word has the probability that a rater accepts it; float gets {words[-1]["prob"]:.2f}.">']
        for w, x0, x1 in zip(words, bounds, bounds[1:]):
            if w["prob"] < 0.5:
                o.append(f'<rect x="{x0 + 2:.1f}" y="0" width="{x1 - x0 - 4:.1f}" height="{H:.0f}" rx="8" fill="rgba(4,6,10,.62)"/>')
        for w, cx, nx in zip(words, centre, num):
            low = w["prob"] < 0.5
            o.append(f'<text x="{cx:.1f}" y="{fw + 2:.1f}" text-anchor="middle" font-size="{fw}" class="hw-w" data-s="{w["start"]:.2f}" data-e="{w["end"]:.2f}">{w["text"]}</text>')
            o.append(f'<text x="{nx:.1f}" y="{top + height + fp + 10:.1f}" text-anchor="middle" font-size="{fp}" class="hw-p{" low" if low else ""}">{w["prob"]:.2f}</text>')
        for x in bounds[1:-1]:
            o.append(f'<line x1="{x:.1f}" y1="{top - 2:.1f}" x2="{x:.1f}" y2="{top + height + 2:.1f}" stroke="rgba(255,255,255,.2)" stroke-width="1"/>')
        mid = top + height / 2
        bars = "".join(f'<rect x="{i * (bar + gap):.1f}" y="{mid - max(2.0, v * (height - 8)) / 2:.1f}" width="{bar}" height="{max(2.0, v * (height - 8)):.1f}" rx="{bar / 2}"/>'
                       for i, v in enumerate(level))
        cid = f"hw-{cls}"
        o.append(f'<g fill="#fff" opacity=".34">{bars}</g><clipPath id="{cid}"><rect class="hw-clip" x="0" y="0" width="{width}" height="{H:.0f}" data-w="{width}"/></clipPath>'
                 f'<g fill="#fff" clip-path="url(#{cid})">{bars}</g></svg>')
        return "".join(o)

    play = ('<button class="pill light hw-play" type="button"><svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true"><path d="M2.5 1.2v9.6L10.6 6z"/></svg>'
            '<span>Hear the recording</span></button>')
    return (f'<div class="hero-card" data-src="samples/en-learner-1.mp3" data-t0="{t0:.3f}" data-t1="{t1:.3f}">'
            f'{svg(900, 170, 21, 14, 3, 3, "wide")}{svg(430, 110, 14, 10.5, 2, 2, "narrow")}'
            f'<div class="hw-foot">{play}<p>A learner from the speechocean762 test set. The number under each word is the probability that a human rater accepts it. <a href="samples/">Eight more recordings</a></p></div></div>')


def runs() -> str:
    """Where it runs: three figures as page text on the gradient. The time per sentence is in the key figures and in the chart below."""
    quiet = json.loads((COST / "quiet/pronunciada-q4__t4.json").read_text(encoding="utf-8"))
    cells = [(f"{quiet['peak_rss_mb'] / 1000:.2f}<small> GB</small>", "of memory while it scores"),
             (f"{IPHONE_TIMES_REAL_TIME}<small> ×</small>", "faster than real time on an iPhone, in the browser"),
             ("0<small> bytes</small>", "of audio leave the device")]
    return '<div class="runs">' + "".join(f"<div><b>{n}</b><span>{label}</span></div>" for n, label in cells) + "</div>"


def chart_cost() -> str:
    """What each open system needs to run: size on disk, memory, time per sentence (bench.ondevice, 4 threads)."""
    files = [("Pronunciada", "quiet/pronunciada-q4__t4.json"), ("OpenPronounce distilled", "quiet/openpronounce-student__t4.json"),
             ("OpenPronounce", "rerun/openpronounce-default__t4.json")]
    rows = []
    for name, f in files:
        j = json.loads((COST / f).read_text(encoding="utf-8"))
        rows.append((name, j["weights_mb"], j["peak_rss_mb"], j["p50_s"] * 1000))
    cols = (("Size on disk", 1, lambda v: f"{v:,.0f} MB"), ("Memory", 2, lambda v: f"{v / 1000:.2f} GB"), ("Time per sentence", 3, lambda v: f"{v:,.0f} ms"))
    out = ['<div class="cost-h"><span></span>' + "".join(f"<span>{c[0]}</span>" for c in cols) + "</div>"]
    for r in rows:
        own = " own" if r[0] == "Pronunciada" else ""
        cells = "".join(f'<span class="cost-c"><span class="ch-track"><i style="width:{max(3.0, r[k] / max(x[k] for x in rows) * 100):.1f}%"></i></span><b>{fmt(r[k])}</b></span>'
                        for _, k, fmt in cols)
        out.append(f'<div class="cost-r{own}"><span class="cost-n">{r[0]}</span>{cells}</div>')
    return ('<figure class="chart cost"><div class="ch-head"><figcaption>What each open system needs to run</figcaption></div>' + "".join(out)
            + '<p class="ch-foot">Lower is better. Measured on the first 200 speechocean762 test sentences (3.4 seconds on average) on an Apple M3 Pro with four CPU threads. '
            'Size on disk is everything the system loads. Cloud services are not shown.</p></figure>')


def figure_stats() -> str:
    """The key figures as one strip."""
    rows = tally()
    st = system_tally()
    ahead, behind = sum(r[2] for r in st), sum(r[4] for r in st)
    quiet = json.loads((ROOT / "results/tables/learner_benchmark_cost/quiet/pronunciada-q4__t4.json").read_text(encoding="utf-8"))
    size = round(next(w["mb"] for w in quiet["weight_files"] if w["file"].startswith("model")))
    cells = [(f"{ahead}–{behind}", "significant wins and losses against five other systems"), (f"{len(rows)}", "languages"),
             (f"{size}<small>MB</small>", "model"), (f"{round(quiet['p50_s'] * 1000)}<small>ms</small>", "per sentence on a laptop CPU")]
    return '<div class="card stats">' + "".join(f"<div><b>{n}</b><span>{label}</span></div>" for n, label in cells) + "</div>"


def readme_images() -> None:
    """Dark renders of the worked example and the languages card for the README, using the page's own styles."""
    from common import INK, font_css, height_of, render
    page = PAGE.read_text(encoding="utf-8")
    css = re.search(r"<style>(.*?)</style>", page, re.S).group(1)
    dark = (":root{--text:#fff;--soft:rgba(255,255,255,.62);--faint:rgba(255,255,255,.5);--rule:rgba(255,255,255,.14);"
            f"--page:{INK};--card:{INK};--pale:#34343a;--accent:linear-gradient(90deg,#7db8ff,#5eead4)}}"
            f"body{{background:{INK}}}.chart{{box-shadow:none;margin:0;border-radius:0;padding:36px 40px 30px}}.langs{{margin:0;border-radius:0}}")
    head = f"<!doctype html><html><head><meta charset='utf-8'><style>{font_css()}{css}{dark}</style></head><body>"
    gradient = (ROOT / "site/assets/gradient.jpg").as_uri()
    card = f"<!doctype html><html><head><meta charset='utf-8'><style>{font_css()}{CARD_CSS.replace('GRADIENT', gradient)}</style></head><body>"
    render(card + figure_stats() + "</body></html>", ROOT / "docs/assets/key-figures-119.jpg", 920, 196)
    render(card + figure_runs() + "</body></html>", ROOT / "docs/assets/runs.jpg", 920, 196)
    pipe = card.replace("</style>", PIPE_CSS + "</style>") + figure_pipeline() + "</body></html>"
    render(pipe, ROOT / "docs/assets/pipeline-line.jpg", 920, 400)
    langs = re.search(r'<div class="langs">.*?</div>', page, re.S).group(0)
    card_html = head.replace("url(assets/gradient.jpg)", f"url('{(ROOT / 'site/assets/gradient.jpg').as_uri()}')") + langs + "</body></html>"
    render(card_html, ROOT / "docs/assets/languages.jpg", 920, height_of(card_html, 920))


BLOCKS = {"stats": stats, "hero-wave": hero_wave, "chart-systems": chart_systems, "chart-headtohead": chart_headtohead, "chart-tally": chart_tally, "runs": runs, "chart-cost": chart_cost, "chart-speed": chart_speed}


if __name__ == "__main__":
    page = PAGE.read_text(encoding="utf-8")
    for name, make in BLOCKS.items():
        pattern = re.compile(rf"(<!-- gen:{name} -->).*?(<!-- /gen:{name} -->)", re.S)
        assert pattern.search(page), f"marker gen:{name} is missing from site/index.html"
        block = make()
        page = pattern.sub(lambda m: f"{m.group(1)}\n{block}\n{m.group(2)}", page)
    PAGE.write_text(page, encoding="utf-8")
    space = ROOT / "huggingface/space_static/index.html"          # the Hugging Face Space page repeats the key figures
    text = space.read_text(encoding="utf-8")
    space.write_text(re.sub(r"(<!-- gen:stats -->).*?(<!-- /gen:stats -->)", lambda m: f"{m.group(1)}\n{stats()}\n{m.group(2)}", text, flags=re.S),
                     encoding="utf-8")
    readme_images()
    print(f"filled {len(BLOCKS)} blocks in site/index.html and the figures in huggingface/space_static/index.html; wrote docs/assets/key-figures-119.jpg, runs.jpg, pipeline-line.jpg and languages.jpg")
