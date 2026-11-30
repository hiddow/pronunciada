"""Write the Samples and Docs pages of the site, and the shared top bar and footer of the home page.

    python scripts/graphics/make_pages.py

site/samples/index.html shows the nine recordings in site/samples/ with exactly what Pronunciada
returned for each (the .json beside every .mp3), next to what the corpus experts marked.
site/docs/index.html is the getting-started page; its two tables are read from README.md, so the
page cannot drift from it.
"""
from __future__ import annotations

import html
import json
import re

from common import ROOT
from site_shell import DEMO, GITHUB, fill_home, shell

SAMPLES = ROOT / "site/samples"
esc = html.escape
LANG = {"en": "English", "zh": "Mandarin", "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese", "ko": "Korean"}
LEARNERS = ("en-learner-1", "en-learner-2", "zh-learner-1")
CLEAN = ("es-native", "fr-native", "de-native", "ja-native", "ko-native", "en-clean")
CORPUS = {"speechocean762": "https://www.openslr.org/101/", "FLEURS": "https://huggingface.co/datasets/google/fleurs",
          "OMPAL": f"{GITHUB}/blob/main/site/samples/ATTRIBUTION.md"}


def load(name: str) -> dict:
    return json.loads((SAMPLES / f"{name}.json").read_text(encoding="utf-8"))


def num(v: float) -> str:
    return f"{v:.2f}"


def wave(name: str, t0: float, t1: float, n: int = 150, height: int = 96) -> str:
    """The recording between t0 and t1 as bars: once pale, once solid behind a clip rectangle that the page's script moves."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(SAMPLES / f"{name}.mp3"), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    edges = np.linspace(t0, t1, n + 1)
    level = np.array([np.abs(mono[int(a * sr):max(int(b * sr), int(a * sr) + 1)]).max() if int(a * sr) < len(mono) else 0.0
                      for a, b in zip(edges, edges[1:])])
    level = (level / max(level.max(), 1e-6)) ** 0.7
    width = n * 6
    bars = "".join(f'<rect x="{i * 6}" y="{(height - max(3.0, v * height)) / 2:.1f}" width="3" height="{max(3.0, v * height):.1f}" rx="1.5"/>'
                   for i, v in enumerate(level))
    cid = f"clip-{name}"
    return (f'<svg class="s-wave" viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">'
            f'<g class="base">{bars}</g><clipPath id="{cid}"><rect class="s-clip" x="0" y="0" width="0" height="{height}" data-w="{width}"/></clipPath>'
            f'<g class="done" clip-path="url(#{cid})">{bars}</g></svg>')


def units(result: dict) -> list[tuple[str, float, float, float]]:
    """What is shown under the waveform: (text, probability, start, end). Mandarin shows its characters."""
    if result["lang"] == "zh":
        return [(s["text"], s["prob"], s["start"], s["end"]) for w in result["words"] for s in w["syllables"]]
    return [(w["text"], w["prob"], w["start"], w["end"]) for w in result["words"]]


def notes(name: str, d: dict) -> tuple[str, str]:
    """(what the experts marked, what Pronunciada returned) for a learner recording, checked against the data."""
    r, marked = d["result"], d["meta"]["experts"]["marked"]
    words = r["words"]
    low = min(words, key=lambda w: w["prob"])
    sounds = ", ".join(f'{p["ipa"]} {num(p["prob"])}' for p in low["phones"])
    if name == "en-learner-1":
        assert marked == [{"word": "FLOAT", "said": "<DEL>", "expected": "L"}] and low["text"] == "float"
        weakest = min(low["phones"], key=lambda p: p["prob"])
        assert weakest["ipa"] == "l"
        return ("The /l/ in “float” was left out.",
                f"“float” is the lowest word at {num(low['prob'])}. Its sounds scored {sounds}, so the /l/ is the lowest.")
    if name == "en-learner-2":
        assert marked == [{"word": "REGISTER", "said": "IH", "expected": "EH"}] and low["text"] == "register"
        weakest = min(low["phones"], key=lambda p: p["prob"])
        stress = low["syllables"][0]["stress_prob"]
        assert weakest["ipa"] == "ɛ" and weakest["prob"] >= 0.5 and stress < 0.5
        return ("The first vowel of “register” should be /ɛ/ and was said as /ɪ/.",
                f"“register” is the lowest word at {num(low['prob'])}. The marked vowel /ɛ/ is its lowest sound, but {num(weakest['prob'])} is still a pass. "
                f"The word was pulled down by the stress on its first syllable, which scored {num(stress)}.")
    if name == "zh-learner-1":
        assert marked == [{"word": "口", "said": "wrong tone", "expected": "tone"}]
        chars = sorted((s for w in words for s in w["syllables"]), key=lambda s: s["prob"])
        a, b = chars[0], chars[1]
        assert {a["text"], b["text"]} == {"四", "口"} and chars[2]["prob"] > b["prob"]
        return ("The tone of 口 was wrong.",
                f"{a['text']} and {b['text']} are the two lowest characters at {num(a['prob'])} and {num(b['prob'])}. "
                f"Their tones scored {num(a['tone_prob'])} and {num(b['tone_prob'])} and every other tone scored {num(min(s['tone_prob'] for s in chars[2:]))} or more. "
                f"The experts marked only 口.")
    raise KeyError(name)


def card(name: str, big: bool, at: int) -> str:
    d = load(name)
    r, meta = d["result"], d["meta"]
    us = units(r)
    t0, t1 = max(0.0, us[0][2] - 0.10), us[-1][3] + 0.10
    corpus = meta["source"].split(" ")[0]
    who = meta["speaker"][0].upper() + meta["speaker"][1:]
    words = "".join(f'<span class="sw{" low" if p < 0.5 else ""}" data-s="{s:.2f}" data-e="{e:.2f}"><b>{esc(t)}</b><i>{num(p)}</i></span>'
                    for t, p, s, e in us)
    extra = ""
    if big:
        said, got = notes(name, d)
        extra = (f'<div class="s-notes"><div><h3>What the experts marked</h3><p>{said}</p></div>'
                 f'<div><h3>What Pronunciada returned</h3><p>{got}</p></div></div>')
    play = ('<button class="pill light s-play" type="button"><svg viewBox="0 0 12 12" width="11" height="11" aria-hidden="true">'
            '<path d="M2.5 1.2v9.6L10.6 6z"/></svg><span>Play</span></button>')
    style = f' style="background-position:{(at * 37) % 100}% {(at * 53) % 100}%"' if big else ""
    return (f'<article class="sample{" big" if big else ""}" lang="{r["lang"]}" data-src="{name}.mp3" data-t0="{t0:.3f}" data-t1="{t1:.3f}"{style}>'
            f'<header><span class="s-lang" lang="en">{LANG[r["lang"]]}</span><span class="s-who" lang="en">{esc(who)}</span>'
            f'<span class="s-prob" lang="en"><b>{num(r["prob"])}</b> sentence</span></header>'
            f'{wave(name, t0, t1, 150 if big else 96)}<p class="s-words">{words}</p>{extra}'
            f'<footer lang="en">{play}<p>From the test split of <a href="{CORPUS[corpus]}">{corpus}</a>, CC BY 4.0.</p></footer></article>')


SAMPLES_CSS = """
main.samples h1{max-width:none}
main.samples .lead{max-width:680px;margin-bottom:72px}
main.samples h2{margin:120px 0 14px}
main.samples .lead + h2{margin-top:0}
main.samples h2 + p{max-width:680px;margin-bottom:40px}
.sample{border-radius:28px;margin:0 0 24px;min-width:0}
.sample header{display:flex;align-items:baseline;gap:8px 18px;flex-wrap:wrap}
.s-lang{font-family:var(--display);font-weight:400;font-size:22px;line-height:28px;letter-spacing:-.02em}
.s-who{font-size:14px;line-height:20px}
.s-prob{margin-left:auto;font-size:14px;line-height:20px}
.s-prob b{font-family:var(--display);font-weight:300;font-size:30px;line-height:30px;letter-spacing:-.03em;margin-right:5px;font-variant-numeric:tabular-nums}
.s-wave{display:block;width:100%;height:96px;margin:30px 0 22px}
.s-words{display:flex;flex-wrap:wrap;gap:8px 6px;margin:0}
.sw{display:inline-flex;flex-direction:column;align-items:center;gap:5px;padding:8px 9px 9px;border-radius:10px;transition:background .12s}
.sw b{font-family:var(--display),"Noto Sans CJK SC","PingFang SC","Hiragino Sans","Apple SD Gothic Neo",sans-serif;font-weight:400;font-size:21px;line-height:26px;letter-spacing:-.01em}
.sw i{font-family:var(--mono);font-style:normal;font-size:12.5px;line-height:1;font-variant-numeric:tabular-nums}
.sample footer{display:flex;align-items:center;gap:14px 22px;flex-wrap:wrap;margin:30px 0 0;font-size:13.5px;line-height:20px}
.sample footer p{margin:0}
.s-play svg{fill:#000}
.s-play.playing svg{display:none}
.s-notes{display:grid;grid-template-columns:1fr 1fr;gap:20px 48px;margin:34px 0 0;padding:28px 0 0}
.s-notes h3{font-family:var(--sans);font-weight:500;font-size:13px;line-height:19px;letter-spacing:0;margin:0 0 8px}
.s-notes p{margin:0;font-size:16px;line-height:26px}
/* learners: on the gradient */
.sample.big{padding:44px 52px 38px;color:#fff;background:linear-gradient(rgba(4,6,10,.4),rgba(4,6,10,.4)),#06080c url(../assets/gradient.jpg) center/cover}
.sample.big .s-who,.sample.big .s-prob,.sample.big footer p{color:rgba(255,255,255,.72)}
.sample.big .s-prob b{color:#fff}
.sample.big .s-wave .base{fill:rgba(255,255,255,.32)}
.sample.big .s-wave .done{fill:#fff}
.sample.big .sw i{color:rgba(255,255,255,.66)}
.sample.big .sw.low{background:rgba(4,6,10,.6)}
.sample.big .sw.low i{color:#7db8ff}
.sample.big .sw.on{background:rgba(255,255,255,.16)}
.sample.big .s-notes{border-top:1px solid rgba(255,255,255,.2)}
.sample.big .s-notes h3{color:rgba(255,255,255,.66)}
.sample.big footer a{color:#fff;text-decoration-color:rgba(255,255,255,.4)}
/* native speakers: plain cards, two to a row */
.s-grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.s-grid .sample{margin:0;padding:34px 36px 30px;background:var(--card);box-shadow:0 0 0 1px rgba(0,0,0,.07),0 1px 2px rgba(0,0,0,.04);display:flex;flex-direction:column}
.s-grid .sample footer{margin-top:auto;padding-top:26px}
.s-grid .s-who,.s-grid .s-prob,.s-grid footer p{color:var(--soft)}
.s-grid .s-prob b{color:#000}
.s-grid .s-wave{height:64px;margin:24px 0 16px}
.s-grid .s-wave .base{fill:var(--pale)}
.s-grid .s-wave .done{fill:#000}
.s-grid .sw{padding:6px 7px 7px}
.s-grid .sw b{font-size:18px;line-height:24px}
.s-grid .sw i{color:var(--faint)}
.s-grid .sw.low{background:#eef3ff}
.s-grid .sw.low i{color:#1d4ed8}
.s-grid .sw.on{background:#f0edea}
.own-voice{margin-top:120px}
@media (max-width:980px){
  .s-grid{grid-template-columns:1fr}
}
@media (max-width:660px){
  main.samples .lead{margin-bottom:48px}
  main.samples h2{margin-top:88px}
  .sample{border-radius:18px}
  .sample.big{padding:28px 20px 24px}
  .s-grid .sample{padding:24px 20px 22px}
  .s-wave{height:72px;margin:22px 0 16px}
  .sw{padding:6px 6px 7px}
  .sw b{font-size:18px;line-height:23px}
  .s-notes{grid-template-columns:1fr;margin-top:26px;padding-top:22px}
  .own-voice{margin-top:88px}
}
"""

SAMPLES_JS = """
(function(){
  var cards=document.querySelectorAll('.sample'), now=null;
  function paint(c,t){
    var t0=+c.getAttribute('data-t0'), t1=+c.getAttribute('data-t1'), clip=c.querySelector('.s-clip'), ws=c.querySelectorAll('.sw');
    var f=t==null?0:Math.max(0,Math.min(1,(t-t0)/(t1-t0)));
    clip.setAttribute('width',(+clip.getAttribute('data-w')*f).toFixed(1));
    for(var k=0;k<ws.length;k++)ws[k].classList.toggle('on',t!=null&&t>=+ws[k].getAttribute('data-s')&&t<=+ws[k].getAttribute('data-e'));
  }
  function rest(c){c.querySelector('.s-play').classList.remove('playing');c.querySelector('.s-play span').textContent='Play';paint(c,null);}
  function tick(){if(now&&!now.audio.paused){paint(now.card,now.audio.currentTime);requestAnimationFrame(tick);}}
  for(var i=0;i<cards.length;i++)(function(c){
    var go=c.querySelector('.s-play'), audio=null;
    go.addEventListener('click',function(){
      if(!audio){audio=new Audio(c.getAttribute('data-src'));audio.addEventListener('ended',function(){rest(c);if(now&&now.card===c)now=null;});}
      if(audio.paused){
        if(now){now.audio.pause();rest(now.card);}
        audio.currentTime=0;audio.play();now={card:c,audio:audio};go.classList.add('playing');go.querySelector('span').textContent='Stop';tick();
      }else{audio.pause();rest(c);now=null;}
    });
  })(cards[i]);
})();
"""


def samples_page() -> str:
    assert load("en-clean")["meta"]["experts"]["marked"] == []
    natives = [load(n)["result"] for n in CLEAN]
    floor = min(w["prob"] for r in natives for w in r["words"])
    below = sum(w["prob"] < 0.5 for r in natives for w in r["words"])
    total = sum(len(r["words"]) for r in natives)
    assert below == 0, "a native word is below 0.5: rewrite the heading"
    body = f"""<p class="crumb">Samples</p>
<h1>Nine recordings and the scores they got.</h1>
<p class="lead">Each recording comes from the test part of a public corpus. The number under each word is the probability Pronunciada returned for it. Press play and the words light up as they are said.</p>

<h2>What Pronunciada returned and what the experts marked</h2>
<p>Experts also marked these three learner recordings. In both English recordings the lowest word is the one the experts marked. In the Mandarin recording the marked character is one of the two lowest.</p>
{"".join(card(n, True, i + 1) for i, n in enumerate(LEARNERS))}

<h2>No word scores below 0.5 in six correct recordings</h2>
<p>These are five native speakers of Spanish, French, German, Japanese and Korean and one learner whose recording the experts found no error in. A checker should not flag correct speech. The lowest of the {total} words here scored {num(floor)}.</p>
<div class="s-grid">{"".join(card(n, False, 0) for n in CLEAN)}</div>

<div class="cta own-voice">
  <div>
    <h2>Try it with your own voice</h2>
    <p>The same model runs in your browser. Nothing you record leaves your device.</p>
    <div class="pills">
      <a class="pill light" href="{DEMO}">Try it in your browser</a>
      <a class="pill light" href="../docs/">Install it</a>
    </div>
  </div>
<pre>pip install pronunciada

pronunciada check clip.wav \\
  "It was a beautiful day for a float" --lang en</pre>
</div>"""
    return shell(path="samples/", title="Samples: nine recordings and the scores they got", active="samples", main_class="samples",
                 desc="Nine recordings from public test sets with the probability Pronunciada returned for every word. Three of them are shown next to what "
                      "the corpus experts marked. The speakers are four learners and five native speakers in seven languages.",
                 body=body, css=SAMPLES_CSS, script=SAMPLES_JS)


# ---- docs ----------------------------------------------------------------------------------

def md_inline(text: str) -> str:
    """The little Markdown the README's tables use: code, links (made absolute to GitHub) and nothing else."""
    out = esc(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)

    def link(m):
        href = m.group(2)
        if not href.startswith("http"):
            href = f"{GITHUB}/{'tree' if href.endswith('/') else 'blob'}/main/{href}"
        return f'<a href="{href}">{m.group(1)}</a>'
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, out)


def md_table(readme: str, first_cell: str, head: tuple[str, ...] | None = None) -> str:
    """The README table whose first body row starts with first_cell, as HTML."""
    lines = readme.split("\n")
    at = next(i for i, l in enumerate(lines) if l.startswith(f"| {first_cell} |"))
    start = at
    while lines[start - 1].startswith("|"):
        start -= 1
    end = at
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines[start:end]]
    header, body = rows[0], rows[2:]
    header = list(head) if head else header
    th = "".join(f"<th>{esc(h)}</th>" for h in header)
    trs = "".join("<tr>" + "".join(f"<td>{md_inline(c)}</td>" for c in r) + "</tr>" for r in body)
    return f'<div class="tw"><table class="dt"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


DOCS_CSS = """
main.docs h1{max-width:none}
main.docs > p,main.docs > ul{max-width:720px}
main.docs .lead{max-width:680px;margin-bottom:56px}
main.docs h2{margin:112px 0 22px}
main.docs pre{max-width:860px}
.tw{overflow-x:auto;margin:26px 0 30px;-webkit-overflow-scrolling:touch}
table.dt{border-collapse:collapse;width:100%;min-width:560px;font-size:15.5px;line-height:24px}
.dt th{font-weight:500;font-size:13px;line-height:19px;color:var(--soft);text-align:left;padding:0 20px 10px 0}
.dt td{padding:13px 20px 13px 0;border-top:1px solid var(--rule);vertical-align:top}
.dt td:first-child{white-space:nowrap;font-weight:500}
.dt code{font-size:13.5px}
.guides{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin:32px 0 0}
.guides a{display:flex;flex-direction:column;gap:8px;min-height:164px;padding:26px 28px 24px;border-radius:20px;background:var(--card);box-shadow:0 0 0 1px rgba(0,0,0,.07),0 1px 2px rgba(0,0,0,.04);text-decoration:none}
.guides a:hover{box-shadow:0 0 0 1px rgba(0,0,0,.2),0 1px 2px rgba(0,0,0,.04)}
.guides b{font-family:var(--display);font-weight:400;font-size:21px;line-height:27px;letter-spacing:-.015em}
.guides span{font-size:15px;line-height:23px;color:var(--soft)}
.docs-end{margin-top:120px}
@media (max-width:980px){
  .guides{grid-template-columns:1fr 1fr}
}
@media (max-width:660px){
  main.docs h2{margin-top:80px}
  .guides{grid-template-columns:1fr}
  .guides a{min-height:0}
  .dt td:first-child{white-space:normal}
}
"""

GUIDES = (
    ("Build a practice loop", "Find the weakest sound, play the learner's word next to a model recording and score the retry.", "docs/PRACTICE_LOOP.md"),
    ("How it is built", "How the speech model, the adapter, the scoring and the calibration fit together.", "docs/DESIGN.md"),
    ("Reproduce the benchmarks", "Where each test set comes from and the commands that score it.", "docs/benchmarks_data.md"),
    ("The sounds of each language", "Every sound Pronunciada can expect in each language.", "docs/PHONES.md"),
    ("The C++ core", "The same scores without Python for phones and the browser.", "docs/CPP_PORT.md"),
    ("Licenses", "Where the code, the model and every data file came from and how each is licensed.", "docs/LICENSING.md"),
)


def docs_page() -> str:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    langs = md_table(readme, "English")
    ways = md_table(readme, "Command line", ("Where", "How", "Details"))
    for _, _, path in GUIDES:
        assert (ROOT / path).exists(), path
    guides = "".join(f'<a href="{GITHUB}/blob/main/{path}"><b>{name}</b><span>{what}</span></a>' for name, what, path in GUIDES)
    body = f"""<p class="crumb">Docs</p>
<h1>Install it and score a recording.</h1>
<p class="lead">Pronunciada is a Python package that needs no account and no key. The 52 MB model is downloaded the first time you score something. Scoring runs on your machine and no recording leaves it.</p>

<pre>pip install pronunciada</pre>
<pre>import pronunciada

result = pronunciada.score("clip.wav", "It was a beautiful day for a float", lang="en")

result.prob                <span class="c"># 0.75, the sentence</span>
result.words[7].prob       <span class="c"># 0.09, the word "float"</span>
result.words[7].phones     <span class="c"># f 0.84, l 0.26, oʊ 0.35, t 0.57</span></pre>
<p>You give it a recording and the text the speaker was reading. It returns the probability, from 0 to 1, that a human rater would accept each sound, each word and the sentence. The numbers above come from the first recording on the <a href="../samples/">samples page</a>.</p>

<h2>10 languages</h2>
{langs}
<p><code>pip install "pronunciada[all]"</code> installs every language. The Japanese extra adds about 300 MB of dictionaries.</p>

<h2>More than one recording</h2>
<p>Create a <code>Scorer</code> once and reuse it, so the model is loaded once.</p>
<pre>from pronunciada import Scorer

scorer = Scorer("zh")                    <span class="c"># precision="fp32" loads the full 260 MB model instead</span>
result = scorer.score("clip.wav", "我家有四口人")</pre>
<p>Besides the probabilities, a result has the timing of every sound and word, fluency and completeness scores, how native the speaker sounds, the tone of each Mandarin syllable and a score for each Mandarin character, and warnings when a recording is clipped, noisy or mostly silence. <code>result.contrast(word, sound, against="i")</code> checks whether the speaker said the expected sound or the named one. A drill on “ship” and “sheep” needs that check.</p>

<h2>Outside Python</h2>
{ways}

<h2>Guides</h2>
<div class="guides">{guides}</div>

<div class="cta docs-end">
  <div>
    <h2>Listen before you install</h2>
    <p>You can listen to nine scored recordings or try your own voice in the browser.</p>
    <div class="pills">
      <a class="pill light" href="../samples/">Samples</a>
      <a class="pill light" href="{DEMO}">Try it in your browser</a>
    </div>
  </div>
<pre>pronunciada check clip.wav \\
  "Buenos días" --lang es</pre>
</div>"""
    return shell(path="docs/", title="Docs: install Pronunciada and score a recording", active="docs", main_class="docs",
                 desc="Install Pronunciada with pip and score a recording in three lines of Python. It covers ten languages and also runs from the "
                      "command line, as a local HTTP server, in an Azure-compatible mode and as an MCP server.",
                 body=body, css=DOCS_CSS)


def breakthroughs() -> str:
    """The README's fold-out under "How it works", as a fold-out for the home page: the same six items, read from README.md."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = re.search(r"<details>\s*<summary><b>(.*?)</b></summary>(.*?)</details>", readme, re.S)
    title, body = block.group(1), block.group(2)
    items = re.findall(r"^\d+\. \*\*(.+?)\*\* (.+)$", body, re.M)
    assert len(items) >= 4, "the fold-out in README.md has changed shape"
    plus = '<svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true"><path d="M10 3v14M3 10h14"/></svg>'
    return (f'<details class="fold"><summary>{esc(title)}{plus}</summary><ol class="ideas">'
            + "".join(f"<li><b>{esc(claim)}</b>{md_inline(text)}</li>" for claim, text in items) + "</ol></details>")


def fill(name: str, block: str) -> None:
    """Write one generated block into the hand-written home page."""
    page = (ROOT / "site/index.html").read_text(encoding="utf-8")
    pattern = re.compile(rf"(<!-- gen:{name} -->).*?(<!-- /gen:{name} -->)", re.S)
    assert pattern.search(page), f"marker gen:{name} is missing from site/index.html"
    (ROOT / "site/index.html").write_text(pattern.sub(lambda m: f"{m.group(1)}\n{block}\n{m.group(2)}", page), encoding="utf-8")


# The demo uses the site's own type and spacing (large light headings, hairlines, big figures) in black and white,
# with no cards: the sentence is the page, and the result is set in type under it.
DEMO_CSS = """
[hidden]{display:none!important}
body{background:#fff}
.top{background:rgba(255,255,255,.9)}
main.demo{padding-bottom:0}
main.demo .lead{max-width:640px;font-size:22px;line-height:34px;color:var(--soft);margin:0 0 96px}
.pick{display:flex;flex-wrap:wrap;align-items:center;gap:10px 48px;margin:0 0 30px;font-size:15px;line-height:24px;color:var(--faint)}
.pick > *{display:flex;align-items:center;gap:14px}
.pick select{appearance:none;-webkit-appearance:none;border:0;border-radius:0;padding:3px 22px 3px 0;font:500 15px/24px var(--sans);color:#000;cursor:pointer;background:transparent url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='6' fill='none' stroke='%23000' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M1 1l4 4 4-4'/%3E%3C/svg%3E") no-repeat right 2px center;box-shadow:0 1px 0 rgba(0,0,0,.25)}
.pick select:hover,.pick select:focus{outline:none;box-shadow:0 1px 0 #000}
#choices{display:flex;gap:4px}
#choices button{min-width:30px;height:30px;padding:0 9px;border:0;border-radius:9999px;background:none;font:500 15px/1 var(--sans);color:var(--faint);cursor:pointer}
#choices button:hover{color:#000}
#choices button[aria-pressed="true"]{background:#000;color:#fff}
.sentence{font-family:var(--display),"Noto Sans CJK SC","PingFang SC","Hiragino Sans","Apple SD Gothic Neo",sans-serif;font-weight:300;font-size:68px;line-height:74px;letter-spacing:-.04em;margin:0 0 52px;max-width:19ch;text-wrap:balance}
.sentence:lang(zh),.sentence:lang(ja),.sentence:lang(ko){letter-spacing:-.01em;font-size:56px;line-height:68px}
.actions{display:flex;flex-wrap:wrap;align-items:center;gap:16px 32px;margin:0 0 22px}
.rec-btn{display:inline-flex;align-items:center;height:56px;padding:0 30px 0 26px;border:0;border-radius:9999px;background:#000;color:#fff;font:500 17px/1 var(--sans);cursor:pointer;white-space:nowrap}
.rec-btn:hover{background:#262626}
.rec-btn::before{content:"";flex:none;width:12px;height:12px;margin-right:13px;border-radius:50%;background:#fff}
.rec-btn.rec{background:#fff;color:#000;box-shadow:inset 0 0 0 1.5px #000}
.rec-btn.rec::before{border-radius:2px;background:#000}
.rec-btn:disabled{opacity:.35;cursor:default}
.textbtn{display:inline-block;border:0;padding:0;background:none;font:500 16px/24px var(--sans);color:#000;cursor:pointer;text-decoration:underline;text-decoration-color:rgba(0,0,0,.28);text-underline-offset:4px}
.textbtn:hover{text-decoration-color:#000}
.textbtn:disabled{opacity:.35;cursor:default}
#status{font-size:15px;line-height:24px;min-height:24px;color:var(--soft)}
.bar{height:2px;margin:16px 0 0;background:var(--rule);overflow:hidden}
.bar i{display:block;height:100%;width:0;background:#000;transition:width .2s}
#typed{margin:44px 0 0;max-width:680px}
.typed{display:flex;align-items:center;gap:20px;margin:0 0 10px}
.typed input{flex:1 1 auto;min-width:0;height:44px;padding:0;border:0;border-bottom:1px solid rgba(0,0,0,.25);border-radius:0;font:inherit;font-size:17px;color:#000;background:transparent}
.typed input::placeholder{color:var(--faint)}
.typed input:focus{outline:none;border-bottom-color:#000}
#typedmsg{font-size:14px;line-height:20px;margin:6px 0 0;color:var(--soft)}
#typedmsg.bad{color:#000;font-weight:500}
#result{margin:88px 0 0;padding:64px 0 0;border-top:1px solid var(--rule)}
.figs{display:grid;grid-template-columns:1.25fr repeat(4,1fr);gap:0 40px;margin:0 0 64px}
.figs #scores{display:contents}
.figs b{display:block;font-family:var(--display);font-weight:300;font-size:68px;line-height:70px;letter-spacing:-.045em;font-variant-numeric:tabular-nums;white-space:nowrap}
.figs span{display:block;margin-top:12px;font-size:15px;line-height:22px;color:var(--soft);max-width:22ch}
#wave{display:block;width:100%;height:132px;margin:0 0 30px}
#wave rect{fill:#dcd9d6;transition:fill .15s}
#wave rect.on{fill:#000}
.words{display:flex;flex-wrap:wrap;align-items:flex-start;gap:18px 4px;margin:0 0 72px}
.word{display:inline-flex;flex-direction:column;align-items:center;gap:9px;padding:0 9px;border:0;background:none;color:#000;font-family:inherit;cursor:pointer}
.word b{padding:0 4px;border-radius:6px;font-family:var(--display),"Noto Sans CJK SC","PingFang SC","Hiragino Sans","Apple SD Gothic Neo",sans-serif;font-weight:300;font-size:38px;line-height:46px;letter-spacing:-.03em}
.word span{font-family:var(--mono);font-size:13px;line-height:1;color:var(--faint);font-variant-numeric:tabular-nums}
.word::after{content:"";width:100%;height:2px;background:transparent}
.word:hover::after{background:var(--pale)}
.word[aria-pressed="true"]::after{background:#000}
.word.mid b{color:var(--faint)}
.word.bad b{background:#000;color:#fff}
.word.bad span{color:#000}
.snd-head{display:flex;align-items:baseline;flex-wrap:wrap;gap:8px 28px;margin:0 0 30px}
.snd-head h2{margin:0;font-size:34px;line-height:40px;letter-spacing:-.02em}
.sounds{display:flex;flex-wrap:wrap;gap:36px 44px}
.snd{display:flex;flex-direction:column;align-items:flex-start;gap:10px;min-width:56px}
.snd b{padding:0 6px;margin-left:-6px;border-radius:6px;font-family:var(--display),"Charis SIL","Doulos SIL","Noto Sans","Segoe UI",sans-serif;font-weight:300;font-size:52px;line-height:58px;letter-spacing:-.02em}
.snd span{font-family:var(--mono);font-size:14px;line-height:1;font-variant-numeric:tabular-nums}
.snd small{font-size:12.5px;line-height:1;color:var(--faint);font-variant-numeric:tabular-nums;white-space:nowrap}
.snd.mid b{color:var(--faint)}
.snd.bad b{background:#000;color:#fff}
.measure{margin:152px 0 0}
.measure .intro{margin-bottom:36px}
#mfigs{grid-template-columns:repeat(3,1fr);margin:64px 0 48px}
#measured{max-width:808px}
main.demo .demo-note{max-width:680px;margin:64px 0 112px}
@media (max-width:980px){
  .sentence{font-size:52px;line-height:58px}
  .figs{grid-template-columns:repeat(3,1fr);gap:36px 28px}
  .figs b{font-size:52px;line-height:54px}
}
@media (max-width:660px){
  main.demo .lead{font-size:18px;line-height:29px;margin-bottom:56px}
  .pick{gap:10px 28px;margin-bottom:22px}
  .sentence{font-size:36px;line-height:42px;margin-bottom:36px}
  .sentence:lang(zh),.sentence:lang(ja),.sentence:lang(ko){font-size:32px;line-height:42px}
  .rec-btn{height:52px;font-size:16px}
  #result{margin-top:64px;padding-top:44px}
  .figs{grid-template-columns:1fr 1fr;gap:30px 20px;margin-bottom:48px}
  .figs > div:first-child{grid-column:1/-1}
  .figs b{font-size:48px;line-height:50px}
  .figs span{font-size:14.5px;line-height:21px}
  #wave{height:88px;margin-bottom:22px}
  .words{gap:14px 0;margin-bottom:52px}
  .word{padding:0 6px}
  .word b{font-size:27px;line-height:34px}
  .snd-head h2{font-size:28px;line-height:34px}
  .sounds{gap:28px 30px}
  .snd b{font-size:46px;line-height:54px}
  .measure{margin-top:96px}
  #mfigs{grid-template-columns:1fr 1fr;margin:44px 0 36px}
  #mfigs > div:first-child{grid-column:auto}
  main.demo .demo-note{margin:44px 0 80px}
}
"""


def demo_page() -> str:
    """The page of the browser demo (cpp/wasm/index.html). It is served from its own address, because the threaded
    build needs response headers the site's host cannot send. It has the site's top bar and footer and the site's
    type, in black and white."""
    body = """<p class="crumb">Demo</p>
<h1>Try it in your browser.</h1>
<p class="lead">Read the sentence aloud and see how each word and each sound scored. Your recording is scored on this device and is never uploaded.<span id="leadtyped" hidden> A sentence you type is sent to a server, which only looks up its sounds.</span></p>

<div class="pick">
  <label>Language <select id="langs" aria-label="Language"></select></label>
  <div>Sentence <div id="choices" role="group" aria-label="Sentence"></div></div>
</div>
<p class="sentence" id="sentence">…</p>
<div class="actions">
  <button class="rec-btn" id="record" disabled>Record</button>
  <button class="textbtn" id="again" disabled hidden>Score again</button>
  <label class="textbtn" for="file" id="filelabel">Upload a recording<input id="file" type="file" accept="audio/*" hidden></label>
</div>
<div id="status" role="status">Loading…</div>
<div class="bar" id="bar"><i></i></div>
<form id="typed" hidden>
  <div class="typed">
    <input id="typedtext" type="text" autocomplete="off" placeholder="Or type your own sentence" aria-label="Your own sentence">
    <button class="textbtn" id="typedgo" type="submit">Use it</button>
  </div>
  <p class="note">Only the text you type is sent to the server. Your recording stays on this device.</p>
  <div id="typedmsg" role="status"></div>
</form>

<div id="result" hidden>
  <div class="figs">
    <div><b id="sentprob"></b><span>probability that a rater accepts the sentence</span></div>
    <div id="scores"></div>
  </div>
  <svg id="wave" preserveAspectRatio="none" aria-hidden="true"></svg>
  <div class="words" id="words"></div>
  <div class="snd-head"><h2 id="wordname"></h2><button class="textbtn" id="playword" type="button">Play this word</button></div>
  <div class="sounds" id="sounds"></div>
</div>

<section class="measure">
  <div class="intro">
    <h2>Measure this device</h2>
    <p>This scores one sample recording in the chosen language five times and reports the middle result, so you can see how fast it runs here.</p>
  </div>
  <button class="pill light" id="measure" disabled>Run the measurement</button>
  <div class="figs" id="mfigs" hidden></div>
  <dl class="facts" id="measured" hidden></dl>
</section>

<p class="note demo-note">The model (52 MB) is downloaded once and kept by the browser. Each language adds its own file of 3 to 9 MB the first time it is used. The sample recordings for the measurement come from FLEURS (CC BY 4.0).</p>"""
    tail = '\n<script src="pronunciada.js"></script>\n<script src="app.js"></script>\n<script src="pronunciada-wasm-main.js"></script>'
    return shell(path="", title="Demo: try Pronunciada in your browser", active="demo", main_class="demo", elsewhere=DEMO,
                 desc="Read a sentence aloud in one of 10 languages and see how each word and each sound scored. "
                      "Pronunciada runs in the page, so the recording never leaves the device.",
                 body=body, css=DEMO_CSS, tail=tail)


def demo_files() -> None:
    """Write the demo page and the three pieces of art it borrows from the site into cpp/wasm/."""
    import shutil
    out = ROOT / "cpp/wasm"
    (out / "index.html").write_text(demo_page(), encoding="utf-8")
    (out / "art").mkdir(exist_ok=True)
    for name in ("gradient.jpg", "logo-light.svg", "favicon.svg"):
        shutil.copyfile(ROOT / "site/assets" / name, out / "art" / name)


SITE = "https://pronunciada.dev/"
PATHS = ("", "benchmarks/", "benchmarks/languages/", "benchmarks/device/", "benchmarks/method/", "samples/", "docs/")


def jsonld() -> str:
    """What the project is, in the form search engines read (schema.org)."""
    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "pronunciada/__init__.py").read_text(encoding="utf-8")).group(1)
    data = {
        "@context": "https://schema.org", "@type": "SoftwareApplication", "name": "Pronunciada",
        "description": "Open-source pronunciation assessment for 10 languages that runs on the device. It scores each sound, "
                       "each word and the sentence of a language learner's recording.",
        "url": SITE, "applicationCategory": "DeveloperApplication", "operatingSystem": "macOS, Linux",
        "softwareVersion": version, "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "downloadUrl": "https://pypi.org/project/pronunciada/",
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "author": {"@type": "Organization", "name": "Moglearn", "url": "https://moglearn.com"},
        "sameAs": [GITHUB, "https://pypi.org/project/pronunciada/", "https://huggingface.co/kimitonatsu/pronunciada"],
    }
    return f'<script type="application/ld+json">{json.dumps(data, ensure_ascii=False)}</script>'


def crawl_files() -> None:
    """robots.txt and sitemap.xml: every page of the site, with the day its file last changed in git."""
    import subprocess
    urls = []
    for path in PATHS:
        day = subprocess.run(["git", "log", "-1", "--format=%cs", "--", f"site/{path}index.html"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        urls.append(f"  <url><loc>{SITE}{path}</loc>" + (f"<lastmod>{day}</lastmod>" if day else "") + "</url>")
    (ROOT / "site/sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                           + "\n".join(urls) + "\n</urlset>\n", encoding="utf-8")
    (ROOT / "site/robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE}sitemap.xml\n", encoding="utf-8")


if __name__ == "__main__":
    fill_home()
    fill("breakthroughs", breakthroughs())
    fill("jsonld", jsonld())
    crawl_files()
    demo_files()
    (SAMPLES / "index.html").write_text(samples_page(), encoding="utf-8")
    out = ROOT / "site/docs/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(docs_page(), encoding="utf-8")
    print("wrote site/samples/index.html, site/docs/index.html and cpp/wasm/index.html; filled the top bar and footer of site/index.html")
