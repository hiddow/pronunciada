"""The parts every page of the site shares: head, top bar with the navigation, footer.

The home page (site/index.html) is written by hand and owns the stylesheet. Every other page is
generated and wrapped by `shell()`, which copies that stylesheet, so the pages cannot drift apart.
The navigation links only to pages, never to a place further down the same page.
"""
from __future__ import annotations

import html
import re

from common import ROOT

HOME = ROOT / "site/index.html"
GITHUB = "https://github.com/moglearn/pronunciada"
DEMO = "https://pronunciada-demo.cada-develop.workers.dev/"
SITE = "https://pronunciada.dev/"
PAGES = (("benchmarks", "Benchmarks", "benchmarks/"), ("samples", "Samples", "samples/"), ("demo", "Demo", DEMO), ("docs", "Docs", "docs/"))
esc = html.escape
CURRENT = ' aria-current="page"'


REPO_API = "https://api.github.com/repos/moglearn/pronunciada"
COUNTS = {"stars": 34, "forks": 6}         # shown if GitHub cannot be asked when the pages are built (30 November 2026)
ICON = {
    "mark": "M8 0c4.42 0 8 3.58 8 8a8.013 8.013 0 0 1-5.45 7.59c-.4.08-.55-.17-.55-.38 0-.27.01-1.13.01-2.2 0-.75-.25-1.23-.54-1.48 1.78-.2 3.65-.88 3.65-3.95 0-.88-.31-1.59-.82-2.15.08-.2.36-1.02-.08-2.12 0 0-.67-.22-2.2.82-.64-.18-1.32-.27-2-.27-.68 0-1.36.09-2 .27-1.53-1.03-2.2-.82-2.2-.82-.44 1.1-.16 1.92-.08 2.12-.51.56-.82 1.28-.82 2.15 0 3.06 1.86 3.75 3.64 3.95-.23.2-.44.55-.51 1.07-.46.21-1.61.55-2.33-.66-.15-.24-.6-.83-1.23-.82-.67.01-.27.38.01.53.34.19.73.9.82 1.13.16.45.68 1.31 2.69.94 0 .67.01 1.3.01 1.49 0 .21-.15.45-.55.38A7.995 7.995 0 0 1 0 8c0-4.42 3.58-8 8-8Z",
    "stars": "M8 .25a.75.75 0 0 1 .673.418l1.882 3.815 4.21.612a.75.75 0 0 1 .416 1.279l-3.046 2.97.719 4.192a.751.751 0 0 1-1.088.791L8 12.347l-3.766 1.98a.75.75 0 0 1-1.088-.79l.72-4.194L.818 6.374a.75.75 0 0 1 .416-1.28l4.21-.611L7.327.668A.75.75 0 0 1 8 .25Zm0 2.445L6.615 5.5a.75.75 0 0 1-.564.41l-3.097.45 2.24 2.184a.75.75 0 0 1 .216.664l-.528 3.084 2.769-1.456a.75.75 0 0 1 .698 0l2.77 1.456-.53-3.084a.75.75 0 0 1 .216-.664l2.24-2.183-3.096-.45a.75.75 0 0 1-.564-.41L8 2.694Z",
    "forks": "M5 5.372v.878c0 .414.336.75.75.75h4.5a.75.75 0 0 0 .75-.75v-.878a2.25 2.25 0 1 1 1.5 0v.878a2.25 2.25 0 0 1-2.25 2.25h-1.5v2.128a2.251 2.251 0 1 1-1.5 0V8.5h-1.5A2.25 2.25 0 0 1 3.5 6.25v-.878a2.25 2.25 0 1 1 1.5 0ZM5 3.25a.75.75 0 1 0-1.5 0 .75.75 0 0 0 1.5 0Zm6.75.75a.75.75 0 1 0 0-1.5.75.75 0 0 0 0 1.5Zm-3 8.75a.75.75 0 1 0-1.5 0 .75.75 0 0 0 1.5 0Z",
}
# Every page load asks GitHub for the current counts (at most once in two minutes per visitor) and keeps the last ones if that fails.
GH_JS = ("(function(){var el=document.querySelector('.gh');if(!el||!window.fetch)return;"
         "function fmt(n){return n>=1000?(n/1000).toFixed(n>=10000?0:1).replace(/\\.0$/,'')+'k':String(n);}"
         "function show(d){['stars','forks'].forEach(function(k){var n=el.querySelector('[data-gh=\"'+k+'\"] b');"
         "if(n&&typeof d[k]==='number')n.textContent=fmt(d[k]);});"
         "el.setAttribute('aria-label','Pronunciada on GitHub: '+d.stars+' stars, '+d.forks+' forks');}"
         "var c=null;try{c=JSON.parse(localStorage.getItem('gh')||'null');}catch(e){}"
         "if(c){show(c);if(Date.now()-c.t<120000)return;}"
         f"fetch('{REPO_API}').then(function(r){{return r.ok?r.json():null;}}).then(function(j){{if(!j)return;"
         "var d={stars:j.stargazers_count,forks:j.forks_count,t:Date.now()};show(d);"
         "try{localStorage.setItem('gh',JSON.stringify(d));}catch(e){}}).catch(function(){});})();")
_counts: dict | None = None


def counts() -> dict:
    """Stars and forks as of the build, asked of GitHub once; the constants above if it cannot be reached."""
    global _counts
    if _counts is None:
        _counts = dict(COUNTS)
        try:
            import json
            import urllib.request
            with urllib.request.urlopen(urllib.request.Request(REPO_API, headers={"User-Agent": "site-build"}), timeout=5) as r:
                j = json.load(r)
            _counts = {"stars": int(j["stargazers_count"]), "forks": int(j["forks_count"])}
        except Exception:
            pass
    return _counts


def short(n: int) -> str:
    return f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "k" if n >= 1000 else str(n)


def github_button() -> str:
    """The GitHub link as a pill, with the repository's stars and forks in small print under it."""
    c = counts()
    icon = lambda k, px: f'<svg viewBox="0 0 16 16" width="{px}" height="{px}" aria-hidden="true"><path d="{ICON[k]}"/></svg>'
    return (f'<a class="gh" href="{GITHUB}" aria-label="Pronunciada on GitHub: {c["stars"]} stars, {c["forks"]} forks">'
            f'<span class="gh-name">{icon("mark", 16)}<span>GitHub</span></span>'
            f'<span class="gh-meta"><span class="gh-n" data-gh="stars">{icon("stars", 9)}<b>{short(c["stars"])}</b></span>'
            f'<span class="gh-n gh-forks" data-gh="forks">{icon("forks", 9)}<b>{short(c["forks"])}</b></span></span></a>')


def top(prefix: str = "", active: str = "", art: str | None = None) -> str:
    """The top bar. prefix: the way back to the site root ("" on the home page, "../" one level down, or the
    site's full address on a page that lives elsewhere). art: where that page keeps the logo, if not on the site."""
    art = f"{prefix}assets/" if art is None else art
    links = "".join(f'<a class="link" href="{href if href.startswith("http") else prefix + href}"{CURRENT if key == active else ""}>{name}</a>'
                    for key, name, href in PAGES)
    cta = "" if active == "demo" else f'<a class="pill small dark" href="{DEMO}">Try it</a>'
    return (f'<header class="top"><div class="in">\n'
            f'  <a class="name" href="{prefix or "./"}" aria-label="Pronunciada, home"><img src="{art}logo-light.svg" alt="Pronunciada"></a>\n'
            f'  <nav class="nav" aria-label="Site">{links}</nav>\n'
            f'  <div class="acts">{github_button()}{cta}</div>\n'
            f'</div></header>\n<script>{GH_JS}</script>')


def footer(prefix: str = "", art: str | None = None) -> str:
    art = f"{prefix}assets/" if art is None else art
    return f"""<footer>
  <div class="f-top">
    <img src="{art}logo-light.svg" alt="Pronunciada" height="17">
    <nav aria-label="Footer">
      <a href="{prefix}benchmarks/">Benchmarks</a>
      <a href="{prefix}samples/">Samples</a>
      <a href="{prefix}docs/">Docs</a>
      <a href="{DEMO}">Browser demo</a>
      <a href="{GITHUB}">GitHub</a>
      <a href="https://pypi.org/project/pronunciada/">PyPI</a>
      <a href="https://huggingface.co/kimitonatsu/pronunciada">Hugging Face</a>
      <a href="{GITHUB}/blob/main/LICENSE">License</a>
    </nav>
  </div>
  <p>Code under Apache-2.0. ZIPA and the sample recordings (speechocean762, OMPAL, FLEURS) are licensed under CC BY 4.0. Azure is a trademark of Microsoft. OpenPronounce, Lingolix, TonePerfect and Chivox are the names of their owners' products. This project is not affiliated with or endorsed by any of them.</p>
</footer>"""


def shell(*, path: str, title: str, desc: str, body: str, active: str = "", css: str = "", script: str = "",
          main_class: str = "", kind: str = "article", elsewhere: str | None = None, tail: str = "") -> str:
    """A whole page. path: its address under the site root, ending in "/" ("benchmarks/", "benchmarks/method/").
    elsewhere: the full address of a page that is not served from the site (the demo); its links to the site are
    then absolute and its logo and gradient come from its own art/ folder. tail: markup placed before </body>."""
    if elsewhere:
        prefix, art, url = SITE, "art/", elsewhere
    else:
        prefix = "../" * path.count("/")
        art, url = f"{prefix}assets/", f"{SITE}{path}"
    home = HOME.read_text(encoding="utf-8")
    base = re.search(r"<style>(.*?)</style>", home, re.S).group(1).replace("url(assets/", f"url({art}")
    fonts = "\n".join(re.findall(r'<link[^>]+fonts\.g[^>]+>', home))
    icons = (f'<link rel="icon" href="{art}favicon.svg" type="image/svg+xml">' if elsewhere else
             f'<link rel="icon" href="{prefix}assets/favicon.svg" type="image/svg+xml">\n'
             f'<link rel="icon" href="{prefix}assets/icon-192.png" type="image/png" sizes="192x192">\n'
             f'<link rel="icon" href="/favicon.ico" sizes="48x48">\n'
             f'<link rel="apple-touch-icon" href="{prefix}assets/apple-touch-icon.png">')
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · Pronunciada</title>
<meta name="description" content="{esc(desc)}">
<meta property="og:title" content="{esc(title)} · Pronunciada">
<meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="{kind}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{SITE}assets/social-52mb.jpg">
<link rel="canonical" href="{url}">
<meta name="twitter:card" content="summary_large_image">
{icons}
{fonts}
<style>{base}{css}</style>
</head>
<body>
{top(prefix, active, art if elsewhere else None)}

<main{f' class="{main_class}"' if main_class else ""}>
{body}
{footer(prefix, art if elsewhere else None)}
</main>
{f"<script>{script}</script>" if script else ""}{tail}
</body>
</html>
"""


def tabs(items: tuple[tuple[str, str], ...], current: str) -> str:
    """A row of links to sibling pages, the current one marked. items = (address relative to this page, name)."""
    return ('<nav class="tabs" aria-label="Benchmark pages">'
            + "".join(f'<a href="{href}"{CURRENT if name == current else ""}>{name}</a>' for href, name in items)
            + "</nav>")


def fill_home() -> None:
    """Write the shared top bar and footer into the hand-written home page (its gen:top and gen:footer blocks)."""
    page = HOME.read_text(encoding="utf-8")
    for name, block in (("top", top()), ("footer", footer())):
        pattern = re.compile(rf"(<!-- gen:{name} -->).*?(<!-- /gen:{name} -->)", re.S)
        assert pattern.search(page), f"marker gen:{name} is missing from site/index.html"
        page = pattern.sub(lambda m: f"{m.group(1)}\n{block}\n{m.group(2)}", page)
    HOME.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    fill_home()
    print("filled the top bar and footer of site/index.html")
