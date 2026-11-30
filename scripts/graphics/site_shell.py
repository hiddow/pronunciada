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
PAGES = (("benchmarks", "Benchmarks", "benchmarks/"), ("samples", "Samples", "samples/"), ("docs", "Docs", "docs/"))
esc = html.escape
CURRENT = ' aria-current="page"'


def top(prefix: str = "", active: str = "") -> str:
    """The top bar. prefix: the way back to the site root ("" on the home page, "../" one level down)."""
    links = "".join(f'<a class="link" href="{prefix}{href}"{CURRENT if key == active else ""}>{name}</a>'
                    for key, name, href in PAGES)
    return (f'<header class="top"><div class="in">\n'
            f'  <a class="name" href="{prefix or "./"}" aria-label="Pronunciada, home"><img src="{prefix}assets/logo-light.svg" alt="Pronunciada"></a>\n'
            f'  <nav class="nav" aria-label="Site">{links}</nav>\n'
            f'  <div class="acts"><a class="pill small light" href="{GITHUB}">GitHub</a>'
            f'<a class="pill small dark" href="{DEMO}">Try it</a></div>\n'
            f'</div></header>')


def footer(prefix: str = "") -> str:
    return f"""<footer>
  <div class="f-top">
    <img src="{prefix}assets/logo-light.svg" alt="Pronunciada" height="17">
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
          main_class: str = "", kind: str = "article") -> str:
    """A whole page. path: its address under the site root, ending in "/" ("benchmarks/", "benchmarks/method/")."""
    depth = path.count("/")
    prefix = "../" * depth
    home = HOME.read_text(encoding="utf-8")
    base = re.search(r"<style>(.*?)</style>", home, re.S).group(1).replace("url(assets/", f"url({prefix}assets/")
    fonts = "\n".join(re.findall(r'<link[^>]+fonts\.g[^>]+>', home))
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
<meta property="og:url" content="{SITE}{path}">
<meta property="og:image" content="{SITE}assets/social-52mb.jpg">
<link rel="canonical" href="{SITE}{path}">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="{prefix}assets/favicon.svg" type="image/svg+xml">
<link rel="icon" href="{prefix}assets/icon-192.png" type="image/png" sizes="192x192">
<link rel="icon" href="/favicon.ico" sizes="48x48">
<link rel="apple-touch-icon" href="{prefix}assets/apple-touch-icon.png">
{fonts}
<style>{base}{css}</style>
</head>
<body>
{top(prefix, active)}

<main{f' class="{main_class}"' if main_class else ""}>
{body}
{footer(prefix)}
</main>
{f"<script>{script}</script>" if script else ""}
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
