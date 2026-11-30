"""Rebuild the Hugging Face model card (huggingface/model/README.md) from the README, so the two cannot drift.

    python scripts/make_hf_card.py

Keeps the card's own front matter and its "What is in this repository", "Use" and "License" sections; takes the
introduction, key figures, the results and on-device sections, how-it-works and limitations from README.md with links made absolute.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = "https://raw.githubusercontent.com/moglearn/pronunciada/main/"
BLOB = "https://github.com/moglearn/pronunciada/blob/main/"


def sec(text: str, title: str) -> str:
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert m, title
    return m.group(1).strip().removesuffix("<br>").strip()          # the README leaves a blank line above each heading


def absolutise(md: str) -> str:
    md = re.sub(r"\]\((docs/assets/[^)]+)\)", lambda m: f"]({RAW}{m.group(1)})", md)
    return re.sub(r"\]\(((?:docs|results)/[^)]+|NOTICE|CITATION\.cff|LICENSE)\)", lambda m: f"]({BLOB}{m.group(1)})", md)


def main() -> None:
    R = (ROOT / "README.md").read_text(encoding="utf-8")
    card = ROOT / "huggingface/model/README.md"
    C = card.read_text(encoding="utf-8")
    front = C[:C.index("---", 4) + 3]
    banner = re.search(r'<img src="(docs/assets/[^"]+)" alt="([^"]*?)\. The waveform', R)
    # the line or two of plain text under the title (the paragraphs of badges and links start with a tag)
    tagline = re.search(r'<p align="center">\n((?:  [^<\n][^\n]*\n)+)</p>', R)
    tagline = " ".join(line.strip().removesuffix("<br>") for line in tagline.group(1).splitlines())
    key = R.index("![Key figures:")
    intro = R[R.rindex("</p>", 0, key) + 4:key].strip().removesuffix("<br>").strip()          # the opening paragraphs, between the link row and the key figures
    fig = re.search(r"!\[Key figures:[^\]]*\]\([^)]*\)", R).group(0)
    out = f"""{front}

<p align="center">
  <img src="{RAW}{banner.group(1)}" alt="{banner.group(2)}." width="100%">
</p>

# Pronunciada

{tagline}

[Website](https://pronunciada.dev) · [GitHub](https://github.com/moglearn/pronunciada) · [PyPI](https://pypi.org/project/pronunciada/) · [Benchmarks](https://pronunciada.dev/benchmarks/)

{intro}

{absolutise(fig)}

## What is in this repository

{sec(C, "What is in this repository")}

## Use

{sec(C, "Use")}

## Results

{absolutise(sec(R, "Accuracy"))}

## On the device

{absolutise(sec(R, "Size and speed"))}

## How it works

{absolutise(sec(R, "How it works"))}

## Limitations

{absolutise(sec(R, "Limits"))}

## License

{sec(C, "License")}

## Citation

See [CITATION.cff]({BLOB}CITATION.cff).
"""
    assert not re.findall(r"\]\((?!https?://|#)[^)]*\)", out), "a relative link is left in the card"
    card.write_text(out, encoding="utf-8")
    print("wrote", card.relative_to(ROOT))


if __name__ == "__main__":
    main()
