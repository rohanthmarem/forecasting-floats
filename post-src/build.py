import hashlib
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SITE = HERE.parent / "post"
FIGURES = dict.fromkeys(["guess", "scoring", "cutoff", "comparison", "distance", "zones", "area"])


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def curl(text):
    text = re.sub(r"(^|[\s(\[>])\"", r"\1“", text)
    text = text.replace('"', "”")
    text = re.sub(r"(^|[\s(\[>“])'", r"\1‘", text)
    return text.replace("'", "’")


def inline(text):
    links = []

    def keep(match):
        links.append(match.group(2))
        return f"\x00{len(links) - 1}\x01{match.group(1)}\x02"

    text = re.sub(r"\[([^\]^]+)\]\((https?://[^)]+)\)", keep, text)
    text = html.escape(curl(text), quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    text = re.sub(r"\bSPOT-\d+", r'<span class="whole">\g<0></span>', text)
    text = re.sub(r"\x00(\d+)\x01(.*?)\x02", lambda m: f'<a href="{html.escape(links[int(m[1])])}">{m[2]}</a>', text)
    return re.sub(
        r"\[\^(\d+)\]",
        r'<a class="fn" id="ref-\1" href="#note-\1" aria-label="Note \1"><sup>\1</sup></a>',
        text,
    )


def build(origin):
    source = (HERE / "post.txt").read_text().strip().split("\n")
    labels = json.loads((HERE / "labels.json").read_text())
    title = source[0].removeprefix("# ").strip()
    subtitle = source[1].removeprefix("> ").strip()
    notes, captions, blocks, titles = {}, {}, [], FIGURES.copy()
    for line in source[2:]:
        note = re.match(r"\[\^(\d+)\]:\s*(.+)", line)
        caption = re.match(r"\[\[(\w+)\]\]:\s*(.+)", line)
        if note:
            notes[note[1]] = note[2]
        elif caption:
            heading, divider, words = caption[2].partition(" | ")
            if divider:
                titles[caption[1]] = heading
            captions[caption[1]] = words if divider else heading
        elif line.strip():
            blocks.append(line.strip())
    body, toc, used = [], [], []
    for index, block in enumerate(blocks):
        token = re.fullmatch(r"\[\[(\w+)\]\]", block)
        if block.startswith("- "):
            if index == 0 or not blocks[index - 1].startswith("- "):
                body.append('<ul class="rules">')
            body.append(f'<li>{inline(block[2:])}</li>')
            if index + 1 == len(blocks) or not blocks[index + 1].startswith("- "):
                body.append("</ul>")
        elif block.startswith("## "):
            heading = block[3:]
            body.append(f'<h2 id="{slug(heading)}">{inline(heading)}</h2>')
            toc.append(f'<li><a href="#{slug(heading)}">{inline(heading)}</a></li>')
        elif block == "[[downloads]]":
            items = json.loads((HERE / "downloads.json").read_text())
            parts = json.loads((HERE / "parts.json").read_text())
            body.append('<div class="data-files">')
            for name, description, size in items:
                target = "#appendix" if name in parts else f"data/{name}"
                body.append(f'<a href="{target}" data-archive="{name}" download="{name}"><span>{description}</span><small>{size}</small></a>')
            body.append('</div><p id="download-status" role="status"></p>')
        elif block == "[[paths]]":
            body.append('<figure class="fig" id="fig-paths"><h3>Two ways to simulate the drift of SPOT-1249</h3><div id="drift-view"></div><figcaption>' + inline(captions["paths"]) + '</figcaption></figure>')
        elif token:
            name = token[1]
            body.append(
                f'<figure class="fig" id="fig-{name}" data-fig="{name}"><h3>{inline(titles[name])}</h3>'
                f'<div class="fig-body"></div><figcaption>{inline(captions[name])}</figcaption></figure>'
            )
            used.append(name)
        else:
            body.append(f"<p>{inline(block)}</p>")
            for number in re.findall(r"\[\^(\d+)\]", block):
                body.append(
                    f'<aside class="sn" id="note-{number}" role="note"><span class="sn-n">{number}</span> {inline(notes[number])}</aside>'
                )
    if sorted(used) != sorted(titles):
        raise ValueError(f"Figures do not match: {used}")
    if sorted(re.findall(r'\[\^(\d+)\]', "\n".join(blocks))) != sorted(notes):
        raise ValueError("Each note needs one reference")
    version = hashlib.sha256(
        b"".join((SITE / "assets" / name).read_bytes() for name in ["style.css", "data.js", "sea.js", "trials.js", "zone-data.js", "zones.js", "figures.js", "page.js"])
    ).hexdigest()[:8]
    page = (HERE / "template.html").read_text()
    values = dict(title=html.escape(curl(title)), subtitle=html.escape(curl(subtitle)), origin=html.escape(origin.rstrip("/")),
                  version=version, toc="".join(toc), body="\n".join(body), jump=inline(labels["jump"]))
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", value)
    chart = (HERE / "paths.js").read_text().replace("DRIFT_DATA", (HERE / "paths.json").read_text())
    chart += "\n" + (HERE / "downloads.js").read_text().replace("DATA_PARTS", (HERE / "parts.json").read_text())
    page = page.replace("</head>", "<style>" + (HERE / "paths.css").read_text() + "</style></head>")
    page = page.replace("</body>", "<script>" + chart + "</script></body>")
    temp = SITE / "index.tmp"
    temp.write_text(page)
    temp.replace(SITE / "index.html")
    print(len(blocks), "blocks", len(notes), "notes", version)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "https://forecasting-floats.pages.dev")
