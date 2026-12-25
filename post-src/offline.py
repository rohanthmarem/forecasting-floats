import base64
import json
import mimetypes
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "post"
OUT = ROOT / "Forecasting-Floats-Post.html"
SPRITE_PATH = "`assets/img/${name}.webp`"


def data_uri(path):
    mime, _ = mimetypes.guess_type(path.name)
    if path.suffix == ".woff2":
        mime = "font/woff2"
    elif path.suffix == ".webp":
        mime = "image/webp"
    elif path.suffix == ".csv":
        mime = "text/csv"
    elif path.suffix == ".txt":
        mime = "text/plain"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime or 'application/octet-stream'};base64,{encoded}"


def inline_css(css):
    return re.sub(
        r'url\("([^"]+)"\)',
        lambda m: f'url("{data_uri(SITE / "assets" / m.group(1))}")' if (SITE / "assets" / m.group(1)).is_file() else m.group(0),
        css,
    )


def main():
    page = (SITE / "index.html").read_text()
    page = re.sub(r'<link rel="preload"[^>]*>\n?', "", page)
    page = re.sub(
        r'<link rel="icon" type="image/png" href="([^"]+)">',
        lambda m: f'<link rel="icon" type="image/png" href="{data_uri(SITE / m.group(1))}">',
        page,
    )
    page = re.sub(
        r'<link rel="stylesheet" href="assets/style\.css[^"]*">',
        lambda _: "<style>\n" + inline_css((SITE / "assets/style.css").read_text()) + "\n</style>",
        page,
    )
    def replace_script(m):
        src = m.group(1).split("?")[0]
        code = (SITE / src).read_text()
        if src == "assets/figures.js":
            code = code.replace('"assets/img/buoy.webp"', f'"{data_uri(SITE / "assets/img/buoy.webp")}"')
        elif src == "assets/sea.js":
            sprites = {img.stem: data_uri(img) for img in (SITE / "assets/img").glob("*.webp") if f'"{img.stem}"' in code or f"{img.stem}:" in code}
            code = code.replace(SPRITE_PATH, f"({json.dumps(sprites)})[name]")
        elif src in ("assets/trials.js", "assets/zones.js"):
            for res in (SITE / "assets/results").iterdir():
                if res.is_file():
                    code = code.replace(f'"assets/results/{res.name}"', f'"{data_uri(res)}"')
            if src == "assets/trials.js":
                mapping = {res.name: data_uri(res) for res in (SITE / "assets/results").iterdir() if res.is_file()}
                code = code.replace(
                    'href: "assets/results/" + name',
                    f"href: ({json.dumps(mapping)})[name]",
                )
        return "<script>\n" + code + "\n</script>"

    page = re.sub(r'<script src="(assets/[^"]+)"></script>', replace_script, page)
    left = re.findall(r"""["'`]assets/[^"'`]*""", page)
    if left:
        raise ValueError(f"Not embedded: {left}")
    OUT.write_text(page)
    print("wrote", OUT.name, len(page), "bytes")


if __name__ == "__main__":
    main()
