"""The ICBPS logo (dome camera watching a crowd, solid line = movement now, dashed line = prediction), redrawn as vector
shapes from the design chosen by the project leader, in the project's colours. Writes SVG and PNG files to report/logo.

  D:\\ICBPS\\tmp\\posterenv\\Scripts\\python.exe backend-m8-convlstm\\scripts\\make_logo.py      (needs Chrome for the PNG files)
"""
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "logo"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
# name: camera and letters, crowd, front person, beam, arrows, lens fill, background (only for the square version)
THEMES = {
    "navy": dict(ink="#FFFFFF", crowd="#7CB8EE", front="#D6EEFF", beam="#38BDF8", arrow="#38BDF8", lens="#1B4B86", back="#0B1530"),
    "poster": dict(ink="#FFFFFF", crowd="#CFE6FA", front="#FFFFFF", beam="#FFFFFF", arrow="#FFFFFF", lens="#1F5A94", back="#2E75B6"),
    "white": dict(ink="#0B1530", crowd="#5B82EE", front="#0B1530", beam="#2F5BEA", arrow="#2F5BEA", lens="#CFE0FF", back="#FFFFFF"),
}
# the crowd behind: (x, y, radius), far rows are smaller and fainter
ROWS = [(454, 7.5, .55, (435, 486, 538, 589)), (470, 9, .62, (407, 459, 512, 564, 614)), (489, 10, .7, (382, 434, 485, 538, 588, 633)),
        (518, 11.5, .8, (353, 409, 670)), (549, 13, .9, (328, 376, 431, 540, 593, 647, 694))]
FRONT = [(301, 573, 622, 48), (350, 578, 632, 48), (404, 577, 631, 48), (620, 577, 631, 48), (673, 578, 632, 48), (722, 573, 622, 48), (458, 580, 638, 54), (566, 580, 638, 54)]
SOLID, DASH = "M476 558 C520 490 560 515 612 485 C655 458 668 408 738 408", "M400 553 C430 512 480 498 530 512 C590 530 625 520 660 497 C690 478 715 477 786 477"


def bust(x, head, base, w):
    r = w * .34; top = head + r + 5
    return f'<circle cx="{x}" cy="{head}" r="{r:.1f}"/><path d="M{x - w / 2} {base - 7} V{top + 17} q0 -17 17 -17 H{x + w / 2 - 17} q17 0 17 17 V{base - 7} q0 7 -7 7 H{x - w / 2 + 7} q-7 0 -7 -7 Z"/>'


def logo(theme, subtitle=False, square=False):
    c = THEMES[theme]; line = f'fill="none" stroke="{c["ink"]}" stroke-width="9" stroke-linejoin="round" stroke-linecap="round"'
    bottom = 830 if subtitle else 800
    box = "38 38 948 948" if square else f"212 196 600 {bottom - 196}"
    gap = lambda d, w: f'<path d="{d}" stroke="#000" stroke-width="{w}" fill="none"/>'
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}"><title>ICBPS</title><defs>'
         f'<linearGradient id="b" x1="0" y1="340" x2="0" y2="600" gradientUnits="userSpaceOnUse"><stop offset="0" stop-color="{c["beam"]}" stop-opacity=".5"/><stop offset="1" stop-color="{c["beam"]}" stop-opacity="0"/></linearGradient>'
         f'<mask id="m" maskUnits="userSpaceOnUse" x="200" y="190" width="620" height="640"><rect x="200" y="190" width="620" height="640" fill="#fff"/>{gap(SOLID, 25)}{gap(DASH, 13)}</mask>'
         f'<mask id="f" maskUnits="userSpaceOnUse" x="200" y="190" width="620" height="640"><rect x="200" y="190" width="620" height="640" fill="#fff"/><g fill="#000" stroke="#000" stroke-width="9">{bust(512, 585, 648, 64)}</g></mask></defs>']
    if square: s.append(f'<rect x="38" y="38" width="948" height="948" fill="{c["back"]}"/>')
    # beam: edges start at the lens and stop at the dome, as if seen through glass
    s.append('<path d="M480 330 L226 600 H798 L544 330 Z" fill="url(#b)"/>')
    s.append(f'<g mask="url(#m)"><path d="M474 336 L226 600 M550 336 L798 600" stroke="{c["beam"]}" stroke-opacity=".75" stroke-width="8" fill="none"/>')
    for y, r, a, xs in ROWS: s.append(f'<g fill="{c["crowd"]}" fill-opacity="{a}">' + "".join(f'<circle cx="{x}" cy="{y}" r="{r}"/>' for x in xs) + "</g>")
    s.append("</g>")
    s.append(f'<g fill="{c["crowd"]}" mask="url(#f)">' + "".join(bust(*f) for f in FRONT) + f'</g><g fill="{c["front"]}">{bust(512, 585, 648, 64)}</g>')
    # arrows: solid = movement now, dashed = where it is going
    s.append(f'<path d="{SOLID}" stroke="{c["arrow"]}" stroke-width="10" fill="none"/><path d="M735 390 L766 408 L735 426 Z" fill="{c["arrow"]}"/>')
    s.append(f'<path d="{DASH}" stroke="{c["arrow"]}" stroke-width="4.5" stroke-dasharray="9 6" fill="none"/><path d="M779 466 L794 477 L779 488" stroke="{c["arrow"]}" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
    # dome camera
    s.append(f'<g {line}><path d="M399 234 C399 201 625 201 625 234 V278 Q625 292 604 303 C600 276 424 276 420 303 Q399 292 399 278 Z"/><path d="M399 278 C404 248 620 248 625 278"/><path d="M420 303 V314 A92 92 0 0 0 604 314 V303"/></g>')
    s.append(f'<circle cx="512" cy="342" r="35" fill="{c["lens"]}" stroke="{c["crowd"]}" stroke-width="9"/><path d="M495 339 Q497 326 509 325" stroke="{c["ink"]}" stroke-width="9" stroke-linecap="round" fill="none"/><path d="M520 357 Q526 355 527 350" stroke="{c["ink"]}" stroke-width="6" stroke-linecap="round" fill="none"/>')
    # letters: Bahnschrift, turned into the picture when the PNG is made
    s.append(f'<text x="512" y="788" text-anchor="middle" textLength="410" lengthAdjust="spacing" font-family="Bahnschrift, Calibri" font-weight="700" font-size="116" fill="{c["ink"]}">ICBPS</text>')
    if subtitle: s.append(f'<text x="512" y="820" text-anchor="middle" textLength="410" font-family="Bahnschrift, Calibri" font-weight="400" font-size="17.5" fill="{c["crowd"]}">INTELLIGENT CROWD BEHAVIOR PREDICTION SYSTEM</text>')
    return "".join(s) + "</svg>"


def png(svg, path, width):
    x, y, w, h = map(float, re.search(r'viewBox="([^"]+)"', svg)[1].split()); height = round(width * h / w)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "p.html"
        page.write_text("<meta charset=utf-8><style>body{margin:0}svg{display:block}</style>" + svg.replace("<svg", f'<svg width="{width}" height="{height}"', 1), encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", f"--user-data-dir={tmp}\\c", "--default-background-color=00000000",
                        f"--window-size={width},{height}", f"--screenshot={path}", page.as_uri()], capture_output=True, check=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, args in {"icbps_logo_navy_square": ("navy", True, True), "icbps_logo_for_white": ("white", True), "icbps_logo_for_dark": ("navy", True), "icbps_logo_poster": ("poster",)}.items():
        svg = logo(*args); (OUT / f"{name}.svg").write_text(svg, encoding="utf-8"); png(svg, OUT / f"{name}.png", 1600)
    print("saved to", OUT)
