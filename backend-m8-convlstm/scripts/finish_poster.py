"""Poster v7: takes the hand-formatted poster (…_final.pptx), writes the introduction as a paragraph, and adds the
project logo and two pictures of the website. The input file is never changed.

  D:\\ICBPS\\tmp\\posterenv\\Scripts\\python.exe backend-m8-convlstm\\scripts\\finish_poster.py
"""
import math
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "report" / "ICBPS_Open_House_Poster_final.pptx", ROOT / "report" / "ICBPS_Open_House_Poster_v7.pptx"
ASSETS = ROOT / "report" / "poster_assets"
NAVY, WHITE = "14213D", "FFFFFF"

INTRO = ("Crowd surveillance today is mostly reactive: an operator has to notice trouble while watching many screens, yet panic or "
         "crushing can develop within seconds. ICBPS gives operators an automatic, group-level view of the crowd and an early "
         "warning when a situation starts to become risky. It looks for signs such as sudden acceleration, stop-and-go movement, "
         "opposing flows and density build-up. Operators upload recorded video, review the results and receive alerts through a web "
         "dashboard, while administrators manage user access and review the activity log.")
RESULTS = ("For every analysed video the operator sees the people found, a density heatmap, the movement of the crowd and the crowd level: "
           "the level now and the level coming up. When the level rises, an alert is raised and the website shows what staff can do "
           "(Figure 2).")
CAP2 = ("The ICBPS website on one camera: people sit and stroll, so the level is Safe (left); people suddenly run, so the level is "
        "Warning now and Dangerous next (right). Footage: EarthCam.")

# ---------------------------------------------------------------- logo, drawn in a 100 x 100 square, in ONE colour
def person(cx, base, w, down=0):
    """Head and shoulders standing on `base`: returns the head (x, y, r) and the outline of the shoulders (`down`: hidden behind the next row)."""
    h, r = w * 0.60, w / 2
    arc = [(cx - r * math.cos(a), base - h * math.sin(a)) for a in (math.pi * k / 36 for k in range(37))]
    if down: arc += [(cx + r, base + down), (cx - r, base + down)]
    return (cx, base - h - w * 0.25, w * 0.255), arc


def turned(pts, cx, cy, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in pts]


def rounded(x0, y0, x1, y1, r):
    out = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        out += [(cx + r * math.cos(math.radians(a0 + 9 * k)), cy + r * math.sin(math.radians(a0 + 9 * k))) for k in range(11)]
    return out


CAM = (36, 19, 25)          # centre and tilt of the camera
LOGO = [("beam", [(56.5, 23.5), (86, 64), (18, 64), (50.5, 34.5)])]                          # what the camera sees
LOGO += [("area", rounded(4, 4, 10, 33, 1.6)), ("area", [(9, 15), (20, 15), (20, 21), (9, 21)])]   # wall plate and arm
LOGO += [("area", turned(rounded(-21, -10.5, 15, 10.5, 4), *CAM)), ("area", turned(rounded(17.5, -8, 24, 8, 1.8), *CAM))]   # body, lens
for base, w, xs, down in ((75, 17, (24, 41.3, 58.7, 76), 7), (90, 21, (12, 31, 50, 69, 88), 0)):         # the crowd, back row first
    for x in xs:
        LOGO += [("person", *person(x, base, w, down))]


def logo_svg(ink, paper):
    pts = lambda p: " ".join(f"{x:.2f},{y:.2f}" for x, y in p)
    out = []
    for kind, *a in LOGO:
        if kind == "beam": out.append(f'<polygon points="{pts(a[0])}" fill="{ink}" opacity="0.28"/>')
        if kind == "area": out.append(f'<polygon points="{pts(a[0])}" fill="{ink}"/>')
        if kind == "person":
            (x, y, r), body = a
            out.append(f'<g fill="{ink}" stroke="{paper}" stroke-width="1.6"><polygon points="{pts(body)}"/><circle cx="{x}" cy="{y:.2f}" r="{r:.2f}"/></g>')
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 94">' + "".join(out) + "</svg>"


def rgb(h): return RGBColor.from_string(h)


def paint(shape, fill=None, line=None, width=0.0):
    shape.shadow.inherit = False
    if fill: shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill)
    else: shape.fill.background()
    if line: shape.line.color.rgb = rgb(line); shape.line.width = Pt(width)
    else: shape.line.fill.background()


def draw_logo(slide, left, top, width):
    """White on the poster's own blue header. Everything is a normal shape, so it can be edited or recoloured."""
    group = slide.shapes.add_group_shape(); group.name = "ICBPS logo"
    u = width / 100
    at = lambda x, y: (Inches(left + x * u), Inches(top + y * u))

    def finish(s, paper):
        paint(s, WHITE)
        if paper:                    # a thin line in the header colour keeps the people apart
            s.line.color.theme_color, s.line.color.brightness, s.line.width = MSO_THEME_COLOR.ACCENT_1, -0.25, Pt(1.6 * u * 72)
        return s

    def outline(pts, paper=False):
        p = [at(x, y) for x, y in pts]
        b = group.shapes.build_freeform(*p[0], scale=1.0); b.add_line_segments(p[1:], close=True)
        return finish(b.convert_to_shape(), paper)

    for kind, *a in LOGO:
        s = outline(a[-1], kind == "person")
        if kind == "beam":
            c = s.fill._xPr.find(qn("a:solidFill"))[0]; c.append(c.makeelement(qn("a:alpha"), {"val": "28000"}))
        if kind == "person":
            x, y, r = a[0]
            finish(group.shapes.add_shape(MSO_SHAPE.OVAL, *at(x - r, y - r), Inches(2 * r * u), Inches(2 * r * u)), True)
    t = group.shapes.add_textbox(*at(0, 93), Inches(100 * u), Inches(27 * u)); t.name = "ICBPS"; f = t.text_frame
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.vertical_anchor = MSO_ANCHOR.MIDDLE; f.word_wrap = False
    p = f.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = "ICBPS"
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(26), True, "Calibri", rgb(WHITE); r._r.get_or_add_rPr().set("spc", "300")


def one_paragraph(shape, text):
    """Keep the first paragraph and its formatting, with this text; remove the others."""
    body = shape.text_frame._txBody; ps = body.findall(qn("a:p"))
    for p in ps[1:]: body.remove(p)
    runs = shape.text_frame.paragraphs[0].runs
    for r in runs[:-1]: r._r.getparent().remove(r._r)      # the last run is the normal, not bold, one
    runs[-1].text = text


def put(s, top, height=None):
    s.top = Inches(top)
    if height is not None: s.height = Inches(height)


def main():
    prs = Presentation(SRC); slide = prs.slides[0]; S = list(slide.shapes)
    inch = lambda v: v / 914400
    find = lambda start: next(s for s in S if s.has_text_frame and s.text_frame.text.startswith(start))
    # ---- header: the title keeps its two lines, the logo mirrors the university logo on the right
    find("Intelligent Crowd").width = Inches(6.45)
    draw_logo(slide, 9.62, 0.33, 1.78)
    # ---- text
    intro = find("Problem."); one_paragraph(intro, INTRO)
    results = find("What ICBPS delivers"); one_paragraph(results, RESULTS)
    # ---- new positions, top to bottom
    put(find("Introduction"), 7.04); put(intro, 7.51, 1.92)
    put(find("Methods and Materials"), 9.67); put(find("ICBPS turns"), 10.14)
    row1, row2 = (13.2, 14.6), (14.9, 16.4)
    for s in S:
        y = inch(s.top)
        if s.name.startswith("CustomShape"): continue
        if row1[0] <= y < row1[1]: put(s, y - 0.98)
        elif s.name.startswith("Down Arrow"): put(s, 13.65, 0.32)
        elif row2[0] <= y < row2[1]:
            put(s, y - 1.09 - (0.06 if "Left Arrow" in s.name else 0), 1.08 if s.name.startswith("Rounded") else None)
    fig1 = find("Figure 1."); put(fig1, 15.17)
    put(find("Results"), 15.76); put(results, 16.23)
    # ---- the three label boxes and the drawn timeline make room for two real moments on the website
    old = find("Figure 2.")
    for s in S:
        if 18.7 <= inch(s.top) < 22.68 and not s.name.startswith("CustomShape") and s is not old: s._element.getparent().remove(s._element)
    top, w = 17.52, 5.1
    for left, name, title, colour in ((0.78, "screen_normal.png", "Normal crowd", "0D8A60"), (6.12, "screen_abnormal.png", "Abnormal movement", "C26504")):
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(0.36)); paint(bar, colour); bar.name = title
        f = bar.text_frame; f.margin_top = f.margin_bottom = 0; f.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = f.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = title
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(16), True, "Calibri", rgb(WHITE)
        pic = slide.shapes.add_picture(str(ASSETS / name), Inches(left), Inches(top + 0.36), width=Inches(w))
        pic.name = "Website: " + title; pic._element.nvPicPr.cNvPr.set("descr", "Risk and alerts screen: " + title); pic.line.color.rgb = rgb(colour); pic.line.width = Pt(1.5)
        end = top + 0.36 + inch(pic.height)
    old.text_frame.paragraphs[0].runs[-1].text = CAP2; put(old, end + 0.06, 0.48)
    print("figure 2 ends at", round(end, 2))
    for name in ("Discussion", "Conclusion"): put(find(name), 23.47)
    for name in ("Privacy by design", "ICBPS brings"): put(find(name), 23.94, 3.26)
    # ---- references: smaller, so that they end on the page
    put(find("References"), 27.50)
    for start in ("[1]", "[4]"):
        s = find(start); put(s, 28.22, 1.62)
        for p in s.text_frame.paragraphs:
            for r in p.runs: r.font.size = Pt(14)
    prs.save(OUT)
    for name, ink, paper in (("icbps_logo_navy.svg", "#" + NAVY, "#FFFFFF"), ("icbps_logo_white.svg", "#FFFFFF", "#2E75B6")):
        (ASSETS / name).write_text(logo_svg(ink, paper), encoding="utf-8")
    print("saved", OUT)


main()
