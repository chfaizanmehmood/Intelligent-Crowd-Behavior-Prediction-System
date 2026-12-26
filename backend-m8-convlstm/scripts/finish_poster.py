"""Poster v6: takes the hand-formatted poster (…_final.pptx), writes the introduction as a paragraph, and adds the
project logo and two pictures of the website. The input file is never changed.

  D:\\ICBPS\\tmp\\posterenv\\Scripts\\python.exe backend-m8-convlstm\\scripts\\finish_poster.py
"""
import copy
import math
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "report" / "ICBPS_Open_House_Poster_final.pptx", ROOT / "report" / "ICBPS_Open_House_Poster_v6.pptx"
ASSETS = ROOT / "report" / "poster_assets"
NAVY, BLUE, SKY, WHITE = "14213D", "2F5BEA", "38BDF8", "FFFFFF"

INTRO = ("Crowd surveillance today is mostly reactive: an operator has to notice trouble while watching many screens, yet panic or "
         "crushing can develop within seconds. ICBPS gives operators an automatic, group-level view of the crowd and an early "
         "warning when a situation starts to become risky. It looks for signs such as sudden acceleration, stop-and-go movement, "
         "opposing flows and density build-up. Operators upload recorded video, review the results and receive alerts through a web "
         "dashboard, while administrators manage user access and review the activity log.")
RESULTS = ("For every analysed video the operator sees the number of people (Figure 2), a density heatmap, the movement of the crowd and a crowd "
           "level for each moment, with an alert whenever the level rises. The dashboard also shows the level expected a "
           "few seconds ahead (Figure 3).")
CAP2 = "The ICBPS website: the sign-in page (left) and the analysis result with the number of people over time (right)."

# ---------------------------------------------------------------- logo, drawn in a 100 x 100 square
def person(cx, top, w, h):
    """Shoulders: a half ellipse on top, straight sides, flat bottom."""
    r = h * 0.72
    arc = [(cx - w / 2 * math.cos(a), top + r - r * math.sin(a)) for a in (math.pi * k / 40 for k in range(41))]
    return arc + [(cx + w / 2, top + h), (cx - w / 2, top + h)]


def rise(x):          # the crowd level: calm, then going up
    return 38 - 15 / (1 + math.exp(-(x - 46) / 5.5))


LOGO = [("dot", 50, 50, 50, WHITE), ("ring", 50, 50, 46.5, BLUE, 1.4),
        ("dot", 29, 51, 5.4, NAVY), ("area", person(29, 58, 20, 13), NAVY), ("dot", 71, 51, 5.4, NAVY), ("area", person(71, 58, 20, 13), NAVY),
        ("area", person(50, 54.5, 28, 18.5), WHITE), ("dot", 50, 46.5, 8.2, WHITE), ("dot", 50, 46.5, 6.6, BLUE), ("area", person(50, 56, 25, 15), BLUE),
        ("line", [(x, rise(x)) for x in range(19, 57)], BLUE, 3), ("dot", 61.5, 22.4, 1.7, SKY), ("dot", 67, 21.4, 1.7, SKY),
        ("dot", 75, 20.4, 4.4, SKY), ("dot", 75, 20.4, 2, WHITE)]


def logo_svg():
    out = []
    for kind, *a in LOGO:
        if kind == "dot": out.append(f'<circle cx="{a[0]}" cy="{a[1]}" r="{a[2]}" fill="#{a[3]}"/>')
        if kind == "ring": out.append(f'<circle cx="{a[0]}" cy="{a[1]}" r="{a[2]}" fill="none" stroke="#{a[3]}" stroke-width="{a[4]}"/>')
        if kind == "area": out.append(f'<polygon points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in a[0])}" fill="#{a[1]}"/>')
        if kind == "line": out.append(f'<polyline points="{" ".join(f"{x:.2f},{y:.2f}" for x, y in a[0])}" fill="none" stroke="#{a[1]}" stroke-width="{a[2]}" stroke-linecap="round" stroke-linejoin="round"/>')
    out.append(f'<text x="50" y="87" text-anchor="middle" font-family="Calibri" font-weight="700" font-size="17" letter-spacing="0.6" fill="#{NAVY}">ICBPS</text>')
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">' + "".join(out) + "</svg>"


def rgb(h): return RGBColor.from_string(h)


def paint(shape, fill=None, line=None, width=0.0):
    shape.shadow.inherit = False
    if fill: shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill)
    else: shape.fill.background()
    if line: shape.line.color.rgb = rgb(line); shape.line.width = Pt(width)
    else: shape.line.fill.background()


def draw_logo(slide, left, top, size):
    group = slide.shapes.add_group_shape(); group.name = "ICBPS logo"
    u = size / 100
    at = lambda x, y: (Inches(left + x * u), Inches(top + y * u))
    for kind, *a in LOGO:
        if kind in ("dot", "ring"):
            s = group.shapes.add_shape(MSO_SHAPE.OVAL, *at(a[0] - a[2], a[1] - a[2]), Inches(2 * a[2] * u), Inches(2 * a[2] * u))
            paint(s, a[3]) if kind == "dot" else paint(s, None, a[3], a[4] * u * 72)
        else:
            pts = [at(x, y) for x, y in a[0]]
            b = group.shapes.build_freeform(*pts[0], scale=1.0); b.add_line_segments(pts[1:], close=kind == "area"); s = b.convert_to_shape()
            if kind == "area": paint(s, a[1])
            else: paint(s, None, a[1], a[2] * u * 72); s.line._get_or_add_ln().set("cap", "rnd")
    t = group.shapes.add_textbox(*at(15, 72), Inches(70 * u), Inches(18 * u)); f = t.text_frame
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.vertical_anchor = MSO_ANCHOR.MIDDLE; f.word_wrap = False
    p = f.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = "ICBPS"
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(round(17 * u * 72)), True, "Calibri", rgb(NAVY)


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
    draw_logo(slide, 9.52, 0.415, 1.85)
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
    put(find("Results"), 15.70); put(results, 16.17)
    # ---- the three label boxes make room for two pictures of the website
    for s in S:
        if 18.8 <= inch(s.top) <= 18.95 and not s.name.startswith("CustomShape"): s._element.getparent().remove(s._element)
    w, h, top = 5.11, 5.11 / 1.7, 17.41
    for left, name, alt in ((0.78, "screen_sign_in.png", "Sign-in page of the ICBPS website"), (6.11, "screen_analysis.png", "Analysis result: people over time")):
        pic = slide.shapes.add_picture(str(ASSETS / name), Inches(left), Inches(top), Inches(w), Inches(h))
        pic.name = alt; pic._element.nvPicPr.cNvPr.set("descr", alt); pic.line.color.rgb = rgb("8FA3C8"); pic.line.width = Pt(1)
    old = find("Figure 2.")
    new = copy.deepcopy(old._element); old._element.addnext(new)
    cap2 = next(s for s in slide.shapes if s._element is new); cap2.text_frame.paragraphs[0].runs[-1].text = CAP2; put(cap2, top + h + 0.05)
    new.nvSpPr.cNvPr.set("id", str(max(int(e.get("id")) for e in slide.shapes._spTree.iter(qn("p:cNvPr"))) + 1))
    old.text_frame.paragraphs[0].runs[0].text = "Figure 3. "
    # ---- the timeline: lower, and the names of the levels stand beside the bands so the curve does not cross them
    T0, T1 = 19.79, 20.92
    def fy(y):
        if y <= 19.99: return T1 + (y - T0) * 0.75
        if y <= 21.69: return T1 + 0.15 + (y - 19.99) * 0.68
        return T1 + 0.15 + 1.156 + (y - 21.69) * 0.93
    fx = lambda x: 2.15 + (x - 1.33) * (10.87 - 2.15) / 9.54
    for s in S:
        if s._element.getparent() is None or s.name.startswith("CustomShape"): continue
        l, t, wd, ht = (inch(v) for v in (s.left, s.top, s.width, s.height))
        if not 19.7 <= t < 22.5: continue
        text = s.text_frame.text if s.has_text_frame else ""
        if s.name.startswith("Rounded"): put(s, T1, 2.08)
        elif text in ("Safe", "Warning", "Dangerous"):
            band = {"Dangerous": (19.99, 20.67), "Warning": (20.67, 21.18), "Safe": (21.18, 21.69)}[text]
            s.left, s.width = Inches(0.88), Inches(1.2); put(s, (fy(band[0]) + fy(band[1])) / 2 - ht / 2); s.text_frame.paragraphs[0].alignment = PP_ALIGN.RIGHT
        elif t >= 21.75 or text == "" and s.name.startswith("TextBox"):       # captions under the plot
            if "alert" in text: s.left = Inches(fx(l + wd / 2) - wd / 2)
            elif text == "Time": s.left = Inches(2.15)
            put(s, fy(t))
        elif s.name.startswith("Oval"):
            s.left = Inches(fx(l + wd / 2) - wd / 2); put(s, fy(t + ht / 2) - ht / 2)
        else:
            s.left, s.width = Inches(fx(l)), Inches(fx(l + wd) - fx(l)); b = fy(t + ht); put(s, fy(t), b - fy(t))
    put(old, 23.05)
    for name in ("Discussion", "Conclusion"): put(find(name), 23.56)
    for name in ("Privacy by design", "ICBPS brings"): put(find(name), 24.03, 3.24)
    # ---- references: smaller, so that they end on the page
    put(find("References"), 27.50)
    for start in ("[1]", "[4]"):
        s = find(start); put(s, 28.22, 1.62)
        for p in s.text_frame.paragraphs:
            for r in p.runs: r.font.size = Pt(14)
    prs.save(OUT)
    (ASSETS / "icbps_logo.svg").write_text(logo_svg(), encoding="utf-8")
    print("saved", OUT)


main()
