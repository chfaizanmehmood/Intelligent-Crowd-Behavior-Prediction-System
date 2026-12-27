"""Poster v8: takes the hand-formatted poster (…_final.pptx), writes the introduction as a paragraph, and adds the
project logo and two pictures of the website. The input file is never changed.

  D:\\ICBPS\\tmp\\posterenv\\Scripts\\python.exe backend-m8-convlstm\\scripts\\finish_poster.py
"""
import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / "report" / "ICBPS_Open_House_Poster_final.pptx", ROOT / "report" / "ICBPS_Open_House_Poster_v8.pptx"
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
REF7 = "[7] H. Rabiee et al., “Novel Dataset for Fine-Grained Abnormal Behavior Understanding in Crowd,” AVSS, 2016."
CAP2 = ("The ICBPS website on one camera: people walk and stand, so the level is Safe (left); people suddenly run, so the level is "
        "Warning now and Dangerous next (right). Staged scene from the Motion Emotion Dataset [7].")


def rgb(h): return RGBColor.from_string(h)


def paint(shape, fill=None, line=None, width=0.0):
    shape.shadow.inherit = False
    if fill: shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill)
    else: shape.fill.background()
    if line: shape.line.color.rgb = rgb(line); shape.line.width = Pt(width)
    else: shape.line.fill.background()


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
    logo = slide.shapes.add_picture(str(ROOT / "report" / "logo" / "icbps_logo_poster.png"), Inches(9.36), Inches(0.3), width=Inches(2.16))
    logo.name = "ICBPS logo"; logo._element.nvPicPr.cNvPr.set("descr", "ICBPS logo: a dome camera watching a crowd, with arrows for movement and prediction")
    # ---- text
    intro = find("Problem."); one_paragraph(intro, INTRO)
    results = find("What ICBPS delivers"); one_paragraph(results, RESULTS)
    # ---- new positions, top to bottom
    put(find("Introduction"), 7.13); put(intro, 7.60, 1.92)
    put(find("Methods and Materials"), 9.85); put(find("ICBPS turns"), 10.32)
    row1, row2 = (13.2, 14.6), (14.9, 16.4)
    for s in S:
        y = inch(s.top)
        if s.name.startswith("CustomShape"): continue
        if row1[0] <= y < row1[1]: put(s, y - 0.76)
        elif s.name.startswith("Down Arrow"): put(s, 13.87, 0.32)
        elif row2[0] <= y < row2[1]:
            put(s, y - 0.87 - (0.06 if "Left Arrow" in s.name else 0), 1.08 if s.name.startswith("Rounded") else None)
    fig1 = find("Figure 1."); put(fig1, 15.39)
    put(find("Results"), 16.10); put(results, 16.57)
    # ---- the three label boxes and the drawn timeline make room for two real moments on the website
    old = find("Figure 2.")
    for s in S:
        if 18.7 <= inch(s.top) < 22.68 and not s.name.startswith("CustomShape") and s is not old: s._element.getparent().remove(s._element)
    top, w = 17.86, 5.1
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
    for name in ("Discussion", "Conclusion"): put(find(name), 23.08)
    for name in ("Privacy by design", "ICBPS brings"): put(find(name), 23.55, 3.26)
    # ---- references: smaller, so that they end on the page
    put(find("References"), 27.38)
    right = find("[4]"); last = right.text_frame.paragraphs[-1]._p; new = copy.deepcopy(last); last.addnext(new)
    p = right.text_frame.paragraphs[-1]
    for r in p.runs[1:]: r._r.getparent().remove(r._r)
    p.runs[0].text = REF7
    for start in ("[1]", "[4]"):
        s = find(start); put(s, 28.16, 1.72)
        for p in s.text_frame.paragraphs:
            for r in p.runs: r.font.size = Pt(12.5)
    prs.save(OUT)
    print("saved", OUT)


main()
