"""Build the open-house poster from the template (run with the poster venv that has python-pptx).

Keeps the template's title, members, group id, advisor and logo. Replaces the placeholder text, the stock
photos and the sample chart. All numbers come from files in evidence\\ (see the comments on RESULTS).
"""
import copy
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "report" / "Open House-Standee-Template-24x60 (1).pptx"
OUT = ROOT / "report" / "ICBPS_Open_House_Poster_v3.pptx"
ASSETS = ROOT / "report" / "poster_assets"
NAVY, BLUE, GREY, LIGHT = RGBColor(0x14, 0x21, 0x3D), RGBColor(0x2F, 0x5B, 0xEA), RGBColor(0x5B, 0x65, 0x73), RGBColor(0xEE, 0xF2, 0xF8)
PALE, EDGE, SOFT_NAVY = RGBColor(0xD6, 0xDF, 0xF5), RGBColor(0xD5, 0xDD, 0xEC), RGBColor(0x8F, 0xA3, 0xC8)
FONT = ImageFont.truetype("C:/Windows/Fonts/calibri.ttf", 100)
BOLD = ImageFont.truetype("C:/Windows/Fonts/calibrib.ttf", 100)
W = 10.44          # full text width (inches)
MARGIN = 0.15      # shape inset used for body boxes

# ---- text ---------------------------------------------------------------------------------------------------------
ABSTRACT = [
    ("", "Crowded places such as railway stations, malls and event grounds need to spot trouble early, but most camera systems only "
         "help after an incident has happened. The Intelligent Crowd Behaviour Prediction System (ICBPS) analyses recorded video of a "
         "crowd, measures how dense it is and how it moves, and flags abnormal behaviour such as sudden acceleration, stop-and-go "
         "movement, opposing flows and density build-up. A ConvLSTM [3] deep-learning model learns the spatiotemporal patterns of crowd "
         "movement and classifies the situation as Safe, Warning or Dangerous, so that operators receive alerts through a web "
         "dashboard. ICBPS analyses the crowd as a group: no faces, identities or individual tracks are used.")]
INTRO = [
    ("Problem. ", "Surveillance cameras are mostly reactive. An operator has to notice trouble while watching many screens, and panic "
                  "or crushing can develop within seconds."),
    ("Aim. ", "Give operators an automatic, group-level view of the crowd, with an early warning when a situation starts to become risky."),
    ("What the system looks for. ", "Sudden acceleration, stop-and-go movement, opposing flows and density build-up in the crowd."),
    ("Users. ", "Operators upload video, review results and receive alerts. Administrators manage access and review the activity log.")]
METHODS = [
    ("", "ICBPS turns a recorded video into a crowd level in seven stages (Figure 1). People are detected frame by frame with YOLOv8 "
         "[1], [2] only to measure crowd density on a fixed grid; no one is identified or followed. Optical flow [4] measures movement "
         "on the same grid. Rule-based indicators and the ConvLSTM model [3] work on these density and movement maps. A FastAPI [6] "
         "backend serves the results to a React dashboard with secure login, alerts and an activity log, supported by a PostgreSQL "
         "database. The system is written in Python with PyTorch [5] and OpenCV.")]
RESULTS = [
    ("What ICBPS delivers. ", "For every analysed video the operator sees the number of people, a density heatmap, the movement of the "
     "crowd and a crowd level for each moment, with an alert whenever the level rises. The dashboard also shows the level expected a "
     "few seconds ahead (Figure 2).")]
DISCUSSION = [
    ("Privacy by design. ", "The crowd is analysed as a group. No faces, identities or individual tracks are stored."),
    ("Rules and learning together. ", "Transparent rules say what is happening; the ConvLSTM learns how crowd movement develops over time."),
    ("Ordinary hardware. ", "The whole pipeline runs on a standard laptop processor."),
    ("Modular and tested. ", "Every stage is a separate module with its own automated tests, so parts can be improved or replaced independently.")]
CONCLUSION = [
    ("", "ICBPS brings video analysis, crowd-behaviour understanding, prediction and alerting together in one web-based system for "
         "crowd safety."),
    ("Outcome. ", "An operator uploads a recorded video, follows the crowd level as the analysis runs, and receives an alert when a "
                  "situation turns risky."),
    ("Future directions. ", "Live camera streams, real-world density calibration and training on larger and more varied crowd datasets.")]
REFS_LEFT = [
    "[1] J. Redmon et al., “You Only Look Once: Unified, Real-Time Object Detection,” CVPR, 2016.",
    "[2] G. Jocher et al., “Ultralytics YOLOv8,” 2023.",
    "[3] X. Shi et al., “Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting,” NeurIPS, 2015."]
REFS_RIGHT = [
    "[4] G. Farnebäck, “Two-Frame Motion Estimation Based on Polynomial Expansion,” SCIA, 2003.",
    "[5] A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” NeurIPS, 2019.",
    "[6] S. Ramírez, “FastAPI,” 2018–present, fastapi.tiangolo.com."]
STAGES = [("Video Ingestion & Validation", "upload, check, sample frames"), ("YOLOv8 Person Detection", "people found in each frame"),
          ("Spatial Density Mapping", "fixed-grid crowd density"), ("Optical Flow Motion Analysis", "crowd movement field"),
          ("Behaviour Rule Engine", "abnormal-movement indicators"), ("ConvLSTM Spatiotemporal Predictor", "learns how movement develops"),
          ("Risk Classification & Alerting", "Safe, Warning or Dangerous")]
TILES = ["People counted at every moment", "Density heatmap and crowd movement", "Crowd level now and ahead, with alerts"]
SAFE_C, WARN_C, DANGER_C = RGBColor(0x2A, 0x9D, 0x8F), RGBColor(0xC9, 0x9A, 0x2E), RGBColor(0xD2, 0x5A, 0x3F)
SAFE_BG, WARN_BG, DANGER_BG = RGBColor(0xE4, 0xF3, 0xF1), RGBColor(0xFA, 0xF1, 0xD9), RGBColor(0xFB, 0xE6, 0xE0)
CAPTIONS = {"fig1": ("Figure 1. ", "From recorded video to crowd level and alert: the ICBPS analysis pipeline."),
            "fig2": ("Figure 2. ", "Illustration of the crowd-level timeline: current level, level expected a few seconds ahead, and the alerts raised.")}


# ---- measuring ----------------------------------------------------------------------------------------------------
def lines_needed(text, width_in, pt, bold=False):
    font = BOLD if bold else FONT
    max_w = width_in * 72
    n, line = 1, ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if font.getlength(trial) * pt / 100 <= max_w:
            line = trial
        else:
            n, line = n + 1, word
    return n


def para_height(runs, width_in, pt):
    """Height (inches) of one paragraph made of (lead, text) runs, using bold for the lead."""
    lead, text = runs
    full = (lead + text)
    # measure with the bold lead as part of the line (slightly pessimistic)
    return lines_needed(full, width_in - 2 * MARGIN, pt, bold=bool(lead)) * pt * 1.2 / 72


def block_height(paragraphs, width_in, pt, gap=0.07):
    return sum(para_height(p, width_in, pt) for p in paragraphs) + gap * (len(paragraphs) - 1) + 2 * MARGIN


# ---- editing helpers ----------------------------------------------------------------------------------------------
def place(shape, left, top, width, height):
    shape.left, shape.top, shape.width, shape.height = Inches(left), Inches(top), Inches(width), Inches(height)


def fill_body(shape, paragraphs, pt, gap=0.07):
    """Replace the text of a body shape with (bold lead, text) paragraphs in Calibri `pt`."""
    tf = shape.text_frame
    tf.auto_size = None
    from pptx.enum.text import MSO_AUTO_SIZE
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.word_wrap = True
    for extra in list(tf.paragraphs)[1:]:
        extra._p.getparent().remove(extra._p)
    first = tf.paragraphs[0]
    for r in list(first.runs):
        r._r.getparent().remove(r._r)
    for k, (lead, text) in enumerate(paragraphs):
        para = first if k == 0 else tf.add_paragraph()
        para.alignment = PP_ALIGN.LEFT
        para.space_before = Pt(0 if k == 0 else gap * 72)
        for part, bold in ((lead, True), (text, False)):
            if part:
                run = para.add_run(); run.text = part
                run.font.size, run.font.name, run.font.bold = Pt(pt), "Calibri", bold


def set_caption(shape, key, left, top, width):
    lead, text = CAPTIONS[key]
    tf = shape.text_frame
    from pptx.enum.text import MSO_AUTO_SIZE
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.word_wrap = True
    para = tf.paragraphs[0]
    for r in list(para.runs):
        r._r.getparent().remove(r._r)
    for part, bold in ((lead, True), (text, False)):
        run = para.add_run(); run.text = part
        run.font.size, run.font.name, run.font.bold = Pt(12), "Calibri", bold
    h = lines_needed(lead + text, width - 0.14, 12) * 12 * 1.2 / 72 + 0.1
    place(shape, left, top, width, h)
    return h


def remove(shape):
    shape._element.getparent().remove(shape._element)


def card(slide, left, top, width, height, fill, title, sub, title_pt, sub_pt, title_rgb, sub_rgb, shape=None):
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE
    box = slide.shapes.add_shape(shape or MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.08
    box.fill.solid(); box.fill.fore_color.rgb = fill; box.line.fill.background(); box.shadow.inherit = False
    tf = box.text_frame; tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08); tf.margin_top = tf.margin_bottom = Inches(0.06)
    first = tf.paragraphs[0]; first.alignment = PP_ALIGN.CENTER
    run = first.add_run(); run.text = title
    run.font.size, run.font.name, run.font.bold, run.font.color.rgb = Pt(title_pt), "Calibri", True, title_rgb
    second = tf.add_paragraph(); second.alignment = PP_ALIGN.CENTER; second.space_before = Pt(4)
    run = second.add_run(); run.text = sub
    run.font.size, run.font.name, run.font.bold, run.font.color.rgb = Pt(sub_pt), "Calibri", False, sub_rgb
    return box


def label(slide, left, top, width, height, text, pt, rgb, bold=False, align=PP_ALIGN.LEFT, italic=False):
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame; tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    para = tf.paragraphs[0]; para.alignment = align
    run = para.add_run(); run.text = text
    run.font.size, run.font.name, run.font.bold, run.font.italic, run.font.color.rgb = Pt(pt), "Calibri", bold, italic, rgb
    return box


def rect(slide, left, top, width, height, fill, line=None, rounded=False):
    from pptx.enum.shapes import MSO_SHAPE
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        s.adjustments[0] = 0.06
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(0.75)
    s.shadow.inherit = False
    return s


def polyline(slide, points, rgb, width_pt, dashed=False):
    from pptx.enum.dml import MSO_LINE
    builder = slide.shapes.build_freeform(Inches(points[0][0]), Inches(points[0][1]))
    builder.add_line_segments([(Inches(x), Inches(y)) for x, y in points[1:]], close=False)
    shape = builder.convert_to_shape()
    shape.fill.background(); shape.line.color.rgb = rgb; shape.line.width = Pt(width_pt); shape.shadow.inherit = False
    if dashed:
        shape.line.dash_style = MSO_LINE.DASH
    return shape


def pipeline(slide, left, top, width, pt_title=15, pt_sub=12):
    """Figure 1 as PowerPoint shapes: four boxes on the first row, three on the second (snake layout)."""
    from pptx.enum.shapes import MSO_SHAPE
    gap, box_h, row_gap = 0.42, 1.2, 0.55
    box_w = (width - 3 * gap) / 4
    inner = box_w - 0.34
    for title, sub in STAGES:                       # every word must fit on one line (no word is ever split)
        for word in title.split():
            assert BOLD.getlength(word) * pt_title / 100 / 72 <= inner, f"{word} too wide"
        for word in sub.split():
            assert FONT.getlength(word) * pt_sub / 100 / 72 <= inner, f"{word} too wide"
    xs = [left + k * (box_w + gap) for k in range(4)]
    spots = [(xs[0], top), (xs[1], top), (xs[2], top), (xs[3], top), (xs[3], top + box_h + row_gap), (xs[2], top + box_h + row_gap), (xs[1], top + box_h + row_gap)]
    for k, ((title, sub), (x, y)) in enumerate(zip(STAGES, spots)):
        box = card(slide, x, y, box_w, box_h, BLUE if k == 5 else NAVY, title, sub, pt_title, pt_sub, RGBColor(255, 255, 255), PALE)
        box.text_frame.margin_left = box.text_frame.margin_right = Inches(0.17)
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - 0.12), Inches(y - 0.14), Inches(0.38), Inches(0.38))
        badge.fill.solid(); badge.fill.fore_color.rgb = RGBColor(255, 255, 255); badge.line.color.rgb = BLUE; badge.line.width = Pt(1.5); badge.shadow.inherit = False
        tf = badge.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        run = tf.paragraphs[0].add_run(); run.text = str(k + 1)
        run.font.size, run.font.name, run.font.bold, run.font.color.rgb = Pt(12), "Calibri", True, BLUE
    mid = top + box_h / 2
    for k in range(3):                              # row 1 arrows (left to right)
        a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(xs[k] + box_w + 0.06), Inches(mid - 0.13), Inches(gap - 0.12), Inches(0.26))
        a.fill.solid(); a.fill.fore_color.rgb = SOFT_NAVY; a.line.fill.background(); a.shadow.inherit = False
    down = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(xs[3] + box_w / 2 - 0.13), Inches(top + box_h + 0.08), Inches(0.26), Inches(row_gap - 0.16))
    down.fill.solid(); down.fill.fore_color.rgb = SOFT_NAVY; down.line.fill.background(); down.shadow.inherit = False
    mid2 = top + box_h + row_gap + box_h / 2
    for k in (3, 2):                                # row 2 arrows (right to left)
        a = slide.shapes.add_shape(MSO_SHAPE.LEFT_ARROW, Inches(xs[k - 1] + box_w + 0.06), Inches(mid2 - 0.13), Inches(gap - 0.12), Inches(0.26))
        a.fill.solid(); a.fill.fore_color.rgb = SOFT_NAVY; a.line.fill.background(); a.shadow.inherit = False
    return 2 * box_h + row_gap + 0.14


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def level_curve(t):
    """An ILLUSTRATIVE crowd-level curve (0..1): calm, then Warning, then Dangerous, then calm again."""
    import math
    return 0.13 + 0.025 * math.sin(16 * t) + 0.22 * smooth((t - 0.30) / 0.12) + 0.40 * smooth((t - 0.52) / 0.10) - 0.58 * smooth((t - 0.80) / 0.12)


def timeline(slide, left, top, width, height):
    """Figure 2: vector illustration of the dashboard's crowd-level timeline."""
    rect(slide, left, top, width, height, RGBColor(0xF7, 0xF9, 0xFC), EDGE, rounded=True)
    px0, px1 = left + 0.55, left + width - 0.35
    py0, py1 = top + 0.2, top + height - 0.95               # plot area (py1 = bottom)
    h = py1 - py0
    def y_of(v): return py1 - v * h
    for lo, hi, bg, fg, name in ((0.0, 0.3, SAFE_BG, SAFE_C, "Safe"), (0.3, 0.6, WARN_BG, WARN_C, "Warning"), (0.6, 1.0, DANGER_BG, DANGER_C, "Dangerous")):
        rect(slide, px0, y_of(hi), px1 - px0, (hi - lo) * h, bg)
        label(slide, px0 + 0.1, y_of(hi) + 0.05, 1.4, 0.28, name, 12, fg)
    n = 90
    xs = [px0 + (px1 - px0) * k / n for k in range(n + 1)]
    now = [(x, y_of(min(max(level_curve(k / n), 0.02), 0.98))) for k, x in enumerate(xs)]
    ahead = [(x, y_of(min(max(level_curve(min(k / n + 0.08, 1.0)), 0.02), 0.98))) for k, x in enumerate(xs)]
    polyline(slide, ahead, SOFT_NAVY, 2.25, dashed=True)
    polyline(slide, now, BLUE, 3.0)
    axis = polyline(slide, [(px0, py1), (px1, py1)], GREY, 1.25)
    for thr, text, colour in ((0.30, "Warning alert", WARN_C), (0.60, "Dangerous alert", DANGER_C)):
        k = next(i for i in range(n) if level_curve(i / n) >= thr)
        x = xs[k]
        polyline(slide, [(x, y_of(thr)), (x, py1 + 0.08)], colour, 1.0, dashed=True)
        dot = slide.shapes.add_shape(__import__("pptx.enum.shapes", fromlist=["MSO_SHAPE"]).MSO_SHAPE.OVAL, Inches(x - 0.09), Inches(y_of(thr) - 0.09), Inches(0.18), Inches(0.18))
        dot.fill.solid(); dot.fill.fore_color.rgb = colour; dot.line.color.rgb = RGBColor(255, 255, 255); dot.line.width = Pt(1.5); dot.shadow.inherit = False
        label(slide, x - 0.8, py1 + 0.1, 1.6, 0.28, text, 12, colour, align=PP_ALIGN.CENTER)
    label(slide, px0, py1 + 0.42, 1.0, 0.28, "Time", 12, GREY)
    label(slide, left + 0.12, top + 0.02, 0.4, 0.2, "", 8, GREY)
    # legend
    lx = px1 - 4.6
    polyline(slide, [(lx, py1 + 0.56), (lx + 0.45, py1 + 0.56)], BLUE, 3.0)
    label(slide, lx + 0.55, py1 + 0.42, 1.5, 0.28, "Current level", 12, NAVY)
    polyline(slide, [(lx + 2.1, py1 + 0.56), (lx + 2.55, py1 + 0.56)], SOFT_NAVY, 2.25, dashed=True)
    label(slide, lx + 2.65, py1 + 0.42, 1.95, 0.28, "Level expected ahead", 12, NAVY)


def build(P=18, gap=0.28, out=None):
    from pptx.enum.shapes import MSO_SHAPE
    prs = Presentation(str(TEMPLATE))
    slide = prs.slides[0]
    tree = slide.shapes._spTree
    by_name = {}
    for sh in list(slide.shapes):
        if sh.shape_type == 6 and sh.name != "Group 3":          # ungroup: move children to the slide
            for child in list(sh.shapes):
                tree.append(child._element)
            tree.remove(sh._element)
    for sh in slide.shapes:
        by_name.setdefault(sh.name, []).append(sh)
    shp = lambda name, k=0: by_name[name][k]
    for name in ("Picture 178", "Picture 179", "Chart 6", "Table 14", "CustomShape 21", "CustomShape 4", "CustomShape 23", "CustomShape 18"):
        for s in by_name.get(name, []):
            remove(s)
    abs_body, abs_head = shp("CustomShape 5"), shp("CustomShape 6")
    intro_body, intro_head = shp("CustomShape 1"), shp("CustomShape 8")
    meth_body, meth_head = shp("CustomShape 9"), shp("CustomShape 10")
    res_head, res_body = shp("CustomShape 15"), shp("CustomShape 7")
    disc_body, disc_head = shp("CustomShape 12"), shp("CustomShape 13")
    conc_body, conc_head = shp("CustomShape 24"), shp("CustomShape 25")
    ref_head = shp("CustomShape 3")
    cap_a, cap_b, cap_c = shp("CustomShape 17", 0), shp("CustomShape 17", 1), shp("CustomShape 20")
    cap_fig1 = cap_a if cap_a.text_frame.text.startswith("Figure 1") else cap_b
    cap_fig2 = cap_b if cap_fig1 is cap_a else cap_a
    remove(cap_c)

    left, y, report, gaps = 0.78, 4.08, [], 0

    def section(head, body, paragraphs, width=W):
        nonlocal y, gaps
        place(head, left, y, width, 0.49); y += 0.55
        h = block_height(paragraphs, width, P)
        fill_body(body, paragraphs, P); place(body, left, y, width, h); y += h + gap; gaps += 1
        report.append((head.text_frame.text, y))

    section(abs_head, abs_body, ABSTRACT)
    section(intro_head, intro_body, INTRO)
    section(meth_head, meth_body, METHODS)
    y += pipeline(slide, left, y + 0.1, W) + 0.1
    y += set_caption(cap_fig1, "fig1", left, y, W) + gap; gaps += 1

    place(res_head, left, y, W, 0.49); y += 0.55
    h = block_height(RESULTS, W, P)
    fill_body(res_body, RESULTS, P); place(res_body, left, y, W, h); y += h + 0.12
    tile_w = (W - 2 * 0.2) / 3
    for k, text in enumerate(TILES):
        x = left + k * (tile_w + 0.2)
        rect(slide, x, y, tile_w, 0.78, LIGHT, EDGE, rounded=True)
        rect(slide, x, y + 0.12, 0.07, 0.54, BLUE)
        label(slide, x + 0.22, y, tile_w - 0.32, 0.78, text, 14, NAVY)
    y += 0.78 + 0.2
    timeline(slide, left, y, W, 2.85); y += 2.85 + 0.05
    y += set_caption(cap_fig2, "fig2", left, y, W) + gap; gaps += 1

    half = (W - 0.24) / 2
    hd, hc = block_height(DISCUSSION, half, P), block_height(CONCLUSION, half, P)
    tall = max(hd, hc)
    place(disc_head, left, y, half, 0.49); place(conc_head, left + half + 0.24, y, half, 0.49); y += 0.55
    fill_body(disc_body, DISCUSSION, P); place(disc_body, left, y, half, tall)
    fill_body(conc_body, CONCLUSION, P); place(conc_body, left + half + 0.24, y, half, tall)
    y += tall + gap; gaps += 1

    place(ref_head, left, y, 2.2, 0.45)
    ref_head.text_frame.paragraphs[0].runs[0].font.size = Pt(20)
    y += 0.52
    rl = block_height([("", r) for r in REFS_LEFT], half, 11, gap=0.04)
    rr = block_height([("", r) for r in REFS_RIGHT], half, 11, gap=0.04)
    for k, (refs, x) in enumerate(((REFS_LEFT, left), (REFS_RIGHT, left + half + 0.24))):
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(half), Inches(1.0))
        fill_body(box, [("", r) for r in refs], 11, gap=0.04)
        place(box, x, y, half, max(rl, rr))
    y += max(rl, rr)
    report.append(("end of references", y))
    prs.save(str(out or OUT))
    return report, gaps


def preview(report):
    """Rough layout picture (boxes and text measured with Calibri). Not a PowerPoint render."""
    prs = Presentation(str(OUT)); s = prs.slides[0]
    scale = 40
    img = Image.new("RGB", (12 * scale, 30 * scale), "white"); d = ImageDraw.Draw(img)
    for sh in s.shapes:
        x, y, w, h = (v / 914400 * scale for v in (sh.left, sh.top, sh.width, sh.height))
        kind = sh.shape_type
        d.rectangle([x, y, x + w, y + h], outline=(150, 160, 175), width=1)
        if sh.has_text_frame and sh.text_frame.text.strip():
            size = max(int((sh.text_frame.paragraphs[0].runs[0].font.size or Pt(12)) / 12700 * scale / 72 * 1.0), 6) if sh.text_frame.paragraphs[0].runs else 8
            d.text((x + 3, y + 2), sh.text_frame.text[:60].replace("\n", " "), fill=(20, 33, 61), font=ImageFont.truetype("C:/Windows/Fonts/calibri.ttf", size))
        elif kind == 13:
            d.text((x + 3, y + 2), "picture", fill=(29, 78, 216))
        elif sh.has_chart if hasattr(sh, "has_chart") else False:
            d.text((x + 3, y + 2), "chart", fill=(29, 78, 216))
    img.save(str(ASSETS / "layout_preview.png"))


TARGET = 29.35     # the references should end here (page is 30 in; template margins)


def fit():
    """Largest body text size whose page still fits, then the leftover space is shared between the gaps."""
    for P in (19, 18, 17, 16, 15):
        report, gaps = build(P, 0.22, OUT)
        if report[-1][1] <= TARGET:
            extra = (TARGET - report[-1][1]) / max(gaps, 1)
            report, gaps = build(P, 0.22 + extra, OUT)
            return P, 0.22 + extra, report
    raise SystemExit("does not fit even at 15 pt")


if __name__ == "__main__":
    P, gap, rep = fit()
    for name, bottom in rep:
        print(f"{name[:28]:30} section ends at y = {bottom:.2f} in")
    print(f"body text {P} pt, gap {gap:.2f} in")
    preview(rep)
    print("page height 30 in; saved", OUT)
