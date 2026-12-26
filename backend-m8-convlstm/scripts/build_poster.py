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
OUT = ROOT / "report" / "ICBPS_Open_House_Poster_v2.pptx"
ASSETS = ROOT / "report" / "poster_assets"
NAVY, BLUE, GREY, LIGHT = RGBColor(0x14, 0x21, 0x3D), RGBColor(0x1D, 0x4E, 0xD8), RGBColor(0x5B, 0x65, 0x73), RGBColor(0xEE, 0xF2, 0xF8)
FONT = ImageFont.truetype("C:/Windows/Fonts/calibri.ttf", 100)
BOLD = ImageFont.truetype("C:/Windows/Fonts/calibrib.ttf", 100)
W = 10.44          # full text width (inches)
MARGIN = 0.15      # shape inset used for body boxes

# ---- text ---------------------------------------------------------------------------------------------------------
ABSTRACT = [
    ("", "Crowded places such as railway stations, malls and event grounds need to spot trouble early, but most camera systems only "
         "help after an incident has happened. The Intelligent Crowd Behaviour Prediction System (ICBPS) analyses recorded video of a "
         "crowd, measures how dense it is and how it moves, and flags abnormal behaviour such as sudden acceleration, stop-and-go "
         "movement, opposing flows and density build-up. A ConvLSTM deep-learning model learns the spatiotemporal patterns of crowd "
         "movement and classifies the situation as Safe, Warning or Dangerous, so that operators receive alerts through a web "
         "dashboard. ICBPS analyses the crowd as a group: no faces, identities or individual tracks are used.")]
INTRO = [
    ("Problem. ", "Surveillance cameras are mostly reactive. An operator has to notice trouble while watching many screens, and panic "
                  "or crushing can develop within seconds."),
    ("Aim. ", "Give operators an automatic, group-level view of the crowd, with an early warning when a situation starts to become risky."),
    ("What the system looks for. ", "Sudden acceleration, stop-and-go movement, opposing flows and density build-up in the crowd."),
    ("Users. ", "Operators upload video, review results and receive alerts. Administrators manage access and review the activity log.")]
METHODS = [
    ("", "ICBPS turns a recorded video into a crowd level in seven stages (Figure 1). People are detected frame by frame only to measure "
         "crowd density on a fixed grid; no one is identified or followed. Optical flow measures movement on the same grid. Rule-based "
         "indicators and the ConvLSTM model work on these density and movement maps. A FastAPI backend serves the results to a React "
         "dashboard with secure login, alerts and an activity log, supported by a PostgreSQL database. Python, PyTorch, OpenCV and "
         "YOLOv8 are used throughout.")]
RESULTS = [
    ("What ICBPS delivers. ", "For every analysed video the operator sees the number of people, a density heatmap, the movement of the "
     "crowd and a crowd level for each moment, with an alert whenever the level rises (Figure 2). Four behaviour indicators explain why a "
     "situation is flagged (Figure 3).")]
DISCUSSION = [
    ("Privacy by design. ", "The crowd is analysed as a group. No faces, identities or individual tracks are stored."),
    ("Rules and learning together. ", "Transparent rules say what is happening; the ConvLSTM learns how crowd movement develops over time."),
    ("Ordinary hardware. ", "The whole pipeline runs on a standard laptop processor."),
    ("Modular and tested. ", "Every stage is a separate module with its own automated tests, so parts can be improved or replaced independently.")]
CONCLUSION = [
    ("", "ICBPS brings video analysis, crowd-behaviour understanding, prediction and alerting together in one web-based system for "
         "crowd safety."),
    ("Future directions. ", "Live camera streams, real-world density calibration and training on larger crowd datasets.")]
REFERENCES = [
    "[1] J. Redmon et al., “You Only Look Once: Unified, Real-Time Object Detection,” CVPR, 2016.   [2] G. Jocher et al., “Ultralytics YOLOv8,” 2023.   "
    "[3] X. Shi et al., “Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting,” NeurIPS, 2015.   "
    "[4] G. Farnebäck, “Two-Frame Motion Estimation Based on Polynomial Expansion,” SCIA, 2003.   [5] A. Paszke et al., “PyTorch: An Imperative Style, "
    "High-Performance Deep Learning Library,” NeurIPS, 2019.   [6] S. Ramírez, “FastAPI,” 2018–present, fastapi.tiangolo.com."]
STAGES = [("Video Ingestion & Validation", "upload, check, sample frames"), ("YOLOv8 Person Detection", "people found in each frame"),
          ("Spatial Density Mapping", "fixed-grid crowd density"), ("Optical-Flow Motion Analysis", "crowd movement field"),
          ("Behaviour Rule Engine", "four abnormal-movement indicators"), ("ConvLSTM Spatiotemporal Predictor", "learns how movement develops"),
          ("Risk Classification & Alerting", "Safe, Warning or Dangerous")]
LEVELS = [("Safe", "Normal movement", RGBColor(0x15, 0x80, 0x3D)),
          ("Warning", "Crowd becoming dense or movement turning irregular", RGBColor(0xB4, 0x53, 0x09)),
          ("Dangerous", "Abnormal, risky movement; an alert is raised", RGBColor(0xB9, 0x1C, 0x1C))]
INDICATORS = [("Sudden acceleration", "the crowd speeds up abruptly"), ("Stop-and-go movement", "movement repeatedly halts and restarts"),
              ("Opposing flows", "groups move in opposite directions"), ("Density build-up", "people gather faster than they disperse")]
CAPTIONS = {"fig1": ("Figure 1. ", "From recorded video to crowd level and alert: the ICBPS analysis pipeline."),
            "fig2": ("Figure 2. ", "The three crowd levels shown on the dashboard."),
            "fig3": ("Figure 3. ", "The four behaviour indicators checked for every moment of a video.")}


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


def build():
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

    # remove the template's stock photos, sample chart, sample table, table label and empty placeholder boxes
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
    cap_fig3 = cap_c

    left, y, report = 0.78, 4.08, []
    gap = 0.28

    def section(head, body, paragraphs, pt=18, width=W):
        nonlocal y
        place(head, left, y, width, 0.49); y += 0.55
        h = block_height(paragraphs, width, pt)
        fill_body(body, paragraphs, pt); place(body, left, y, width, h); y += h + gap
        report.append((head.text_frame.text, y))

    section(abs_head, abs_body, ABSTRACT)
    section(intro_head, intro_body, INTRO)
    section(meth_head, meth_body, METHODS)

    # Figure 1: flow chart made of PowerPoint shapes (sharp at any print size)
    n, arrow, box_w = len(STAGES), 0.2, 0.0
    box_w = (W - (n - 1) * arrow) / n
    flow_h = 2.05
    for k, (title, sub) in enumerate(STAGES):
        x = left + k * (box_w + arrow)
        highlight = k == 5
        card(slide, x, y, box_w, flow_h, BLUE if highlight else NAVY, title, sub, 14, 11, RGBColor(255, 255, 255), RGBColor(0xD6, 0xDF, 0xF5))
        if k < n - 1:
            a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + box_w + 0.02), Inches(y + flow_h / 2 - 0.12), Inches(arrow - 0.04), Inches(0.24))
            a.fill.solid(); a.fill.fore_color.rgb = GREY; a.line.fill.background(); a.shadow.inherit = False
    y += flow_h + 0.05
    y += set_caption(cap_fig1, "fig1", left, y, W) + gap

    # Results: what the system delivers, with two vector figures
    place(res_head, left, y, W, 0.49); y += 0.55
    h = block_height(RESULTS, W, 18)
    fill_body(res_body, RESULTS, 18); place(res_body, left, y, W, h); y += h + 0.1
    lw = (W - 2 * 0.2) / 3
    for k, (title, sub, colour) in enumerate(LEVELS):
        card(slide, left + k * (lw + 0.2), y, lw, 1.45, colour, title, sub, 24, 14, RGBColor(255, 255, 255), RGBColor(255, 255, 255))
    y += 1.5
    y += set_caption(cap_fig2, "fig2", left, y, W) + 0.2
    iw = (W - 3 * 0.2) / 4
    for k, (title, sub) in enumerate(INDICATORS):
        card(slide, left + k * (iw + 0.2), y, iw, 1.5, LIGHT, title, sub, 16, 13, NAVY, GREY)
    y += 1.55
    y += set_caption(cap_fig3, "fig3", left, y, W) + gap

    # Discussion and Conclusion side by side
    half = (W - 0.24) / 2
    hd, hc = block_height(DISCUSSION, half, 16), block_height(CONCLUSION, half, 16)
    place(disc_head, left, y, half, 0.49); place(conc_head, left + half + 0.24, y, half, 0.49); y += 0.55
    fill_body(disc_body, DISCUSSION, 16); place(disc_body, left, y, half, hd)
    fill_body(conc_body, CONCLUSION, 16); place(conc_body, left + half + 0.24, y, half, hc)
    y += max(hd, hc) + gap

    # References
    place(ref_head, left, y, 2.2, 0.45)
    ref_head.text_frame.paragraphs[0].runs[0].font.size = Pt(20)
    y += 0.52
    ref_box = slide.shapes.add_textbox(Inches(left), Inches(y), Inches(W), Inches(1.0))
    fill_body(ref_box, [("", REFERENCES[0])], 11)
    rh = block_height([("", REFERENCES[0])], W, 11); place(ref_box, left, y, W, rh); y += rh
    report.append(("end of references", y))

    prs.save(str(OUT))
    return report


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


if __name__ == "__main__":
    rep = build()
    for name, bottom in rep:
        print(f"{name[:28]:30} section ends at y = {bottom:.2f} in")
    preview(rep)
    print("page height 30 in; saved", OUT)
