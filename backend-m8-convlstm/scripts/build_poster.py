"""Build the open-house poster from the template (run with the poster venv that has python-pptx).

Keeps the template's title, members, group id, advisor and logo. Replaces the placeholder text, the stock
photos and the sample chart. All numbers come from files in evidence\\ (see the comments on RESULTS).
"""
import copy
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "report" / "Open House-Standee-Template-24x60 (1).pptx"
OUT = ROOT / "report" / "ICBPS_Open_House_Poster.pptx"
ASSETS = ROOT / "report" / "poster_assets"
NAVY, BLUE, GREY, LIGHT = RGBColor(0x14, 0x21, 0x3D), RGBColor(0x1D, 0x4E, 0xD8), RGBColor(0x5B, 0x65, 0x73), RGBColor(0xEE, 0xF2, 0xF8)
FONT = ImageFont.truetype("C:/Windows/Fonts/calibri.ttf", 100)
BOLD = ImageFont.truetype("C:/Windows/Fonts/calibrib.ttf", 100)
W = 10.44          # full text width (inches)
MARGIN = 0.15      # shape inset used for body boxes

# ---- text ---------------------------------------------------------------------------------------------------------
ABSTRACT = [
    ("", "Crowded places such as stations, malls and events need early warning, but most camera systems only help after something "
         "has happened. ICBPS analyses recorded video of a crowd. It finds people in each frame, measures how dense the crowd is and "
         "how it moves on a fixed grid, and checks four rule-based signs of abnormal behaviour. A ConvLSTM neural network, trained from "
         "scratch, learns from the density and movement maps and gives a crowd level (Safe, Warning or Dangerous) now and 1, 3 and 5 "
         "seconds ahead. Alerts are raised when the level rises or is expected to. The system looks at the crowd as a group: it does not "
         "identify or follow individuals.")]
INTRO = [
    ("Problem. ", "Camera surveillance is mostly reactive: an operator must notice trouble while watching many screens, and panic or "
                  "crushing can develop within seconds."),
    ("Aim. ", "Give operators an automatic, group-level view of a crowd, with a warning that comes early."),
    ("What we look for. ", "Four signs of abnormal movement: sudden acceleration, stop-and-go movement, opposing flows and density "
                           "build-up. These are operational definitions chosen by us, not ground truth."),
    ("Scope. ", "Recorded video, on an ordinary laptop processor (no GPU). Live streaming is future work.")]
METHODS = [
    ("1  Video. ", "Upload, check, and sample 5 frames per second."),
    ("2  People. ", "YOLOv8n finds people in each single frame, only to count them (no tracking, no identity)."),
    ("3  Density and movement. ", "Person positions become a density map on a fixed 32×18 grid; OpenCV optical flow (Farnebäck) gives "
                                  "movement maps on the same grid."),
    ("4  Rules. ", "Four rules flag abnormal movement."),
    ("5  ConvLSTM. ", "8-step windows (1.6 s) of density and flow maps go into a 2-layer ConvLSTM (about 115,000 weights, written in "
                      "PyTorch, trained from scratch on a CPU)."),
    ("6  Risk and alerts. ", "A risk score becomes Safe, Warning or Dangerous; alerts have a 10-second cooldown."),
    ("Data. ", "MED: 31 acted crowd videos with panic labels. UMN: real footage, 11 events. PSCS-I: 24 simulated indoor videos "
               "(normal / abnormal labels). Software: FastAPI, React, PostgreSQL planned.")]
RESULTS = [
    ("Panic is found, early prediction is not (yet). ", "On real UMN footage, the model found 44% of Dangerous moments at the time they "
     "happened, with 61% precision. Looking 3 s ahead, the score fell to 0.50, so early prediction is not proven. On simulated PSCS-I "
     "videos the result was weak (0.60 now): YOLO found only about 0.5 people per frame there. Scores are macro-F1; always guessing "
     "Safe scores about 0.49. Counts and accuracy of person detection were not measured.")]
DISCUSSION = [
    ("Works. ", "Panic-like movement is visible in the movement maps (Figure 2) and the model picks it up about a second in."),
    ("Does not work yet. ", "Early prediction; a learned Warning level (labels only say normal or abnormal, so Warning is a score range we "
                            "defined); fighting, which looks like normal movement in group maps; people counting in dense or small-scale "
                            "video."),
    ("Limits. ", "Small acted and simulated datasets, no real CCTV with accurate labels, thresholds not tuned yet.")]
CONCLUSION = [
    ("", "ICBPS is a working prototype from upload to alert for recorded video, with automated tests for every module. It detects "
         "panic-like crowd movement, but it does not yet predict it early with proven reliability."),
    ("Next. ", "More real labelled footage; tune thresholds on validation data; a density-regression model for dense crowds; finish login, "
               "database and dashboard; live streaming later.")]
REFERENCES = [
    "[1] J. Redmon et al., “You Only Look Once,” CVPR, 2016.   [2] G. Jocher et al., “Ultralytics YOLOv8,” 2023.   [3] X. Shi et al., "
    "“Convolutional LSTM Network,” NeurIPS, 2015.   [4] G. Farnebäck, “Two-Frame Motion Estimation Based on Polynomial Expansion,” SCIA, 2003.   "
    "[5] H. Rabiee et al., “Novel dataset for fine-grained abnormal behavior understanding in crowd,” AVSS, 2016 (MED).   [6] R. Mehran, "
    "A. Oyama, M. Shah, “Abnormal crowd behavior detection using social force model,” CVPR, 2009 (UMN).   [7] PSCS-I synthetic crowd dataset, "
    "MKLab, ITI-CERTH, mklab.iti.gr/pscs-i (research licence).   [8] A. Paszke et al., “PyTorch,” NeurIPS, 2019."]
TABLE = [["Test set", "Kind", "Model", "Now", "In 3 s", "Always Safe"],
         ["MED: 31 videos, cross-validation", "acted", "ConvLSTM 2×16", "0.84", "0.66", "0.49"],
         ["UMN: 11 events, trained on MED", "real", "ConvLSTM 2×32", "0.72", "0.50", "not computed"],
         ["PSCS-I: 6 test videos", "simulated", "ConvLSTM 2×32", "0.60", "0.62", "0.49"]]
CAPTIONS = {"fig1": ("Figure 1. ", "How a video becomes a crowd level and an alert."),
            "fig2": ("Figure 2. ", "Density and movement speed in one MED video: a normal moment and a panic moment (one example)."),
            "fig3": ("Figure 3. ", "Macro-F1 of the ConvLSTM now and 3 s ahead (1 = perfect, about 0.49 = always guessing Safe)."),
            "tab1": ("Table 1. ", "Macro-F1 on the test sets. Numbers in evidence\\M8_*.txt.")}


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


def build():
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

    # remove the template's stock photos, sample chart, sample table and empty placeholder boxes
    for name in ("Picture 178", "Picture 179", "Chart 6", "Table 14", "CustomShape 21", "CustomShape 4", "CustomShape 23"):
        for s in by_name.get(name, []):
            remove(s)

    abs_body, abs_head = shp("CustomShape 5"), shp("CustomShape 6")
    intro_body, intro_head = shp("CustomShape 1"), shp("CustomShape 8")
    meth_body, meth_head = shp("CustomShape 9"), shp("CustomShape 10")
    res_head = shp("CustomShape 15")
    res_body = shp("CustomShape 7")
    disc_body, disc_head = shp("CustomShape 12"), shp("CustomShape 13")
    conc_body, conc_head = shp("CustomShape 24"), shp("CustomShape 25")
    ref_head = shp("CustomShape 3")
    cap_fig1, cap_fig2 = shp("CustomShape 17", 1), shp("CustomShape 17", 0)
    cap_tab1, cap_fig3 = shp("CustomShape 18"), shp("CustomShape 20")
    # the two Figure labels named CustomShape 17: make sure cap_fig1 is the one that said "Figure 1."
    if not cap_fig1.text_frame.text.startswith("Figure 1"):
        cap_fig1, cap_fig2 = cap_fig2, cap_fig1

    left, y, report = 0.78, 4.08, []

    def section(head, body, paragraphs, pt=15, width=W):
        nonlocal y
        place(head, left, y, width, 0.49); y += 0.52
        h = block_height(paragraphs, width, pt)
        fill_body(body, paragraphs, pt); place(body, left, y, width, h); y += h + 0.12
        report.append((head.text_frame.text, y))

    section(abs_head, abs_body, ABSTRACT)
    section(intro_head, intro_body, INTRO)
    section(meth_head, meth_body, METHODS)

    # Figure 1 (pipeline), full width
    pic = slide.shapes.add_picture(str(ASSETS / "fig1_pipeline.png"), Inches(left), Inches(y), width=Inches(W))
    y += pic.height / 914400 + 0.03
    y += set_caption(cap_fig1, "fig1", left, y, W) + 0.2

    # Results
    place(res_head, left, y, W, 0.49); y += 0.52
    # Table 1
    rows, cols = len(TABLE), len(TABLE[0])
    widths = [3.35, 1.1, 1.75, 1.0, 1.0, 2.24]
    table_h = 0.42 * rows
    gtable = slide.shapes.add_table(rows, cols, Inches(left), Inches(y), Inches(W), Inches(table_h))
    table = gtable.table
    for c, w_in in enumerate(widths):
        table.columns[c].width = Inches(w_in)
    for r in range(rows):
        table.rows[r].height = Inches(0.42)
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text = TABLE[r][c]
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if c < 3 else PP_ALIGN.CENTER
            run = para.runs[0]; run.font.size, run.font.name = Pt(14), "Calibri"
            run.font.bold = (r == 0)
            run.font.color.rgb = RGBColor(255, 255, 255) if r == 0 else RGBColor(0x1C, 0x24, 0x30)
            cell.fill.solid(); cell.fill.fore_color.rgb = NAVY if r == 0 else (LIGHT if r % 2 == 0 else RGBColor(255, 255, 255))
            cell.margin_top = cell.margin_bottom = Inches(0.05)
    y += table_h + 0.03
    y += set_caption(cap_tab1, "tab1", left, y, W) + 0.15

    # Figure 3 (native, editable chart) on the left and Figure 2 (image) on the right
    half = 5.1
    data = CategoryChartData()
    data.categories = ["MED (acted)", "UMN (real)", "PSCS-I (simulated)"]
    data.add_series("Now", (0.835, 0.72, 0.60))
    data.add_series("In 3 s", (0.658, 0.504, 0.62))
    chart_h = 2.95
    gframe = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(left), Inches(y), Inches(half), Inches(chart_h), data)
    chart = gframe.chart
    chart.has_title = False
    chart.has_legend = True; chart.legend.position = XL_LEGEND_POSITION.BOTTOM; chart.legend.include_in_layout = False
    chart.legend.font.size = Pt(12)
    chart.value_axis.maximum_scale = 1.0; chart.value_axis.minimum_scale = 0.0; chart.value_axis.major_unit = 0.25
    chart.value_axis.tick_labels.font.size = Pt(12); chart.category_axis.tick_labels.font.size = Pt(12)
    chart.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE2, 0xE5, 0xEA)
    plot = chart.plots[0]; plot.gap_width = 60; plot.has_data_labels = True
    plot.data_labels.font.size = Pt(12); plot.data_labels.number_format = "0.00"; plot.data_labels.number_format_is_linked = False
    for series, colour in zip(plot.series, (NAVY, BLUE)):
        series.format.fill.solid(); series.format.fill.fore_color.rgb = colour
    img = slide.shapes.add_picture(str(ASSETS / "fig2_normal_vs_panic.png"), Inches(left + half + 0.24), Inches(y), width=Inches(half))
    row_h = max(chart_h, img.height / 914400)
    y += row_h + 0.03
    h3 = set_caption(cap_fig3, "fig3", left, y, half)
    h2 = set_caption(cap_fig2, "fig2", left + half + 0.24, y, half)
    y += max(h2, h3) + 0.15

    h = block_height(RESULTS, W, 15)
    fill_body(res_body, RESULTS, 15); place(res_body, left, y, W, h); y += h + 0.15

    # Discussion and Conclusion side by side
    hd, hc = block_height(DISCUSSION, half, 15), block_height(CONCLUSION, half, 15)
    place(disc_head, left, y, half, 0.49); place(conc_head, left + half + 0.24, y, half, 0.49); y += 0.52
    fill_body(disc_body, DISCUSSION, 15); place(disc_body, left, y, half, hd)
    fill_body(conc_body, CONCLUSION, 15); place(conc_body, left + half + 0.24, y, half, hc)
    y += max(hd, hc) + 0.15

    # References
    place(ref_head, left, y, 2.2, 0.45)
    ref_head.text_frame.paragraphs[0].runs[0].font.size = Pt(20)
    y += 0.5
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
