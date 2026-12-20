"""Build the presentation (.pptx, 16:9) from outputs/ with python-pptx. Same visual system as the other projects:
Cambria titles, Calibri body, navy title/conclusion slides, tinted cards, native charts where PowerPoint has one."""
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from results_lib import DELIV, FIG, SHORT, Results

R = Results()
NAVY = RGBColor(0x14, 0x21, 0x3D)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5B, 0x64, 0x70)
BLUE = RGBColor(0x25, 0x7D, 0xE0)    # factories / federated
ORANGE = RGBColor(0xF4, 0x72, 0x30)  # server / held-out factory
GRAYB = RGBColor(0xB8, 0xB8, 0xB8)
GRAYD = RGBColor(0x6B, 0x72, 0x80)
TINT = RGBColor(0xEE, 0xF3, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE = RGBColor(0xC9, 0xD3, 0xE3)
HEAD, BODY = "Cambria", "Calibri"
FOOT = "Project 1 · FedKG-Maint: privacy-preserving predictive maintenance"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, s, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
    for i, line in enumerate(s if isinstance(s, list) else [s]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.italic = Pt(size), bold, italic
        r.font.color.rgb, r.font.name = color, font
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, gap=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        lead, rest = it if isinstance(it, tuple) else (None, it)
        r0 = p.add_run()
        r0.text = "■  "
        r0.font.size, r0.font.color.rgb = Pt(size - 6), BLUE if i % 2 == 0 else ORANGE
        if lead:
            r = p.add_run()
            r.text = lead + " "
            r.font.bold, r.font.size, r.font.color.rgb, r.font.name = True, Pt(size), color, BODY
        r = p.add_run()
        r.text = rest
        r.font.size, r.font.color.rgb, r.font.name = Pt(size), color, BODY
    return tb


def motif(slide, x, y, dark=False):
    """Recurring motif: three factories (blue) send weights to one server (orange)."""
    for dy in (0.0, 0.17, 0.34):
        ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x + 0.08), Inches(y + dy + 0.08),
                                        Inches(x + 0.6), Inches(y + 0.25))
        ln.line.color.rgb = GRAYB
        ln.line.width = Pt(1.25)
    for dy in (0.0, 0.17, 0.34):
        o = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y + dy), Inches(0.16), Inches(0.16))
        o.fill.solid()
        o.fill.fore_color.rgb = BLUE
        o.line.fill.background()
    o = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.5), Inches(y + 0.11), Inches(0.28), Inches(0.28))
    o.fill.solid()
    o.fill.fore_color.rgb = ORANGE
    o.line.color.rgb = NAVY if dark else WHITE
    o.line.width = Pt(1.5)


def title(slide, s, sub=None, dark=False):
    text(slide, 0.6, 0.38, W - 2.0, 0.8, s, size=32, bold=True, font=HEAD, color=WHITE if dark else NAVY)
    if sub:
        text(slide, 0.6, 1.1, W - 1.2, 0.45, sub, size=15, color=PALE if dark else MUTED, italic=True)
    motif(slide, W - 1.3, 0.5, dark)


def card(slide, x, y, w, h, head, body, accent=BLUE, size=14):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = TINT
    box.line.fill.background()
    box.shadow.inherit = False
    dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.25), Inches(y + 0.27), Inches(0.24), Inches(0.24))
    dot.fill.solid()
    dot.fill.fore_color.rgb = accent
    dot.line.fill.background()
    text(slide, x + 0.62, y + 0.17, w - 0.8, 0.45, head, size=17, bold=True, color=NAVY)
    text(slide, x + 0.3, y + 0.7, w - 0.55, h - 0.8, body, size=size, color=INK)


def stat(slide, x, y, w, value, label, color=BLUE):
    text(slide, x, y, w, 0.9, value, size=40, bold=True, color=color, font=HEAD)
    text(slide, x, y + 0.85, w, 0.7, label, size=13, color=MUTED)


def picture(slide, name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), **kw)


def footer(slide, n, dark=False):
    text(slide, W - 1.1, H - 0.45, 0.6, 0.3, str(n), size=10, color=GRAYB if dark else MUTED, align=PP_ALIGN.RIGHT)
    text(slide, 0.6, H - 0.45, 8, 0.3, FOOT, size=10, color=GRAYB if dark else MUTED)


def style_chart(chart, legend=False, fmt="0"):
    chart.font.size = Pt(12)
    chart.font.name = BODY
    chart.font.color.rgb = INK
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(11)
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE3, 0xE3)
    va.format.line.fill.background()
    va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format = fmt
    va.tick_labels.number_format_is_linked = False
    ca = chart.category_axis
    ca.format.line.color.rgb = RGBColor(0xBF, 0xBF, 0xBF)
    ca.tick_labels.font.color.rgb = INK


def table(slide, x, y, widths, rows, size=13, row_h=0.4, bold_rows=()):
    tb = slide.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)),
                                Inches(row_h * len(rows))).table
    for j, w in enumerate(widths):
        tb.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tb.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = tb.cell(i, j)
            c.text = v
            c.margin_top = c.margin_bottom = Inches(0.03)
            r = c.text_frame.paragraphs[0].runs[0]
            r.font.size, r.font.name = Pt(size), BODY
            r.font.bold = i == 0 or i in bold_rows
            r.font.color.rgb = WHITE if i == 0 else INK
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 else WHITE)
    return tb


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def new(dark=False):
    s = prs.slides.add_slide(BLANK)
    bg(s, NAVY if dark else WHITE)
    return s


fa, fp, lo, ce = (R.rmse(e) for e in ("fedavg", "fedprox", "local", "centralized"))
p_local, _ = R.wilcoxon("fedavg", "local")
p_cent, n_eng = R.wilcoxon("fedavg", "centralized")
p_prox, _ = R.wilcoxon("fedavg", "fedprox")
mb_fl, mb_raw = R.comm_mb("fedavg"), R.comm_mb("centralized")
gw, gwo = R.g(), R.g(mode="without_kg")
uns, named = R.unsupported_total()

# 1 ------------------------------------------------------------------ title
s = new(dark=True)
motif(s, 0.6, 1.15, dark=True)
text(s, 0.6, 1.75, 11.8, 2.3, "Federated Predictive Maintenance with Knowledge-Graph-Grounded Explanations",
     size=38, bold=True, font=HEAD, color=WHITE)
text(s, 0.6, 4.25, 11.5, 0.5, "Project 1 — FedKG-Maint: Privacy-Preserving Predictive Maintenance", size=20, color=PALE)
text(s, 0.6, 5.4, 11, 1.2, ["Amer Abdelhamid   ·   ID 320230079", "Course: ______________________"], size=16,
     color=GRAYB)
notes(s, "One sentence: several factories train one remaining-useful-life model together without sharing raw sensor "
         "data, we measure what that costs and what privacy noise costs, and a knowledge graph lets an LLM explain "
         "each prediction with facts we can check.")

# 2 ------------------------------------------------------------------ problem
s = new()
title(s, "Sites keep their data and see few failures", "Remaining useful life (RUL) across sites")
bullets(s, 0.6, 1.8, 5.9, 4.6, [
    ("Task:", "predict how many cycles an engine has left (C-MAPSS), or whether a machine fails within 24 h (Azure)."),
    ("Constraint:", "raw sensor data stays at each factory (contracts, competition, privacy)."),
    ("Problem:", "a model trained at one site transfers poorly to a new site."),
    ("Idea:", "federated learning shares what sites learn, not what they record; differential privacy bounds "
              "what the shared updates reveal."),
    ("Trust:", "technicians need a reason, so an LLM explains each prediction from knowledge-graph facts."),
], size=16)
picture(s, "rul_example.png", 6.8, 1.85, w=6.0)
text(s, 6.8, 4.45, 6.0, 0.6, "One FD001 engine: a compressor sensor drifts up as RUL falls. The target is capped at "
     "125 cycles because early wear is invisible.", size=12, color=MUTED, italic=True)
footer(s, 2)
notes(s, "RUL is the number of cycles left before failure. Explain the capped target: in early life the sensors show "
         "no wear, so the label is held at 125 and only falls once degradation is visible. The figure shows sensor "
         "s_11 (HPC outlet static pressure) rising as RUL falls.")

# 3 ------------------------------------------------------------------ research questions
s = new()
title(s, "Research questions", "What we test, and against what")
rqs = [("RQ1", "Does federated training beat each factory working alone, on a factory it never saw?"),
       ("RQ2", "How much is lost compared with pooling all raw data in one place?"),
       ("RQ3", "Does FedProx help when the factories' data differ (non-IID)?"),
       ("RQ4", "What does client-level differential privacy cost with only three factories?"),
       ("RQ5", "Do knowledge-graph facts make LLM explanations more specific without inventing facts?")]
for i, (k, q) in enumerate(rqs):
    y = 1.85 + i * 0.98
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.8), Inches(y), Inches(0.72), Inches(0.72))
    c.fill.solid()
    c.fill.fore_color.rgb = BLUE if i % 2 == 0 else ORANGE
    c.line.fill.background()
    tf = c.text_frame
    tf.text = k
    tf.paragraphs[0].runs[0].font.size = Pt(15)
    tf.paragraphs[0].runs[0].font.bold = True
    tf.paragraphs[0].runs[0].font.color.rgb = WHITE
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    text(s, 1.8, y + 0.1, 10.8, 0.6, q, size=19, color=INK)
footer(s, 3)
notes(s, "Local-only is the floor (no collaboration) and centralized is the ceiling (no privacy). Federated methods "
         "sit between them; the question is where. RQ4 and RQ5 cover the privacy mechanism and the explanation part.")

# 4 ------------------------------------------------------------------ data and clients
s = new()
title(s, "Data and clients", "Two public datasets; each client is one simulated factory; one factory is held out")
rows = [("Client", "What differs", "Train windows", "Test", "Role"),
        ("C-MAPSS FD001", "1 condition · HPC fault", "17,731", "100 engines", "train"),
        ("C-MAPSS FD002", "6 conditions · HPC fault", "46,219", "259 engines", "train"),
        ("C-MAPSS FD003", "1 condition · HPC + fan", "21,820", "100 engines", "train"),
        ("C-MAPSS FD004", "6 conditions · HPC + fan", "—", "248 engines", "held out"),
        ("Azure model1–3", "16 / 17 / 35 machines", "119k total", "20% latest hours", "train"),
        ("Azure model4", "32 machines", "—", "13,856 windows", "held out")]
table(s, 0.6, 1.75, [2.0, 2.7, 1.5, 1.75, 1.05], rows, size=13, bold_rows=(4, 6))
card(s, 9.85, 1.75, 2.9, 2.85, "Inputs", ["C-MAPSS: 24 features,", "30-cycle windows", "Azure: 9 features,",
                                         "24-hour windows"], BLUE, 14)
card(s, 9.85, 4.8, 2.9, 2.0, "Privacy", ["each client fits its", "own z-score"], ORANGE, 14)
text(s, 0.6, 5.0, 9.0, 1.8, ["C-MAPSS target: RUL capped at 125; test = last window of each engine.",
                              "Azure target: any component failure within the next 24 h (1.5% of windows); "
                              "temporal split, no look-ahead.",
                              "FD004 and model4 never train; they only receive the final model."], size=14, color=INK)
footer(s, 4)
notes(s, "C-MAPSS sub-datasets differ in operating conditions and fault modes, which gives a natural non-IID split. "
         "FD004 is the hardest subset: six conditions and two fault modes. Azure clients are machines grouped by model "
         "type. Every client normalises with statistics from its own training rows only, so no statistics are shared.")

# 5 ------------------------------------------------------------------ pipeline
s = new()
title(s, "System architecture", "Only model weights leave a factory; the unseen factory explains with its own graph")
for i, fd in enumerate(["FD001", "FD002", "FD003"]):
    y = 1.85 + i * 1.45
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(y), Inches(2.5), Inches(1.15))
    b.fill.solid()
    b.fill.fore_color.rgb = TINT
    b.line.color.rgb = BLUE
    b.line.width = Pt(1.5)
    text(s, 0.7, y + 0.08, 2.3, 0.4, f"Factory {fd}", size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(s, 0.7, y + 0.5, 2.3, 0.6, ["own data · own z-score", "LSTM · 1 local epoch"], size=12,
         align=PP_ALIGN.CENTER)
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(3.1), Inches(y + 0.57), Inches(4.0), Inches(3.75))
    c.line.color.rgb = MUTED
    c.line.width = Pt(1.75)
b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.0), Inches(2.75), Inches(2.6), Inches(2.0))
b.fill.solid()
b.fill.fore_color.rgb = TINT
b.line.color.rgb = ORANGE
b.line.width = Pt(1.5)
text(s, 4.1, 2.85, 2.4, 0.4, "Flower server", size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
text(s, 4.1, 3.3, 2.4, 1.4, ["FedAvg / FedProx", "+ DP: clip C = 5,", "Gaussian noise z", "10 rounds"], size=12,
     align=PP_ALIGN.CENTER)
for head, body, y, col in [("Unseen factory FD004", ["global model → RUL", "3 most deviating sensors"], 1.85, ORANGE),
                           ("Explanation", ["local KG: ≤ 12 facts, 3 hops", "LLM with vs. without KG facts",
                                            "automatic grounding check"], 4.05, ORANGE)]:
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.6), Inches(y), Inches(3.2), Inches(1.75))
    b.fill.solid()
    b.fill.fore_color.rgb = TINT
    b.line.color.rgb = col
    b.line.width = Pt(1.5)
    text(s, 7.7, y + 0.1, 3.0, 0.4, head, size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(s, 7.7, y + 0.55, 3.0, 1.2, body, size=12, align=PP_ALIGN.CENTER)
for x1, y1, x2, y2 in [(6.6, 3.5, 7.6, 2.7), (9.2, 3.6, 9.2, 4.05)]:
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = MUTED
    c.line.width = Pt(1.75)
text(s, 3.2, 1.95, 1.2, 0.4, "weights", size=12, color=MUTED, italic=True)
text(s, 7.0, 3.45, 1.3, 0.4, "final model", size=12, color=MUTED, italic=True)
text(s, 11.05, 1.9, 1.9, 4.0, ["Code map", "data/  models/", "fl/  privacy/", "kg/  llm/  eval/", "",
                               "one training loop", "for every method", "(engine.py)"], size=12, color=MUTED)
footer(s, 5)
notes(s, "Left to right: each training factory normalises and trains locally for one epoch, sends weights to the "
         "server, which averages them (optionally clipping and adding noise). After 10 rounds the unseen factory "
         "receives the model, predicts RUL, picks its most deviating sensors, retrieves facts from its own local "
         "graph and asks the LLM to explain. The same code paths run local, centralized and federated training.")

# 6 ------------------------------------------------------------------ methods
s = new()
title(s, "Methods", "One model, two federated strategies, one privacy mechanism, one explanation pipeline")
card(s, 0.6, 1.75, 5.95, 2.4, "Model", [
    "2-layer LSTM, 64 hidden units, dropout 0.2",
    f"{R.model_bytes() // 4:,} parameters = {R.model_bytes() / 1000:.0f} KB per transfer",
    "MSE loss (RUL) · BCE loss (failure within 24 h)"], BLUE, 14)
card(s, 6.8, 1.75, 5.95, 2.4, "Federated training (Flower 1.41)", [
    "10 rounds × 1 local epoch = 10 epochs (matched compute)",
    "FedAvg: average weighted by client windows",
    "FedProx: + (μ/2)·‖w − w_global‖², μ = 0.01"], ORANGE, 14)
card(s, 0.6, 4.35, 5.95, 2.4, "Differential privacy (client-level)", [
    "server clips each update to L2 norm C = 5",
    "adds Gaussian noise, std = z·C / 3 clients",
    "RDP accountant → ε at δ = 1e-5 (unweighted average)"], ORANGE, 14)
card(s, 6.8, 4.35, 5.95, 2.4, "Knowledge graph + LLM", [
    "schema: machine, component, sensor, error code,",
    "   failure mode, maintenance action (FD004: 279 nodes)",
    "Claude Opus 5.5 · with vs. without KG facts"], BLUE, 14)
footer(s, 6)
notes(s, "FedProx adds a proximal term that keeps each client near the global model, to limit client drift under "
         "non-IID data. For DP the server bounds each client's influence by clipping, then adds noise scaled to that "
         "bound; the accountant needs equal client weights, so the DP run uses an unweighted average. The C-MAPSS graph "
         "comes from the published sensor-to-module map and fault modes; the Azure graph from its error, failure and "
         "maintenance tables.")

# 7 ------------------------------------------------------------------ setup
s = new()
title(s, "Experimental setup and baselines", "Local-only is the floor, centralized is the ceiling")
bullets(s, 0.6, 1.8, 6.3, 4.8, [
    ("Local-only:", "each factory trains alone; scored on FD004 (no collaboration)."),
    ("Centralized:", "all raw training data pooled (no privacy)."),
    ("FedAvg / FedProx:", "federated, same model and budget."),
    ("FedAvg + DP:", "noise z = 0.1, plus a sweep z = 0.01 and 0.5."),
    ("Explanations:", "same prompt with and without KG facts."),
], size=16)
card(s, 7.2, 1.8, 5.5, 4.3, "Protocol", [
    "3 seeds (0, 1, 2) for every method",
    "mean ± std over seeds",
    f"paired Wilcoxon test on per-engine errors ({n_eng} FD004 engines)",
    "same model, data, epochs and seeds everywhere",
    "held-out factory never used for training or tuning",
    "metrics: RMSE, NASA score · F1, PR-AUC · bytes sent",
    "RTX 4060 (C-MAPSS) · Apple M2 (Azure, LLM)"], BLUE, 15)
footer(s, 7)
notes(s, "Fairness: every method sees the same 10 passes over the data, the same seeds and the same test engines. The "
         "NASA score penalises late predictions more than early ones. The whole C-MAPSS suite runs in under 5 minutes on "
         "one RTX 4060.")

# 8 ------------------------------------------------------------------ main result
s = new()
title(s, "Main result: FedAvg on an unseen factory", "RMSE on FD004 in cycles, mean over 3 seeds (lower is better)")
order = ["local", "fedavg_dp", "fedavg", "fedprox", "centralized"]
cd = CategoryChartData()
cd.categories = [SHORT[e] for e in order]
cd.add_series("RMSE", [round(R.rmse(e), 2) for e in order])
ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.7), Inches(7.6), Inches(5.0), cd).chart
style_chart(ch)
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
plot.data_labels.number_format = "0.0"
plot.data_labels.number_format_is_linked = False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size = Pt(11)
for i, e in enumerate(order):
    pt = plot.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = BLUE if e in ("fedavg", "fedprox") else GRAYB
stat(s, 8.7, 1.9, 4.2, f"{fa:.1f}", f"FedAvg RMSE (± {R.m('fedavg')[1]:.1f}); local-only {lo:.1f}, centralized {ce:.1f}")
stat(s, 8.7, 3.55, 4.2, f"{fa - lo:+.1f}", "cycles vs. every local model (Wilcoxon p < 1e-4 each)", BLUE)
stat(s, 8.7, 5.2, 4.2, f"{R.gap_closed('fedavg'):.0%}", f"of the local → centralized gap closed "
     f"(FedProx {R.gap_closed('fedprox'):.0%})", ORANGE)
footer(s, 8)
pl = ", ".join(f"{k} p = {v:.1e}" for k, v in p_local.items())
notes(s, f"FedAvg {R.f('fedavg')} vs local-only {R.f('local')}: per-engine Wilcoxon against each local model {pl}. "
         f"Centralized {R.f('centralized')} beats FedAvg (p = {p_cent:.1e}, n = {n_eng}): keeping data local costs about "
         f"{fa - ce:.0f} cycles. FedProx {R.f('fedprox')} vs FedAvg: p = {p_prox:.2f}, not significant. "
         f"DP at z = 0.1: {R.f('fedavg_dp')}, as bad as local-only.")

# 9 ------------------------------------------------------------------ convergence + site shift
s = new()
title(s, "Convergence and site shift", "Local models fit their own engines but fail at a new site")
cd = CategoryChartData()
nr = R.rounds("fedavg").shape[1]
cd.categories = [str(i) for i in range(nr)]
for e in ["fedavg", "fedprox", "fedavg_dp"]:
    cd.add_series(SHORT[e], [round(v, 2) for v in R.rounds(e).mean(0)])
cd.add_series("Centralized (final)", [round(ce, 2)] * nr)
cd.add_series("Local-only (final)", [round(lo, 2)] * nr)
ch = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.7), Inches(7.4), Inches(5.0), cd).chart
style_chart(ch, legend=True)
for ser, col, dash in zip(ch.plots[0].series, [BLUE, ORANGE, GRAYD, GRAYB, GRAYB],
                          [None, None, None, MSO_LINE.DASH, MSO_LINE.ROUND_DOT]):
    ser.format.line.color.rgb = col
    ser.format.line.width = Pt(2.25 if dash is None else 1.5)
    ser.smooth = False
    if dash:
        ser.format.line.dash_style = dash


        ser.marker.style = XL_MARKER_STYLE.NONE
    else:
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = col
        ser.marker.format.line.color.rgb = col
ch.category_axis.has_title = True
ch.category_axis.axis_title.text_frame.text = "FL round"
ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11)
lc = R.local_clients()
rows = [("Local model", "own test", "FD004")] + [(k, f"{v[2]:.1f}", f"{v[0]:.1f}") for k, v in lc.items()]
table(s, 8.4, 1.9, [2.0, 1.2, 1.2], rows, size=13, row_h=0.45)
text(s, 8.4, 3.95, 4.4, 2.6, [f"FedAvg and FedProx plateau by round {R.plateau_round('fedavg')} of {nr - 1}.",
                              "",
                              "FD002 is poor even at home: one z-score for six operating conditions hides the wear "
                              "signal."], size=14, color=INK)
footer(s, 9)
notes(s, "Left: mean held-out RMSE after each round (round 0 is the untrained model). Right: each local model is good "
         "on its own test engines (FD001 and FD003 about 15 cycles) and three times worse on FD004. That gap is the site "
         "shift federated learning is meant to reduce. FD002's poor home score points to per-condition normalisation as "
         "the most promising fix.")

# 10 ----------------------------------------------------------------- privacy + communication
s = new()
title(s, "Privacy–utility trade-off and communication cost", "With 3 factories, meaningful ε costs too much accuracy")
picture(s, "privacy_tradeoff.png", 0.6, 1.8, w=7.3)
card(s, 8.2, 1.75, 4.5, 2.5, "Differential privacy", [
    f"z = 0.01: ε = {R.eps('fedavg_dp_z0.01'):,.0f}, RMSE {R.rmse('fedavg_dp_z0.01'):.1f}",
    f"z = 0.1:   ε = {R.eps('fedavg_dp'):,.0f}, RMSE {R.rmse('fedavg_dp'):.1f}",
    f"z = 0.5:   ε = {R.eps('fedavg_dp_z0.5'):,.0f}, RMSE {R.rmse('fedavg_dp_z0.5'):.1f}",
    "→ clipping is cheap; the noise does the damage"], ORANGE, 13)
card(s, 8.2, 4.45, 4.5, 2.3, "Communication", [
    f"FL: {mb_fl:.1f} MB of weights (10 rounds)",
    f"Centralized: {mb_raw:.1f} MB of raw data once",
    "→ FL buys privacy, not bandwidth, at this size"], BLUE, 13)
footer(s, 10)
notes(s, "Client-level DP hides one client among the others; with three clients the noise needed for a small epsilon "
         "swamps the update. An epsilon in the hundreds is not a meaningful guarantee. At z = 0.01 RMSE is close to "
         "plain FedAvg, so clipping to norm 5 costs little. Communication: bytes = model size × clients × rounds × 2. "
         "The model stays 234 KB while raw data grows with every engine, so FL wins on bandwidth at scale.")

# 11 ----------------------------------------------------------------- Azure
s = new()
title(s, "Second dataset: Azure predictive maintenance", "Failure within 24 h on an unseen machine model, 3 seeds")
exps = ["local", "centralized", "fedavg", "fedprox"]
cd = CategoryChartData()
cd.categories = [SHORT[e] for e in exps]
cd.add_series("F1", [round(R.m(e, "f1", azure=True)[0], 3) for e in exps])
cd.add_series("PR-AUC", [round(R.m(e, "pr_auc", azure=True)[0], 3) for e in exps])
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.7), Inches(7.4), Inches(5.0), cd).chart
style_chart(ch, legend=True, fmt="0.00")
ch.value_axis.minimum_scale = 0.7
ch.value_axis.maximum_scale = 1.0
ch.plots[0].gap_width = 70
ch.plots[0].has_data_labels = True
ch.plots[0].data_labels.number_format = "0.000"
ch.plots[0].data_labels.number_format_is_linked = False
ch.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
ch.plots[0].data_labels.font.size = Pt(10)
for ser, col in zip(ch.plots[0].series, [GRAYB, BLUE]):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
alc = R.azure_local_clients()
best = max(alc, key=lambda k: alc[k][0])
card(s, 8.4, 1.75, 4.35, 2.45, "Finding", [
    f"FedAvg F1 {R.f('fedavg', 'f1', 3, True)}",
    f"Centralized {R.f('centralized', 'f1', 3, True)}",
    "→ FedAvg matches pooled data: machine models differ far less than C-MAPSS subsets"], BLUE, 13)
card(s, 8.4, 4.4, 4.35, 2.35, "Caveats", [
    f"best single site ({best}) alone: F1 {alc[best][0]:.3f}",
    f"FedProx worse here ({R.f('fedprox', 'f1', 3, True)}); μ untuned",
    "only 1.5% of windows are failures"], ORANGE, 13)
footer(s, 11)
notes(s, "Same pipeline, different task: binary classification with a 24-hour horizon on the Microsoft Azure PdM data. "
         "PR-AUC is preferred to ROC-AUC because positives are rare. Because the Azure machine models are similar, "
         "averaging loses little, unlike C-MAPSS where conditions and fault modes differ. Mention the caveats yourself.")

# 12 ----------------------------------------------------------------- explanations
s = new()
title(s, "Grounded explanations", f"Claude Opus 5.5 explained {len(R.claude)} FD004 engines, with and without KG facts")
stat(s, 0.7, 1.8, 3.6, f"{gw['entities_named']:.1f} vs {gwo['entities_named']:.1f}", "KG entities named per explanation, "
     "with vs. without KG facts", BLUE)
stat(s, 0.7, 3.45, 3.6, f"{gw['grounding_rate']:.0%}", f"of named entities were in the evidence ({uns} of {named} "
     "unsupported)", ORANGE)
ex = R.claude[0]
card(s, 4.6, 1.75, 8.15, 3.3, f"{ex['machine']}: predicted {ex['prediction']:.0f} cycles, true {ex['y_true']:.0f}", [
    "“All three top deviations are small (|z| ≤ 0.34) … s_2 (LPC outlet temperature T24) is slightly below normal. "
    "That does not match typical LPC deterioration … The evidence does not support a specific failing component.”",
    "Next step it recommends: review the HPC sensors (s_3, s_11, s_14, s_17), all named from the KG facts."],
     BLUE, 13)
card(s, 4.6, 5.25, 8.15, 1.5, "The one unsupported entity", [
    "“HPC degradation”: correct domain knowledge, but the 12-fact budget (half spent on “has component”) never "
    "passed it in."], ORANGE, 13)
text(s, 0.7, 5.25, 3.6, 1.5, "Grounding check: every KG entity an explanation names must appear in its prompt.",
     size=13, color=MUTED, italic=True)
footer(s, 12)
notes(s, "With KG facts Claude names specific components, sensors and their physical meaning; without them it can only "
         "repeat sensor ids. The grounding rate is an entity-level hallucination proxy, not a usefulness score. Point out "
         "that Claude honestly says the deviations are too small to explain the prediction; that is evidence the "
         "per-client z-score hides degradation on FD004. Full texts: results/explanations_claude.json.")

# 13 ----------------------------------------------------------------- conclusion
s = new(dark=True)
title(s, "Limitations, conclusion and future work", dark=True)
concl = [
    f"FedAvg cuts RMSE on an unseen factory from {lo:.1f} to {fa:.1f} without moving raw data — about half the gap to "
    f"pooling ({ce:.1f}). On Azure it matches pooling.",
    "FedProx brought no significant gain; client-level DP gives no useful ε with 3 factories.",
    f"KG facts make explanations specific ({gw['entities_named']:.1f} vs {gwo['entities_named']:.1f} entities) and "
    f"{gw['grounding_rate']:.0%} grounded.",
    "Limitations: 3 clients, simulation on one machine, coarse per-client z-score, untuned μ, 10 explained engines, "
    "no human rating.",
    "Future: per-condition normalisation, many more factories (meaningful DP), secure aggregation, "
    "better fact ranking, human evaluation.",
]
tb = s.shapes.add_textbox(Inches(0.6), Inches(1.6), Inches(12), Inches(5.2)).text_frame
tb.word_wrap = True
for i, c in enumerate(concl):
    p = tb.paragraphs[0] if i == 0 else tb.add_paragraph()
    p.space_after = Pt(14)
    r0 = p.add_run()
    r0.text = "●  "
    r0.font.color.rgb = BLUE if i % 2 == 0 else ORANGE
    r0.font.size = Pt(14)
    r = p.add_run()
    r.text = c
    r.font.size, r.font.color.rgb, r.font.name = Pt(18), WHITE, BODY
footer(s, 13, dark=True)
notes(s, "Be honest about scope: FedAvg, FedProx and DP-FedAvg are standard methods; the contribution is the "
         "controlled comparison on an unseen factory, the privacy and communication accounting, and the KG-grounded "
         "explanation pipeline with an automatic grounding check.")

# 14 ----------------------------------------------------------------- reproducibility
s = new()
title(s, "Reproducibility and references")
card(s, 0.6, 1.6, 6.0, 4.3, "Run everything", [
    "git clone github.com/amer676/fedkg-maint",
    "make install && make data-cmapss",
    "make test       # 5 smoke tests, < 1 min",
    "make results    # all runs → results/RESULTS.md",
    "",
    "configs/*.yaml — every hyper-parameter",
    "seeds 0, 1, 2 · < 5 min on one RTX 4060",
    "keys only in .env (never committed)"], BLUE, 14)
refs = ["[1] McMahan et al. (FedAvg), AISTATS 2017", "[2] Li et al. (FedProx), MLSys 2020",
        "[3] Beutel et al. (Flower), arXiv:2007.14390", "[4] McMahan et al. (DP-FedAvg), ICLR 2018",
        "[5] Mironov (Rényi DP), CSF 2017", "[6] Saxena et al. (C-MAPSS), PHM 2008",
        "[7] Zheng et al. (LSTM for RUL), ICPHM 2017", "[8] Lewis et al. (RAG), NeurIPS 2020",
        "[9] Hochreiter & Schmidhuber (LSTM), 1997", "Full list in the report."]
text(s, 7.0, 1.7, 5.8, 5.0, refs, size=13, color=INK)
footer(s, 14)
notes(s, "Offer a live demo: make test runs in under a minute; make fedavg ARGS=\"--set fl.num_rounds=3 name=demo\" "
         "shows a short federated run with per-round held-out RMSE.")

DELIV.mkdir(exist_ok=True)
out = DELIV / "FedKG_Maint_Presentation.pptx"
prs.core_properties.author = "Amer Abdelhamid"
prs.core_properties.title = "Federated Predictive Maintenance with Knowledge-Graph-Grounded Explanations"
prs.save(out)
print("slides written to", out)
