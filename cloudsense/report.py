"""A4 PDF report of CloudSense results: what the models found and how they got there.

    from cloudsense.report import make_report
    pdf_bytes = make_report([("photo.jpg", pil_image, result)], service)    # result = InferenceService.predict_image(...)

    python -m cloudsense.predict photo1.jpg photo2.jpg --pdf report.pdf

One summary page (when there are several photos), then one page per photo: the photo, the cloud-coverage map and
the Grad-CAM heat map; the sky category with probabilities, the cloud type by name, coverage and oktas, the hint;
and the step-by-step process with the actual settings. The last page gives the models' measured accuracy and limits.
"""
import io
import time

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

INK, MUTED, LINE, ACCENT = colors.HexColor("#1f2937"), colors.HexColor("#6b7280"), colors.HexColor("#d1d5db"), \
    colors.HexColor("#2563eb")
_ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=_ss["Title"], fontSize=20, leading=24, textColor=INK, alignment=0, spaceAfter=2)
H2 = ParagraphStyle("h2", parent=_ss["Heading2"], fontSize=12.5, leading=15, textColor=INK, spaceBefore=8, spaceAfter=4)
BODY = ParagraphStyle("body", parent=_ss["BodyText"], fontSize=9.5, leading=12.5, textColor=INK)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10, textColor=MUTED)
CAP = ParagraphStyle("cap", parent=SMALL, alignment=1)

ACCURACY = [
    ("Sky category (6 classes)", "MobileNetV2 + ViT-Small ensemble", "98.3% on the Cloud-ImVN test set; 69.4% on own "
                                                                      "Bengaluru photos (tested on unseen days)"),
    ("Cloud type by name (11)", "MobileNetV2 + ViT-Small on CCSN", "about 51% - a suggestion, not a verdict"),
    ("Sky coverage", "U-Net on SWIMSEG", "IoU 0.843, 93.1% of photos within ±2 oktas (daytime test days)"),
]
LIMITS = [
    "Trained on daytime skies. Evening and sunset photos are harder: coverage can read far too high on a plain dusk sky.",
    "Buildings, trees and ground in the photo are counted as cloud by the coverage model - photograph the sky only.",
    "Patterned, thin white and thick white clouds are the least reliable sky categories on real phone photos.",
    "The hint is a rule of thumb about the cloud type, not a weather forecast.",
]


def _rl_image(img, width_cm):
    img = img.convert("RGB")
    img.thumbnail((900, 900))  # keeps the PDF small; 900 px is sharp at this print size
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    w = width_cm * cm
    return RLImage(buf, width=w, height=w * img.height / img.width)


def _short(name):
    return name.split("-", 1)[-1] if "-" in name[:3] else name


def _prob_table(rows, width):
    """name | percent | bar, one row per (name, probability)."""
    data = []
    for i, (name, p) in enumerate(rows):
        bar = Table([[""]], colWidths=[max(0.02, p) * width * 0.33], rowHeights=[0.28 * cm])
        bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), ACCENT if i == 0 else colors.HexColor("#93c5fd"))]))
        data.append([Paragraph(_short(name), BODY), f"{p:.0%}", bar])
    t = Table(data, colWidths=[width * 0.5, width * 0.15, width * 0.35])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    return t


def _kv_table(rows, width):
    t = Table([[Paragraph(f"<b>{k}</b>", BODY), Paragraph(str(v), BODY)] for k, v in rows],
              colWidths=[width * 0.32, width * 0.68])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -2), 0.4, LINE),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    return t


def _pretty(text):
    for a, b in (("mobilenetv2_100", "MobileNetV2"), ("vit_small_patch16_224", "ViT-Small/16"), ("CNN", "MobileNetV2"),
                 ("ViT", "ViT-Small/16")):
        text = text.replace(a, b) if a not in ("CNN", "ViT") or text == a else text
    return text


def _process(res, info, img_size):
    tc = (info or {}).get("type_classifier") or {}
    models = _pretty(tc.get("backend") or "not available")
    tta = "the photo and its mirror image are both classified and averaged" if tc.get("tta") else "single pass"
    if res.get("coverage_method") == "unet":
        coverage_how = ("U-Net: the photo is resized to 256x256, every pixel gets a cloud probability, and pixels at "
                        "or above 0.5 count as cloud. ")
    else:
        coverage_how = ("Colour threshold (no U-Net available): pixels are split into blue sky and white/grey cloud "
                        "by their blue-red ratio. ")
    steps = [
        ("1. Prepare the photo", f"Converted to RGB, resized to {img_size}x{img_size} pixels and normalised with "
                                 "ImageNet mean and standard deviation."),
        ("2. Sky category (Module A/D)", f"{models}. Each model outputs a probability for the 6 categories; {tta}; "
                                         "the models' probabilities are averaged and the highest one wins."),
        ("3. Cloud type by name", "Two models trained on CCSN (11 WMO cloud types) do the same; skipped and shown "
                                  "as 'No cloud' when step 2 says clear sky." if res.get("genus") else
                                  "Not available for this run."),
        ("4. Sky coverage (Module B)", coverage_how + f"Coverage = cloud pixels / sky pixels = "
                                       f"{res['coverage_percent']}%, i.e. {res['oktas']} oktas (eighths of the sky)."),
        ("5. Explanation (Grad-CAM)", "The gradient of the winning category is traced back to the CNN's last "
                                      "convolution layer; red areas in the heat map pushed the decision most."),
        ("6. Hint", "Looked up from the sky category (rule of thumb, not a forecast)."),
    ]
    return steps


def _photo_page(name, img, res, info, width):
    out = [Paragraph(f"Photo: {name}", H2)]
    pics = [_rl_image(img, 5.6), _rl_image(res["overlay"], 5.6)]
    caps = [Paragraph("Photo", CAP), Paragraph(f"Cloud pixels in red ({res['coverage_method']})", CAP)]
    if res.get("gradcam") is not None:
        pics.append(_rl_image(res["gradcam"], 5.6))
        caps.append(Paragraph("Grad-CAM: where the model looked", CAP))
    g = Table([pics, caps], colWidths=[width / 3] * 3)
    g.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    out += [g, Spacer(1, 6)]

    top = res["types"][0] if res.get("types") else None
    summary = [("Sky category", f"{_short(top[0])} ({top[1]:.0%})" if top else "no classifier available"),
               ("Cloud type by name", f"{res['genus'][0][0]} ({res['genus'][0][1]:.0%})" if res.get("genus") else "-"),
               ("Sky coverage", f"{res['coverage_percent']}%  -  {res['oktas']} / 8 oktas"),
               ("Hint", res.get("hint") or "-")]
    out += [Paragraph("Results", H2), _kv_table(summary, width)]

    cols = []
    if res.get("types"):
        cols.append([Paragraph("Sky category - top 3", BODY), _prob_table(res["types"], width / 2 - 0.4 * cm)])
    if res.get("genus") and len(res["genus"]) > 1:
        cols.append([Paragraph("Cloud type by name - top 3 (CCSN)", BODY), _prob_table(res["genus"], width / 2 - 0.4 * cm)])
    if cols:
        while len(cols) < 2:
            cols.append(["", ""])
        pt = Table([[c[0] for c in cols], [c[1] for c in cols]], colWidths=[width / 2] * 2)
        pt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
        out += [Spacer(1, 6), pt]

    out += [Paragraph("How the model got this", H2),
            _kv_table(_process(res, info, (info or {}).get("img_size", 224)), width)]
    return out


def make_report(items, service=None, title="CloudSense report"):
    """items: list of (name, PIL image, result dict from InferenceService.predict_image). Returns PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.5 * cm, title=title, author="CloudSense")
    width = A4[0] - doc.leftMargin - doc.rightMargin
    info = service.model_info() if service is not None else {}
    stamp = time.strftime("%d %b %Y, %H:%M")
    story = [Paragraph(title, H1),
             Paragraph(f"Cloud type, sky coverage and an explanation from ground-level sky photos. Generated {stamp}. "
                       f"{len(items)} photo{'s' if len(items) != 1 else ''}.", SMALL), Spacer(1, 8)]

    if len(items) > 1:
        rows = [["#", "Photo", "Sky category", "Cloud type by name", "Coverage", "Oktas"]]
        for i, (name, _, r) in enumerate(items, 1):
            t = r["types"][0] if r.get("types") else None
            rows.append([str(i), Paragraph(name, SMALL), f"{_short(t[0])} ({t[1]:.0%})" if t else "-",
                         r["genus"][0][0] if r.get("genus") else "-", f"{r['coverage_percent']}%", str(r["oktas"])])
        st = Table(rows, colWidths=[0.7 * cm, width * 0.25, width * 0.26, width * 0.24, width * 0.1, width * 0.08],
                   repeatRows=1)
        st.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f4f6")),
                                ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story += [Paragraph("Summary", H2), st, PageBreak()]

    for name, img, res in items:
        story += _photo_page(name, img, res, info, width)
        story.append(PageBreak())

    story += [Paragraph("About these results", H2), Paragraph("Measured accuracy of the models used:", BODY)]
    acc = Table([[Paragraph(f"<b>{h}</b>", SMALL) for h in ("What", "Model", "Measured on held-out data")]] +
                [[Paragraph(c, BODY) for c in r] for r in ACCURACY],
                colWidths=[width * 0.25, width * 0.3, width * 0.45])
    acc.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f4f6")),
                             ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [acc, Spacer(1, 6), Paragraph("Limitations", H2)]
    story += [Paragraph(f"- {x}", BODY) for x in LIMITS]
    story += [Spacer(1, 10), Paragraph("CloudSense - github.com/RohithKumar086/CloudSense", SMALL)]

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(d.leftMargin, 0.9 * cm, f"CloudSense report - {stamp}")
        canvas.drawRightString(A4[0] - d.rightMargin, 0.9 * cm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
