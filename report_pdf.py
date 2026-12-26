"""
report_pdf.py - RiceLens
Membuat laporan PDF hasil identifikasi (dipanggil dari app.py).
Butuh paket reportlab (pip install reportlab).
Isi laporan hanya berasal dari hasil prediksi yang sedang ditampilkan dan teks
di disease_info.py; tidak ada angka lain yang ditambahkan.
"""
import io
from datetime import datetime
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageOps

from disease_info import DISCLAIMER, get_info

HIJAU = "#1B5E20"


def _jpeg_bytes(img_pil, max_side=700):
    im = ImageOps.exif_transpose(img_pil).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    buf.seek(0)
    return buf, im.size


def build_report(img_pil, probs, class_names, model_label, low_conf=0.60, app_name="RiceLens"):
    """Kembalikan isi PDF (bytes)."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image as RLImage, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    probs = np.asarray(probs, dtype=float)
    order = np.argsort(probs)[::-1]
    top = int(order[0])
    name = class_names[top]
    info = get_info(name)
    conf = float(probs[top])

    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor(HIJAU), fontSize=22,
                        alignment=TA_LEFT, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor(HIJAU), fontSize=13,
                        spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11.5, textColor=colors.HexColor("#555555"))
    warn = ParagraphStyle("warn", parent=body, backColor=colors.HexColor("#FFF8E1"),
                          borderColor=colors.HexColor("#F9A825"), borderWidth=0.8, borderPadding=6,
                          fontSize=9.5, leading=13)

    def P(t, st=body):
        return Paragraph(escape(str(t)), st)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title=f"{app_name} - Hasil Identifikasi", author=app_name)
    s = []
    s.append(Paragraph(escape(app_name), h1))
    s.append(P("Laporan Hasil Identifikasi Awal Penyakit Daun Padi", body))
    s.append(P("Dibuat: " + datetime.now().strftime("%d-%m-%Y %H:%M") + "   |   Model: " + model_label, small))
    s.append(Spacer(1, 10))

    jpg, (w, h) = _jpeg_bytes(img_pil)
    max_w, max_h = 7.5 * cm, 7.5 * cm
    sc = min(max_w / w, max_h / h)
    pic = RLImage(jpg, width=w * sc, height=h * sc)

    hasil = [
        Paragraph("Prediksi", small),
        Paragraph(f'<font size="15" color="{HIJAU}"><b>{escape(info["nama"])}</b></font>', body),
        P(info["nama_inggris"], small),
        Spacer(1, 6),
        Paragraph(f"Keyakinan model: <b>{conf * 100:.2f}%</b>", body),
        Spacer(1, 6),
        Paragraph("Jenis: " + escape(info["jenis"]), body),
        Paragraph("Penyebab: " + escape(info["penyebab"]), body),
    ]
    t = Table([[pic, hasil]], colWidths=[8 * cm, 9 * cm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    s.append(t)

    if conf < low_conf:
        s.append(Spacer(1, 8))
        s.append(P("Peringatan: keyakinan model rendah, sehingga hasil ini kurang dapat diandalkan. "
                   "Coba foto yang lebih jelas (satu daun, cahaya cukup, fokus pada bagian bergejala) "
                   "atau konsultasikan dengan ahli.", warn))

    s.append(Paragraph("3 Kemungkinan Teratas", h2))
    rows = [["No", "Kategori", "Keyakinan"]]
    for i, k in enumerate(order[:3], 1):
        rows.append([str(i), get_info(class_names[int(k)])["nama"], f"{probs[k] * 100:.2f}%"])
    tb = Table(rows, colWidths=[1.2 * cm, 11 * cm, 4 * cm])
    tb.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(HIJAU)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CFD8CF")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F8F1")]),
        ("ALIGN", (2, 0), (2, -1), "RIGHT"),
    ]))
    s.append(tb)
    s.append(Spacer(1, 8))
    s.append(P("Catatan penting: " + DISCLAIMER, warn))
    s.append(Spacer(1, 4))
    s.append(P("Model hanya mengenal 10 kategori dan tidak memiliki kelas 'bukan daun padi'. Foto selain "
               "daun padi tetap akan diberi salah satu kelas, sehingga tingkat keyakinan bukan jaminan "
               "kebenaran.", small))

    s.append(Paragraph("Tentang " + escape(info["nama"]), h2))
    if info["deskripsi"]:
        s.append(P(info["deskripsi"]))
    if info["ciri"]:
        s.append(Spacer(1, 4))
        s.append(P("Ciri-ciri pada tanaman:", body))
        for c in info["ciri"]:
            s.append(Paragraph("&bull; " + escape(c), ParagraphStyle("li", parent=body, leftIndent=12,
                                                                     firstLineIndent=-8)))
    if info["catatan"]:
        s.append(Spacer(1, 4))
        s.append(P(info["catatan"], small))

    if info["referensi"]:
        s.append(Paragraph("Referensi", h2))
        for r in info["referensi"]:
            s.append(Paragraph("&bull; " + escape(r["judul"]) + "<br/>"
                               f'<font size="8" color="#1565C0">{escape(r["url"])}</font>',
                               ParagraphStyle("ref", parent=small, leftIndent=12, firstLineIndent=-8)))


    doc.build(s)
    return buf.getvalue()
