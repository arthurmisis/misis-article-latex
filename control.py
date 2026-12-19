"""Generate and evaluate an independent synthetic test of field visibility."""
from itertools import product
from pathlib import Path
import fitz
import numpy as np
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
QUESTIONS = {"color": "What color is the square?",
             "date": "What is the expiration date?"}
COLORS = ("#2153ad", "#bd3324", "#078245", "#8542a0")
DATES = ("03.01.27", "16.02.29", "04.05.28", "21.07.30", "08.09.27", "12.11.28")


def build():
    """Each PDF page is one 240 x 90 pt stimulus. No underlying hidden text."""
    sheet = Canvas(str(ROOT / "cards.pdf"), pagesize=(240, 90), invariant=1)
    sheet.setTitle("Field visibility | 24 paired layouts")
    rows = []
    for i, (color, date) in enumerate(product(COLORS, DATES)):
        for mode in range(2):
            sheet.setStrokeColorRGB(.18, .24, .33)
            sheet.setLineWidth(1.5)
            sheet.roundRect(2, 2, 236, 86, 8)
            sheet.line(92, 3, 92, 87)
            sheet.setFillColorRGB(.18, .24, .33)
            sheet.setFont("Helvetica-Bold", 10)
            sheet.drawCentredString(47, 68, "COLOR")
            sheet.drawCentredString(165, 68, "EXP")
            if mode == 0:
                sheet.setFillColor(color)
                sheet.rect(17 + 4*(i % 6), 14, 40, 40, fill=1, stroke=0)
            else:
                sheet.setFont("Helvetica-Bold", 21)
                sheet.drawCentredString(165, 18 + 5*(i // 6), date)
            sheet.showPage()
            for field, q in QUESTIONS.items():
                rows.append(dict(layout=i+1, page=2*i+mode+1, field=field,
                                 question=q, answerable=int((field == "color") == (mode == 0))))
    sheet.save()
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "control.csv", index=False, lineterminator="\n")


def check(model=None):
    """The visual rule gets pixels and question only, never layout, target or page number."""
    frame = pd.read_csv(ROOT / "control.csv")
    assert len(frame) == 96 and frame.groupby("question").answerable.sum().eq(24).all()
    assert frame.groupby("page").answerable.sum().eq(1).all()
    regions = {QUESTIONS["color"]: (9, 29, 86, 82), QUESTIONS["date"]: (99, 29, 231, 82)}
    with fitz.open(ROOT / "cards.pdf") as pdf:
        assert len(pdf) == 48
        images = [np.frombuffer(p.get_pixmap(colorspace=fitz.csRGB).samples,
                                dtype=np.uint8).reshape(90, 240, 3) for p in pdf]
    assert len({im.tobytes() for im in images}) == 48
    def has_mark(im, question):
        x1, y1, x2, y2 = regions[question]
        return int(np.any(im[y1:y2, x1:x2].max(axis=2) < 200))
    preds = [has_mark(images[row.page-1], row.question) for row in frame.itertuples()]
    target = frame.answerable.to_numpy()
    print("control visual errors", np.count_nonzero(preds != target))
    assert np.array_equal(preds, target)
    if model is not None:
        score = model.predict_proba(frame.question)[:, 1]
        print("control text scores", dict(zip(frame.question, score)))
        errors = np.count_nonzero((score >= .5) != target)
        print("control text errors, AP", errors, average_precision_score(target, score))
        assert errors == 48 and average_precision_score(target, score) == .5


if __name__ == "__main__":
    build()
    check()
