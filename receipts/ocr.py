"""Classical baseline: an open OCR engine (RapidOCR) and layout rules."""
import re

from .data import SCALARS, amount, count, dumps

# Checked in this order; English and Indonesian words seen on receipts.
KEYWORDS = (
    ("skip", r"total\s*(item|qty|menu)|item\(?s\)?\s*:|cash|tunai|change|kembali|card|kartu|debit|credit|qris"),
    ("subtotal", r"sub\s*-?\s*t(o)?t(a)?l"),
    ("discount", r"disc|diskon|potongan"),
    ("service", r"service|serv\.?\s*ch|svc"),
    ("tax", r"\btax|pajak|\bpb\s*1|ppn|p\.?b\.?1"),
    ("total", r"total|jumlah|amount due"),
)
PRICE = re.compile(r"(?:rp\.?\s*)?-?\(?\d{1,3}(?:[.,]\s?\d{3})+(?:[.,]\d{1,2})?\)?(?:,-)?$|(?:rp\.?\s*)?-?\d{3,}$",
                   re.I)
QUANTITY = re.compile(r"^(\d{1,2})\s*[xX]\b\s*|^(\d{1,2})\s+(?=\D)|\s+[xX]\s*(\d{1,2})$|\s+(\d{1,2})\s*[xX]?$")
CHOICES = [{"row": r, "min_price": m, "join": j} for r in (0.4, 0.6, 0.8) for m in (100, 1000)
           for j in (True, False)]


def read(engine, image):
    """Text boxes [x left, y top, y bottom, text, score] of one image."""
    import numpy as np

    out = engine(np.asarray(image)[:, :, ::-1])  # RapidOCR expects BGR arrays
    if out.boxes is None:
        return []
    return [[float(min(p[0] for p in box)), float(min(p[1] for p in box)), float(max(p[1] for p in box)),
             text, float(score)] for box, text, score in zip(out.boxes, out.txts, out.scores)]


def engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def lines(boxes, overlap):
    """Group boxes whose vertical centres are within `overlap` box heights, then read left to right."""
    rows = []
    for box in sorted(boxes, key=lambda b: b[1] + b[2]):
        centre, height = (box[1] + box[2]) / 2, box[2] - box[1]
        if rows and abs(centre - rows[-1][0]) <= overlap * height:
            rows[-1][1].append(box)
        else:
            rows.append([centre, [box]])
        rows[-1][0] = sum((b[1] + b[2]) / 2 for b in rows[-1][1]) / len(rows[-1][1])
    return [(" ".join(b[3] for b in sorted(row)), min(b[4] for b in row)) for _, row in rows]


def split_price(text, minimum):
    """(rest of the line, amount string or None)."""
    m = PRICE.search(text.strip())
    if not m or amount(m[0]) is None or abs(amount(m[0])) < minimum:
        return text.strip(), None
    return text.strip()[:m.start()].strip(" :="), m[0]


def parse(boxes, row, min_price, join):
    """(JSON text, confidence per field) from OCR boxes. Confidence is the line's lowest OCR score."""
    receipt, conf = {"items": [], **{f: None for f in SCALARS}}, {f: 1.0 for f in SCALARS}
    summary, waiting = False, None
    for text, score in lines(boxes, row):
        rest, price = split_price(text, min_price)
        kind = next((k for k, pattern in KEYWORDS if re.search(pattern, text, re.I)), None)
        if kind:
            summary = True
            if kind != "skip" and price and receipt[kind] is None:
                receipt[kind], conf[kind] = price, score
            waiting = None
            continue
        if summary:
            continue
        if not price:
            waiting = (text, score) if re.search(r"[^\W\d_]{2}", text) else None
            continue
        quantity, unit = None, re.search(r"(\d{1,2})\s*[xX@]\s*@?\s*[\d.,]+$", rest)
        if unit:  # "2 x 15.000" before the line total
            quantity, rest = unit[1], rest[:unit.start()].strip()
        else:
            m = QUANTITY.search(rest)
            if m:
                quantity = next(g for g in m.groups() if g)
                rest = (rest[:m.start()] + " " + rest[m.end():]).strip()
        rest = split_price(rest, min_price)[0]  # a unit price column
        if not re.search(r"[^\W\d_]", rest) and join and waiting:
            rest, score = waiting[0], min(score, waiting[1])
        waiting = None
        if re.search(r"[^\W\d_]", rest):
            n = len(receipt["items"])
            receipt["items"].append({"name": rest, "count": None if count(quantity) is None else quantity,
                                     "price": price})
            conf.update({f"items.{n}.{k}": score for k in ("name", "count", "price")})
    return dumps(receipt), conf


def records(rows, scans, choice):
    """Prediction records from saved scans, in the order of `rows`."""
    out = []
    for r, scan in zip(rows, scans):
        text, conf = parse(scan["boxes"], **choice)
        out.append({"id": r["id"], "output": text, "conf": conf, "seconds": scan["seconds"]})
    return out
