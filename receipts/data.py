"""CORD v2 ground truth, amount normalisation and the target JSON.

Amount rules (CORD prices are Indonesian rupiah):
1. "Rp", "IDR", "@", spaces and a trailing ",-" or ".-" are dropped.
2. A leading "-" or surrounding parentheses make the amount negative.
3. If the last "." or "," is followed by one or two digits, it is the decimal point.
4. Every other "." or "," is a thousands separator and must be followed by exactly three digits.
5. Anything else (letters, two numbers, "2x1.000") is not an amount.
"""
import json
import re
import unicodedata

SCALARS = ("subtotal", "tax", "service", "discount", "total")
ITEM_KEYS = ("name", "count", "price")
# field: where it is in CORD's gt_parse (first key that is present wins)
SOURCES = {"subtotal": ("sub_total", "subtotal_price"), "tax": ("sub_total", "tax_price", "tax_and_service"),
           "service": ("sub_total", "service_price"), "discount": ("sub_total", "discount_price"),
           "total": ("total", "total_price")}


def amount(value):
    """Number for a printed amount, or None."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value) if value == int(value) else float(value)
    if not isinstance(value, str):
        return None
    s = re.sub(r"rp\.?|idr|[\s@]", "", unicodedata.normalize("NFKC", value), flags=re.I)
    s = re.sub(r"[.,]-$", "", s)
    negative = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = s.strip("()").lstrip("-:")
    m = re.fullmatch(r"(\d+(?:[.,]\d{3})*)(?:[.,](\d{1,2}))?", s)
    if not m:
        return None
    number = float(re.sub(r"[.,]", "", m[1]) + "." + (m[2] or "0"))
    number = -number if negative else number
    return int(number) if number == int(number) else number


def count(value):
    """Quantity from text such as "2", "2x", "x2" or "1.00 x"."""
    m = re.search(r"\d+(?:[.,]\d+)?", str(value)) if value is not None else None
    if not m:
        return None
    number = float(m[0].replace(",", "."))
    return int(number) if number == int(number) else number


def name(value):
    """Item name for comparison: case, spacing and edge punctuation do not count."""
    if not isinstance(value, str):
        return None
    s = " ".join(unicodedata.normalize("NFKC", value).casefold().split()).strip(" .:;,*-")
    return s or None


def _list(x):
    return x if isinstance(x, list) else [] if x is None else [x]


def _text(x):
    """A value that CORD splits over several lines, as one string."""
    s = " ".join(str(v) for v in _list(x) if isinstance(v, (str, int, float))).strip()
    return s or None


def _first(x, parse):
    """The first of possibly several values that parses, else the first one."""
    values = [str(v) for v in _list(x) if isinstance(v, (str, int, float))]
    return next((v for v in values if parse(v) is not None), values[0] if values else None)


def gold_fields(gt_parse):
    """The target JSON, with the printed strings. Priced or named sub-items become items of their own."""
    items = []

    def add(entry):
        if not isinstance(entry, dict):
            return
        item = {"name": _text(entry.get("nm")), "count": _first(entry.get("cnt"), count),
                "price": _first(entry.get("price"), amount)}
        if item["name"] or item["price"]:
            items.append(item)
        for sub in _list(entry.get("sub")):
            add(sub)

    for entry in _list(gt_parse.get("menu")):
        add(entry)
    out = {"items": items}
    for field, (group, *keys) in SOURCES.items():
        blocks = [b for b in _list(gt_parse.get(group)) if isinstance(b, dict)]
        found = [v for k in keys for b in blocks for v in _list(b.get(k))]
        out[field] = _first(found, amount)
    return out


def normalise(raw):
    """Comparable values from a target or predicted JSON object. Item order and positions are kept."""
    items = []
    for item in _list(raw.get("items")):
        item = item if isinstance(item, dict) else {}
        items.append({"name": name(item.get("name")), "count": count(item.get("count")),
                      "price": amount(item.get("price"))})
    return {"items": items, **{f: amount(raw.get(f)) for f in SCALARS}}


def dumps(raw):
    return json.dumps(raw, ensure_ascii=False, separators=(",", ":"))


def printed(valid_line):
    """Everything annotated on the receipt: (amounts, letters and digits run together)."""
    amounts, texts = set(), []
    for line in valid_line:
        words = [str(w.get("text", "")) for w in line.get("words", [])]
        texts += words
        for text in words + ["".join(words)]:
            for part in [text, *re.findall(r"\d[\d.,]*\d|\d", text)]:
                value = amount(part)
                if value is not None:
                    amounts.add(abs(value))
    return amounts, squash("".join(texts))


def squash(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def parse_row(rid, ground_truth, image):
    """One receipt. `image` is a function returning a PIL image, so images are read when needed."""
    truth = json.loads(ground_truth)
    raw = gold_fields(truth["gt_parse"])
    amounts, text = printed(truth.get("valid_line", []))
    return {"id": rid, "raw": raw, "gold": normalise(raw), "amounts": amounts, "text": text, "image": image}


def load(split, cache, limit=None, seed=0):
    """Receipts of "train", "validation" or "test"."""
    import random

    from datasets import load_dataset

    ds = load_dataset("naver-clova-ix/cord-v2", split=split, cache_dir=str(cache))
    index = list(range(len(ds)))
    if limit:
        index = sorted(random.Random(seed).sample(index, min(limit, len(index))))
    truths = ds.remove_columns("image")
    return [parse_row(f"{split}-{i}", truths[i]["ground_truth"],
                      lambda i=i: ds[i]["image"].convert("RGB")) for i in index]
