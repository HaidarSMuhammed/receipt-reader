"""Scores for predicted receipts and paired bootstrap intervals.

Matching is by multisets, per receipt, after normalisation:
- line items: (name, price) pairs; "item_strict" also needs the count;
- "valid_json" means the answer is the JSON object and nothing else; "readable_json" also accepts a receipt
  object inside other text, such as a code fence, and all other scores are computed on what is readable;
- field F1: item_name, item_count, item_price and each scalar field; "micro" pools them all.
An invented value is a predicted amount or item name that is not in the annotated text of the receipt.
Counts are not checked for this, because a count of 1 is often implied and not printed.
"""
import json
from collections import Counter

import numpy as np

from .data import ITEM_KEYS, SCALARS, normalise, squash

FIELDS = tuple(f"item_{k}" for k in ITEM_KEYS) + SCALARS
GROUPS = FIELDS + ("line_item", "item_strict")
COLS = ("n", "valid", "readable", "exact", "total_ok", "total_n", "invented", "values") + tuple(
    f"{g}.{k}" for g in GROUPS for k in ("tp", "pred", "gold"))


def is_receipt(x):
    plain = (str, int, float, type(None))
    return (isinstance(x, dict) and isinstance(x.get("items"), list) and all(f in x for f in SCALARS)
            and all(isinstance(x[f], plain) for f in SCALARS)
            and all(isinstance(i, dict) and all(isinstance(i.get(k), plain) for k in ITEM_KEYS)
                    for i in x["items"]))


def read_output(text):
    """(object or None, strictly valid). Scoring also accepts a receipt wrapped in other text."""
    decoder = json.JSONDecoder(parse_float=str, parse_int=str)  # "60.000" stays as printed
    try:
        x = decoder.decode(text.strip())
        if is_receipt(x):
            return x, True
    except (ValueError, RecursionError):
        pass
    start = text.find("{")
    while start >= 0:
        try:
            x = decoder.raw_decode(text, start)[0]
            if is_receipt(x):
                return x, False
        except (ValueError, RecursionError):
            pass
        start = text.find("{", start + 1)
    return None, False


def predicted(text):
    """Normalised prediction, or None when there is no receipt in the text."""
    raw = read_output(text)[0]
    return normalise(raw) if raw is not None else None


def bags(receipt):
    """Multiset of each group. A receipt of None is empty."""
    items = receipt["items"] if receipt else []
    out = {f"item_{k}": Counter(i[k] for i in items if i[k] is not None) for k in ITEM_KEYS}
    out.update({f: Counter([receipt[f]] if receipt and receipt[f] is not None else []) for f in SCALARS})
    out["line_item"] = Counter((i["name"], i["price"]) for i in items)
    out["item_strict"] = Counter(tuple(i[k] for k in ITEM_KEYS) for i in items)
    return out


def exact(pred, gold):
    return pred is not None and all(pred[f] == gold[f] for f in SCALARS) and (
        bags(pred)["item_strict"] == bags(gold)["item_strict"])


def invented(pred, row):
    """(values not on the receipt, values checked)."""
    if pred is None:
        return 0, 0
    names = [i["name"] for i in pred["items"] if i["name"] is not None]
    amounts = [i["price"] for i in pred["items"]] + [pred[f] for f in SCALARS]
    amounts = [a for a in amounts if a is not None]
    bad = sum(abs(a) not in row["amounts"] for a in amounts)
    bad += sum(any(squash(word) not in row["text"] for word in n.split()) for n in names)
    return bad, len(amounts) + len(names)


def counts(rows, outputs):
    """Array [receipts, COLS]; every metric is a ratio of column sums."""
    table = np.zeros((len(rows), len(COLS)))
    for i, (row, text) in enumerate(zip(rows, outputs)):
        pred, gold = predicted(text), row["gold"]
        has_total = gold["total"] is not None
        line = [1, read_output(text)[1], pred is not None, exact(pred, gold),
                has_total and pred is not None and pred["total"] == gold["total"], has_total,
                *invented(pred, row)]
        p, g = bags(pred), bags(gold)
        for group in GROUPS:
            line += [sum((p[group] & g[group]).values()), sum(p[group].values()), sum(g[group].values())]
        table[i] = line
    return table


def from_sums(s):
    """Metrics from column sums; s has COLS on its last axis."""
    col = {c: s[..., i] for i, c in enumerate(COLS)}

    def ratio(a, b):
        return a / np.maximum(b, 1)

    def f1(groups):
        tp, pred, gold = (sum(col[f"{g}.{k}"] for g in groups) for k in ("tp", "pred", "gold"))
        return ratio(2 * tp, pred + gold)

    return {"valid_json": ratio(col["valid"], col["n"]), "readable_json": ratio(col["readable"], col["n"]),
            "exact_match": ratio(col["exact"], col["n"]),
            "total_accuracy": ratio(col["total_ok"], col["total_n"]),
            "invented_rate": ratio(col["invented"], col["values"]), "micro_f1": f1(FIELDS),
            "line_item_f1": f1(["line_item"]), "line_item_count_f1": f1(["item_strict"]),
            **{f"f1_{g}": f1([g]) for g in FIELDS}}


def score(table):
    return {k: float(v) for k, v in from_sums(table.sum(0)).items()}


def bootstrap(a, b=None, samples=10000, seed=0):
    """95% intervals for a, or for a - b with the same resampled receipts."""
    rng, n = np.random.default_rng(seed), len(a)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=samples).astype(float)
    values = from_sums(weights @ a)
    if b is not None:
        other = from_sums(weights @ b)
        values = {k: values[k] - other[k] for k in values}
    return {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] for k, v in values.items()}
