"""Arithmetic checks, confidence per field, and acceptance thresholds.

Checks allow a difference of TOLERANCE rupiah (cash rounding). A check is None when it cannot be made.
A unit is what gets accepted or sent to review: a predicted scalar field, or a predicted line item.
A value the model left out is not a unit; it only shows in the whole-receipt results.
"""
import json
from collections import Counter

import numpy as np

from .data import ITEM_KEYS, SCALARS
from .metrics import exact, predicted, read_output

TOLERANCE = 100
COVERS = {"items_sum": ("items", "subtotal"), "total_sum": ("subtotal", "tax", "service", "discount", "total")}
GATES = ("confidence", "checks", "both")


def arithmetic(receipt):
    """{"items_sum": bool or None, "total_sum": bool or None}."""
    out = {"items_sum": None, "total_sum": None}
    if receipt is None:
        return out
    prices = [i["price"] for i in receipt["items"]]
    items = sum(prices) if prices and all(p is not None for p in prices) else None
    sub, total = receipt["subtotal"], receipt["total"]
    tax, service, discount = (abs(receipt[f] or 0) for f in ("tax", "service", "discount"))

    def near(a, b):
        return abs(a - b) <= TOLERANCE

    if items is not None and sub is not None:
        out["items_sum"] = near(items, sub) or near(items - discount, sub)
    base = sub if sub is not None else items
    if base is not None and total is not None:
        # the second form is for prices that already include tax and service
        out["total_sum"] = near(base + tax + service - discount, total) or near(base - discount, total)
    return out


def spans(text):
    """Character span of every value in the first JSON object, keyed "total" or "items.0.price"."""
    decoder, found = json.JSONDecoder(), {}

    def skip(i):
        while i < len(text) and text[i] in " \t\r\n,:":
            i += 1
        return i

    def walk(i, path):
        i = skip(i)
        if text[i] in "{[":
            closing, n = "}" if text[i] == "{" else "]", 0
            i = skip(i + 1)
            while text[i] != closing:
                if closing == "}":
                    key, i = decoder.raw_decode(text, i)
                else:
                    key, n = n, n + 1
                i = skip(walk(i, f"{path}.{key}" if path else str(key)))
            return i + 1
        end = decoder.raw_decode(text, i)[1]
        found[path] = (i, end)
        return end

    start = text.find("{")
    if start >= 0:
        try:
            walk(start, "")
        except (ValueError, IndexError, RecursionError):
            pass
    return found


def field_confidence(text, ends, probs):
    """Lowest token probability behind each value. Token i covers text[ends[i - 1]:ends[i]]."""
    out = {}
    for path, (start, end) in spans(text).items():
        used = [p for a, b, p in zip([0] + ends[:-1], ends, probs) if a < end and b > start]
        if used:
            out[path] = float(min(used))
    return out


def units(record, gold=None):
    """Predicted fields of one receipt: path, value, confidence, failed/passed checks and correctness."""
    pred = predicted(record["output"])
    if pred is None:
        return []
    results, conf = arithmetic(pred), record.get("conf", {})
    left = Counter(tuple(i[k] for k in ITEM_KEYS) for i in gold["items"]) if gold else Counter()

    def unit(path, field, value, confidence, correct):
        made = [results[c] for c, fields in COVERS.items() if field in fields and results[c] is not None]
        return {"path": path, "value": value, "confidence": confidence, "correct": correct,
                "failed": False in made, "passed": bool(made) and all(made)}

    out = []
    for n, item in enumerate(pred["items"]):
        key = tuple(item[k] for k in ITEM_KEYS)
        correct = left[key] > 0
        left[key] -= correct
        confidence = min(conf.get(f"items.{n}.{k}", 0.0) for k in ITEM_KEYS)
        out.append(unit(f"items.{n}", "items", item, confidence, correct))
    for f in SCALARS:
        if pred[f] is not None:
            out.append(unit(f, f, pred[f], conf.get(f, 0.0), bool(gold) and pred[f] == gold[f]))
    return out


def receipt_unit(record, gold):
    """The whole receipt as one unit: every value and every applicable check."""
    pred = predicted(record["output"])
    made = [v for v in arithmetic(pred).values() if v is not None]
    conf = record.get("conf", {})
    return {"confidence": min(conf.values()) if conf and read_output(record["output"])[0] else 0.0,
            "correct": exact(pred, gold), "failed": pred is None or False in made,
            "passed": bool(made) and all(made)}


def accepted(unit, gate, threshold):
    if gate == "checks":
        return unit["passed"] and not unit["failed"]
    if threshold is None or unit["confidence"] < threshold:
        return False
    return gate == "confidence" or not unit["failed"]


def fit_threshold(found, gate, target):
    """Lowest confidence threshold whose accepted units have an error rate of at most `target`.

    None (accept nothing) when no threshold reaches the target on these units.
    """
    pool = sorted((u for u in found if gate != "both" or not u["failed"]),
                  key=lambda u: -u["confidence"])
    best, wrong = None, 0
    for i, u in enumerate(pool):
        wrong += not u["correct"]
        last_of_tie = i + 1 == len(pool) or pool[i + 1]["confidence"] != u["confidence"]
        if last_of_tie and wrong / (i + 1) <= target:
            best = u["confidence"]
    return best


def curve(found, gate):
    """[coverage of all units, error among accepted, threshold], from the most confident down."""
    pool = sorted((u for u in found if gate == "confidence" or not u["failed"]),
                  key=lambda u: -u["confidence"])
    points, wrong = [], 0
    for i, u in enumerate(pool):
        wrong += not u["correct"]
        if i + 1 == len(pool) or pool[i + 1]["confidence"] != u["confidence"]:
            points.append([(i + 1) / len(found), wrong / (i + 1), u["confidence"]])
    return points


def outcome(groups, gate, threshold, samples=10000, seed=0):
    """Coverage and error among accepted units; `groups` holds the units of one receipt each.

    Intervals are bootstrap percentiles over receipts.
    """
    sums = np.zeros((len(groups), 3))  # units, accepted, accepted and wrong
    for i, group in enumerate(groups):
        taken = [u for u in group if accepted(u, gate, threshold)]
        sums[i] = len(group), len(taken), sum(not u["correct"] for u in taken)
    total, n, wrong = sums.sum(0)
    out = {"units": int(total), "accepted": int(n), "wrong": int(wrong),
           "coverage": float(n / total) if total else 0.0, "error": float(wrong / n) if n else None}
    if len(groups):
        rng = np.random.default_rng(seed)
        boot = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=samples) @ sums
        out["coverage_ci95"] = np.percentile(boot[:, 1] / np.maximum(boot[:, 0], 1), [2.5, 97.5]).tolist()
        some = boot[boot[:, 1] > 0]
        out["error_ci95"] = np.percentile(some[:, 2] / some[:, 1], [2.5, 97.5]).tolist() if len(some) else None
    return out


def review(dev_rows, dev_records, rows, records, target):
    """Fit each gate on validation and report it on the evaluation receipts, per field and per receipt."""
    out = {}
    for level in ("fields", "receipts"):
        def groups(rs, recs):
            if level == "fields":
                return [units(rec, r["gold"]) for r, rec in zip(rs, recs)]
            return [[receipt_unit(rec, r["gold"])] for r, rec in zip(rs, recs)]

        dev, test = groups(dev_rows, dev_records), groups(rows, records)
        flat_dev, flat_test = sum(dev, []), sum(test, [])
        out[level] = {}
        for gate in GATES:
            threshold = None if gate == "checks" else fit_threshold(flat_dev, gate, target)
            entry = {"threshold": threshold, "validation": outcome(dev, gate, threshold),
                     "evaluation": outcome(test, gate, threshold)}
            if gate != "checks":
                entry["curve"] = curve(flat_test, gate)
            out[level][gate] = entry
    return out
