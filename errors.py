"""Where the wrong receipts go wrong, from the saved test predictions only (no model, no dataset).

A wrong receipt is "item names only" when every amount and count and the list of items are right and only the
text of some item name differs. Everything else is "amounts, counts or structure", including answers that
cannot be read. "Right except item names" was added after the results were seen; exact match stays the
headline number.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from receipts.data import SCALARS

HERE = Path(__file__).resolve().parent
SYSTEMS = ("classical", "zeroshot", "finetuned")


def right_but_names(pred, gold):
    """Everything except the item-name text is right: scalar fields and the (count, price) of every item."""
    def numbers(receipt):
        return Counter((i["count"], i["price"]) for i in receipt["items"])

    return pred is not None and all(pred[f] == gold[f] for f in SCALARS) and numbers(pred) == numbers(gold)


def interval(flags, samples=10000, seed=0):
    """95% bootstrap interval of a share, resampling receipts."""
    rng, n = np.random.default_rng(seed), len(flags)
    shares = rng.multinomial(n, np.full(n, 1 / n), size=samples) @ np.asarray(flags, float) / n
    return [float(x) for x in np.percentile(shares, [2.5, 97.5])]


def split_errors(per_receipt):
    right = [r["exact"] or right_but_names(r["predicted"], r["gold"]) for r in per_receipt]
    groups = {"item_names_only": [r["id"] for r, ok in zip(per_receipt, right) if ok and not r["exact"]],
              "amounts_counts_or_structure": [r["id"] for r, ok in zip(per_receipt, right) if not ok]}
    n = len(per_receipt)
    exact = [r["exact"] for r in per_receipt]
    return {"receipts": n, "exact": sum(exact), "exact_match": sum(exact) / n, "exact_match_ci95": interval(exact),
            "wrong": n - sum(exact), **{k: len(v) for k, v in groups.items()},
            "unreadable": sum(r["predicted"] is None for r in per_receipt),
            "right_except_item_names": sum(right) / n, "right_except_item_names_ci95": interval(right),
            "ids": groups}


def upper_bound(accepted, level=0.95):
    """One-sided upper bound on the error rate when none of `accepted` units was wrong."""
    return 1 - (1 - level) ** (1 / accepted)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE / "results" / "full")
    out = p.parse_args().results
    report = {name: split_errors(json.loads((out / f"{name}.json").read_text(encoding="utf-8"))["per_receipt"])
              for name in SYSTEMS}
    review = json.loads((out / "review.json").read_text(encoding="utf-8"))
    whole = review["finetuned"]["receipts"]["confidence"]["evaluation"]
    if whole["accepted"] and not whole["wrong"]:  # the bootstrap gives [0, 0] here, which says too little
        report["finetuned_accepted_receipts"] = {"accepted": whole["accepted"], "wrong": 0,
                                                 "error_upper95": upper_bound(whole["accepted"])}
    (out / "errors.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name in SYSTEMS:
        e = report[name]
        print(f"{name}: exact {e['exact_match']:.2f}, wrong {e['wrong']} = {e['item_names_only']} names only + "
              f"{e['amounts_counts_or_structure']} other ({e['unreadable']} unreadable); right except item names "
              f"{e['right_except_item_names']:.2f} {[round(x, 2) for x in e['right_except_item_names_ci95']]}")


if __name__ == "__main__":
    main()
