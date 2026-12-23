"""Duplicates across the splits, validation scores from the saved records, and example images.

Needs the dataset and the saved results; no GPU. Writes splits.json, images/ (receipts for the figures) and
review_images/ (test receipts with wrong numbers or structure, to check the labels by eye).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from errors import split_errors
from receipts import data, metrics

HERE = Path(__file__).resolve().parent
SYSTEMS = ("classical", "zeroshot", "finetuned")
NEAR_BITS = 10  # of 256


def image_hashes(image):
    """(hash of the exact pixels, 256-bit difference hash that survives rescaling and recompression)."""
    exact = hashlib.sha256(repr(image.size).encode() + image.tobytes()).hexdigest()
    grid = np.asarray(image.convert("L").resize((17, 16)), dtype=np.int16)
    return exact, (grid[:, 1:] > grid[:, :-1]).ravel()


def content(gold):
    """The labelled values without item order, or None for a receipt with no values."""
    items = sorted(json.dumps(i, sort_keys=True) for i in gold["items"])
    scalars = [gold[f] for f in data.SCALARS]
    return json.dumps([items, scalars]) if items or any(v is not None for v in scalars) else None


def describe(rows):
    out = []
    for r in rows:
        exact, near = image_hashes(r["image"]())
        out.append({"id": r["id"], "image": exact, "near": near, "content": content(r["gold"]),
                    "names": [i["name"] for i in r["gold"]["items"] if i["name"]]})
    return out


def overlap(train, other):
    """Which receipts of `other` repeat a training receipt, by three rules, and how many names are known."""
    images, contents = {t["image"] for t in train}, {t["content"] for t in train} - {None}
    hashes = np.array([t["near"] for t in train])
    names = {n for t in train for n in t["names"]}
    found = {"same_image": [r["id"] for r in other if r["image"] in images],
             "similar_image": [r["id"] for r in other if (hashes != r["near"]).sum(1).min() <= NEAR_BITS],
             "same_labels": [r["id"] for r in other if r["content"] in contents]}
    every = [n for r in other for n in r["names"]]
    return {**found, "item_names": len(every),
            "item_names_in_train": sum(n in names for n in every) / max(1, len(every)),
            "all_names_in_train": [r["id"] for r in other if r["names"] and set(r["names"]) <= names]}


def scores(rows, outputs):
    table = metrics.counts(rows, outputs)
    values, ci = metrics.score(table), metrics.bootstrap(table)
    return {"receipts": len(rows), **{k: values[k] for k in ("exact_match", "micro_f1")},
            **{f"{k}_ci95": ci[k] for k in ("exact_match", "micro_f1")}}


def saved(folder, name, part, rows):
    records = json.loads((folder / f"{name}.{part}.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r["output"] for r in records}
    return [by_id[r["id"]] for r in rows]


def subset(rows, outputs, keep):
    pairs = [(r, o) for r, o in zip(rows, outputs) if keep(r["id"])]
    return scores(*map(list, zip(*pairs))) if pairs else {"receipts": 0}


def analyse(folder, train, dev, test):
    described = describe(train)
    found = {"validation": overlap(described, describe(dev)), "test": overlap(described, describe(test))}
    out = {"near_bits": NEAR_BITS, "overlap_with_train": found, "validation": {}, "test": {}}
    seen = found["test"]
    copies = set(seen["same_image"]) | set(seen["same_labels"])
    similar = copies | set(seen["similar_image"])
    for name in SYSTEMS:
        out["validation"][name] = scores(dev, saved(folder, name, "validation", dev))
        outputs = saved(folder, name, "evaluation", test)
        out["test"][name] = {
            "all": scores(test, outputs),
            "without_same_image_or_labels": subset(test, outputs, lambda i: i not in copies),
            "without_any_similar": subset(test, outputs, lambda i: i not in similar),
            "all_names_in_train": subset(test, outputs, lambda i: i in seen["all_names_in_train"]),
            "some_name_new": subset(test, outputs, lambda i: i not in seen["all_names_in_train"])}
    return out


def export(rows, ids, folder, height):
    """Save the chosen receipts as JPEG, at most `height` pixels high."""
    folder.mkdir(parents=True, exist_ok=True)
    wanted = {r["id"]: r for r in rows}
    for rid in ids:
        image = wanted[rid]["image"]().copy()
        image.thumbnail((2 * height, height))
        image.save(folder / f"{rid}.jpg", quality=90)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE / "results" / "full")
    out = p.parse_args().results
    train, dev, test = (data.load(s, HERE / "data") for s in ("train", "validation", "test"))
    per_receipt = json.loads((out / "finetuned.json").read_text(encoding="utf-8"))["per_receipt"]
    if [(r["id"], r["gold"]) for r in per_receipt] != [(r["id"], r["gold"]) for r in test]:
        raise SystemExit("the saved results do not match the loaded test set")
    report = analyse(out, train, dev, test)
    report["example_rule"] = "first two exact and first two wrong fine-tuned test receipts, in dataset order"
    report["examples"] = {"exact": [r["id"] for r in per_receipt if r["exact"]][:2],
                          "wrong": [r["id"] for r in per_receipt if not r["exact"]][:2]}
    export(test, report["examples"]["exact"] + report["examples"]["wrong"], out / "images", 700)
    export(test, split_errors(per_receipt)["ids"]["amounts_counts_or_structure"], out / "review_images", 1400)
    (out / "splits.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for part, found in report["overlap_with_train"].items():
        print(f"{part}: same image {len(found['same_image'])}, similar image {len(found['similar_image'])}, "
              f"same labels {len(found['same_labels'])}, item names seen in train "
              f"{found['item_names_in_train']:.2f}")
    for name in SYSTEMS:
        v, t = report["validation"][name], report["test"][name]["all"]
        print(f"{name}: validation exact {v['exact_match']:.2f} F1 {v['micro_f1']:.3f} | "
              f"test exact {t['exact_match']:.2f} F1 {t['micro_f1']:.3f}")


if __name__ == "__main__":
    main()
