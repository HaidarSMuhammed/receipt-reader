"""Compare the three systems and fit the review queue. Finished parts are skipped on the next start."""
import argparse
import gc
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from receipts import checks, data, metrics, model, ocr, runs

HERE = Path(__file__).resolve().parent
SYSTEMS = ("classical", "zeroshot", "finetuned")


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def finish(out, name, rows, records, extra):
    """Write the system's metrics with one entry per receipt; this marks it as done."""
    outputs = [r["output"] for r in records]
    scores = metrics.score(metrics.counts(rows, outputs))
    per_receipt = [{"id": r["id"], "predicted": metrics.predicted(t), "gold": r["gold"],
                    "exact": metrics.exact(metrics.predicted(t), r["gold"]),
                    "checks": checks.arithmetic(metrics.predicted(t))} for r, t in zip(rows, outputs)]
    runs.write_json(out / f"{name}.json", {
        "system": name, "receipts": len(rows), **scores,
        "seconds_per_receipt": float(np.mean([r["seconds"] for r in records])), **extra,
        "per_receipt": per_receipt})
    log(f"{name}: " + " ".join(f"{k} {scores[k]:.3f}" for k in list(scores)[:7]))


def run_classical(out, dev, test, deadline):
    """Scan each image once, choose the layout rules on validation, then read the evaluation receipts."""
    engine = []

    def scan(part):
        if not engine:
            engine.append(ocr.engine())
        return [{"boxes": ocr.read(engine[0], r["image"]())} for r in part]

    scans = runs.predict(out / "ocr-validation.jsonl", dev, scan, 1, deadline)
    if scans is None:
        return False
    scored = [(metrics.score(metrics.counts(dev, [r["output"] for r in ocr.records(dev, scans, c)])), c)
              for c in ocr.CHOICES]
    best, choice = max(scored, key=lambda s: s[0]["micro_f1"])
    runs.write_json(out / "classical.validation.json", ocr.records(dev, scans, choice))
    scans = runs.predict(out / "ocr-evaluation.jsonl", test, scan, 1, deadline)
    if scans is None:
        return False
    records = ocr.records(test, scans, choice)
    runs.write_json(out / "classical.evaluation.json", records)
    finish(out, "classical", test, records, {"chosen_on_validation": choice,
                                             "validation_micro_f1": best["micro_f1"]})
    return True


def run_model(out, name, reader, dev, test, batch, deadline, extra):
    """Predict validation (for the thresholds), then the evaluation receipts."""
    parts = {}
    for part, rows in (("validation", dev), ("evaluation", test)):
        records = runs.predict(out / f"{name}.{part}.jsonl", rows, reader.predict, batch, deadline)
        if records is None:
            return False
        parts[part] = records
        runs.write_json(out / f"{name}.{part}.json", records)
    finish(out, name, test, parts["evaluation"], extra)
    return True


def report(out, dev, test, target):
    """Intervals, paired differences and the review queue, from the saved predictions only."""
    tables, table, queue = {}, {}, {}
    for name in SYSTEMS:
        if not runs.done(out, name):
            continue
        parts = []
        for part, rows in (("validation", dev), ("evaluation", test)):
            saved = {r["id"]: r for r in json.loads((out / f"{name}.{part}.json").read_text(encoding="utf-8"))}
            parts.append([saved[r["id"]] for r in rows])
        tables[name] = metrics.counts(test, [r["output"] for r in parts[1]])
        table[name] = {**metrics.score(tables[name]), "ci95": metrics.bootstrap(tables[name]),
                       "seconds_per_receipt": float(np.mean([r["seconds"] for r in parts[1]]))}
        queue[name] = checks.review(dev, parts[0], test, parts[1], target)
    if "finetuned" in tables:
        for name in tables:
            if name != "finetuned":
                table[name]["finetuned_minus_this_ci95"] = metrics.bootstrap(tables["finetuned"], tables[name])
    runs.write_json(out / "metrics.json", table)
    runs.write_json(out / "review.json", {"target_error": target, **queue})
    for name, levels in queue.items():
        for level, gates in levels.items():
            for gate, g in gates.items():
                e = g["evaluation"]
                error = "-" if e["error"] is None else f"{e['error']:.3f}"
                log(f"review {name} {level} {gate}: coverage {e['coverage']:.3f} error {error}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, help="quick check: N receipts per split, never touches the test set")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget-minutes", type=float, default=600, help="no new batch or epoch beyond this")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--image-tokens", type=int, default=model.MAX_PIXELS // 1024)
    p.add_argument("--target-error", type=float, default=0.05, help="error allowed among accepted units")
    p.add_argument("--systems", nargs="*", default=list(SYSTEMS), choices=SYSTEMS)
    p.add_argument("--out", type=Path)
    p.add_argument("--model", default=model.MODEL)
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    deadline = time.time() + 60 * a.budget_minutes
    out = a.out or HERE / "results" / ("check" if a.limit else "full")
    weights = HERE / "weights" / out.name
    pixels = a.image_tokens * 1024
    runs.check_config(out, {"model": a.model, "limit": a.limit, "epochs": a.epochs, "seed": a.seed,
                            "batch": a.batch, "image_tokens": a.image_tokens})
    if set(a.systems) - {"classical"} and not torch.cuda.is_available():
        raise SystemExit("a CUDA GPU is needed for the model systems")
    log(f"torch {torch.__version__}, python {platform.python_version()}")

    cache = HERE / "data"
    train = data.load("train", cache, a.limit, a.seed)
    dev = data.load("validation", cache, a.limit, a.seed)
    test = dev if a.limit else data.load("test", cache)
    log(f"{len(train)} train, {len(dev)} validation, {len(test)} evaluation receipts"
        + (" (check run: evaluation = validation)" if a.limit else ""))

    def pending(name):
        if name not in a.systems or runs.done(out, name):
            return False
        if time.time() > deadline:
            log(f"budget used up, {name} left for the next run")
            return False
        log(f"--- {name}")
        return True

    if pending("classical"):
        run_classical(out, dev, test, deadline)
    if pending("zeroshot"):
        reader = model.load(a.model, pixels=pixels)
        run_model(out, "zeroshot", reader, dev, test, a.batch, deadline, {})
        del reader
        free()
    if pending("finetuned"):
        history = model.train(weights / "finetuned", train, dev, a.epochs, a.seed, a.batch, deadline, log,
                              model_name=a.model, pixels=pixels)
        free()
        if history is None:
            log("budget used up while training; run again to continue")
        else:
            reader = model.load(a.model, weights / "finetuned" / "best", pixels=pixels)
            run_model(out, "finetuned", reader, dev, test, a.batch, deadline,
                      {"train_receipts": len(train), "epochs": a.epochs, "history": history})
            if a.limit:
                batch_check(reader, dev[:4])
                timing(history[-1], a)
            del reader
            free()
    report(out, dev, test, a.target_error)
    log("finished" if all(runs.done(out, n) for n in a.systems) else "not finished: run again")


def batch_check(reader, rows):
    """A left-padded batch against one receipt at a time, on the reloaded model."""
    images = [r["image"]() for r in rows]
    together = [t for t, _ in reader.answer(images)]
    alone = [reader.answer([i])[0][0] for i in images]
    log(f"batched equals single: {sum(x == y for x, y in zip(together, alone))}/{len(rows)}")
    log(f"sample answer: {together[0][:600]}")


def timing(last, a):
    epoch = (800 / a.batch * last["step_seconds"] + 100 * last["eval_seconds_per_receipt"]) / 60
    log(f"projected full fine-tuning: {epoch:.0f} min per epoch, {a.epochs * epoch:.0f} min for {a.epochs} "
        f"epochs; peak GPU memory {last['gpu_gb']:.1f} GB")


if __name__ == "__main__":
    main()
