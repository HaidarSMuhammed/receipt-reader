"""Gradio page: upload a receipt, see the fields, the checks and what needs review."""
import argparse
import json
from pathlib import Path

from PIL import ImageOps

from receipts import checks, metrics, model

HERE = Path(__file__).resolve().parent


def thresholds(path, system):
    """The field threshold fitted on validation, or None (everything goes to review)."""
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    return saved.get(system, {}).get("fields", {}).get("both", {}).get("threshold")


def view(text, conf, threshold):
    """(table rows, check lines) for one model answer."""
    pred = metrics.predicted(text)
    if pred is None:
        return [], "The answer could not be read as a receipt: send the whole receipt to review."
    table = []
    for u in checks.units({"output": text, "conf": conf}):
        value = u["value"]
        if isinstance(value, dict):
            value = f"{value['name']} | count {value['count']} | price {value['price']}"
        status = "accept" if checks.accepted(u, "both", threshold) else "REVIEW"
        table.append([u["path"], str(value), round(u["confidence"], 3), status])
    table += [[f, "not found", round(conf.get(f, 0.0), 3), "REVIEW"] for f in ("total",) if pred[f] is None]
    words = {True: "passed", False: "FAILED", None: "not possible"}
    results = checks.arithmetic(pred)
    lines = [f"Line prices add up to the subtotal: {words[results['items_sum']]}",
             f"Subtotal, tax, service and discount give the total: {words[results['total_sum']]}"]
    if threshold is None:
        lines.append("No confidence threshold is available, so every field needs review.")
    return table, "\n\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, default=HERE / "weights" / "full" / "finetuned" / "best")
    p.add_argument("--review", type=Path, default=HERE / "results" / "full" / "review.json")
    p.add_argument("--model", default=model.MODEL)
    p.add_argument("--share", action="store_true")
    a = p.parse_args()

    import gradio as gr

    tuned = a.adapter.exists()
    reader = model.load(a.model, a.adapter if tuned else None)
    threshold = thresholds(a.review, "finetuned" if tuned else "zeroshot")

    def read(image):
        if image is None:
            return [], "", ""
        text, conf = reader.answer([ImageOps.exif_transpose(image).convert("RGB")])[0]
        return (*view(text, conf, threshold), text)

    gr.Interface(
        read, gr.Image(type="pil", label="Receipt"),
        [gr.Dataframe(headers=["field", "value", "confidence", "status"], label="Fields"),
         gr.Markdown(label="Checks"), gr.Code(label="Model answer", language="json")],
        title="Receipt reader", description="Model: " + ("fine-tuned" if tuned else "zero-shot base"),
        flagging_mode="never").launch(share=a.share)


if __name__ == "__main__":
    main()
