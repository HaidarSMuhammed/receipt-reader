"""Rebuild the three figures from the saved results. No model and no dataset are needed."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from receipts import checks, metrics

HERE = Path(__file__).resolve().parent
BG, CARD, EDGE, TEXT, MUTED = "#0d1117", "#161b22", "#262c36", "#e6edf3", "#8b949e"
BLUE, ORANGE, AQUA, GREY, RED = "#338ced", "#e76624", "#00a888", "#8b949e", "#eb6263"
SYSTEMS = (("classical", "OCR + rules", GREY), ("zeroshot", "Zero-shot model", ORANGE),
           ("finetuned", "Fine-tuned model", BLUE))
HERO = "test-20"  # chosen on purpose: a confident misreading that the arithmetic check catches
PRINTED_TOTAL = "377,859"  # read off the image; the label agrees
S = 2  # supersampling of the hero


def use():
    matplotlib.rcParams.update({
        "figure.facecolor": BG, "savefig.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": EDGE,
        "axes.labelcolor": MUTED, "axes.titlecolor": TEXT, "text.color": TEXT, "xtick.color": MUTED,
        "ytick.color": MUTED, "grid.color": EDGE, "grid.linewidth": 0.6, "axes.grid": True,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
        "font.family": "DejaVu Sans", "savefig.dpi": 200})


def load(folder, name):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def font(size, mono=False, bold=False):
    prop = font_manager.FontProperties(family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                                       weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(prop), size * S)


def hero_fields(folder, rid):
    """[(label, printed value, confidence, accepted)] by the fitted threshold with the checks."""
    record = next(r for r in load(folder, "finetuned.evaluation") if r["id"] == rid)
    threshold = load(folder, "review")["finetuned"]["fields"]["both"]["threshold"]
    raw = metrics.read_output(record["output"])[0]
    out = []
    for unit in checks.units(record):
        path = unit["path"]
        if path.startswith("items."):
            item = raw["items"][int(path.split(".")[1])]
            label, value = f"{item['count']} × {item['name']}", item["price"]
        else:
            label, value = path, raw[path]
        out.append((label, value, unit["confidence"], checks.accepted(unit, "both", threshold)))
    return out, threshold, checks.arithmetic(metrics.predicted(record["output"]))


def receipt_image(folder, rid):
    """The receipt at most 700 pixels high, made once from the larger review copy."""
    path = folder / "images" / f"{rid}.jpg"
    if not path.exists():
        image = Image.open(folder / "review_images" / f"{rid}.jpg")
        image.thumbnail((1400, 700))
        path.parent.mkdir(exist_ok=True)
        image.save(path, quality=90)
    return Image.open(path).convert("RGB")


def hero(folder, out):
    fields, threshold, passed = hero_fields(folder, HERO)
    total = next(f for f in fields if f[0] == "total")
    if total[3]:
        raise SystemExit(f"the total of {HERO} is accepted: this figure would be wrong")
    photo = receipt_image(folder, HERO)
    pw, h = photo.size
    left, right = pw + 50, pw + 710
    w = right + 20
    canvas = Image.new("RGB", (w * S, (h + 40) * S), BG)
    canvas.paste(photo.resize((pw * S, h * S), Image.LANCZOS), (20 * S, 20 * S))
    d = ImageDraw.Draw(canvas)

    def text(x, y, s, colour=TEXT, size=13, anchor="la", **kw):
        d.text((x * S, y * S), s, fill=colour, font=font(size, **kw), anchor=anchor)

    def box(x0, y0, x1, y1, fill, outline, width=1):
        d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], 6 * S, fill=fill, outline=outline, width=width * S)

    text(left, 20, "What the fine-tuned model read", size=20, bold=True)
    text(left, 50, "Green is accepted automatically, orange goes to a person", MUTED, 13)
    text(right - 165, 82, "value read", MUTED, 11, "ra")
    text(right - 92, 82, "confidence", MUTED, 11, "ra")
    y = 100
    for n, (label, value, confidence, accepted) in enumerate(fields):
        if label == "subtotal":
            y += 10
        wrong = label == "total"
        height = 58 if wrong else 34
        box(left, y, right, y + height, "#2d1619" if wrong else CARD, RED if wrong else EDGE, 2 if wrong else 1)
        text(left + 12, y + 9, label, size=13, mono=True, bold=wrong)
        text(right - 165, y + 9, value, RED if wrong else TEXT, 13, "ra", mono=True, bold=wrong)
        text(right - 92, y + 9, f"{confidence:.3f}", MUTED, 12, "ra", mono=True)
        colour = AQUA if accepted else ORANGE
        box(right - 80, y + 6, right - 8, y + 28, BG, colour)
        text(right - 44, y + 17, "accept" if accepted else "review", colour, 12, "mm", bold=True)
        if wrong:
            text(left + 12, y + 34, f"Wrong: the receipt prints {PRINTED_TOTAL}", RED, 12, bold=True)
        y += height + 6
    y += 10
    words = {True: ("passed", AQUA), False: ("failed", RED), None: ("not possible", MUTED)}
    for key, label in (("items_sum", "Line prices add up to the subtotal"),
                       ("total_sum", "Subtotal + tax + service give the total")):
        text(left, y, f"{label}:", size=13)
        text(right, y, words[passed[key]][0], words[passed[key]][1], 13, "ra", bold=True)
        y += 24
    text(left, y + 8, "325,600 + 34,351 + 17,908 = 377,859, not 377,059.", MUTED, 12)
    text(left, y + 28, f"The total's confidence, {total[2]:.3f}, is above the threshold of {threshold:.3f}:",
         MUTED, 12)
    text(left, y + 46, "confidence alone would have accepted it. The failed check stops it.", MUTED, 12)
    canvas.resize((w, h + 40), Image.LANCZOS).save(out / "hero.png", optimize=True)


def systems(folder, out):
    use()
    table, split = load(folder, "metrics"), load(folder, "splits")["test"]
    fresh = split["finetuned"]["without_any_similar"]["receipts"]
    panels = [("Exact match, all 100 test receipts", lambda n: (table[n]["exact_match"],
                                                                 table[n]["ci95"]["exact_match"])),
              (f"Exact match, {fresh} without a repeat", lambda n: (
                  split[n]["without_any_similar"]["exact_match"],
                  split[n]["without_any_similar"]["exact_match_ci95"])),
              ("Field F1, all 100", lambda n: (table[n]["micro_f1"], table[n]["ci95"]["micro_f1"]))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for axis, (title, get) in zip(axes, panels):
        for i, (name, _, colour) in enumerate(SYSTEMS):
            value, (low, high) = get(name)
            axis.bar(i, value, 0.62, color=colour)
            axis.errorbar(i, value, [[value - low], [high - value]], fmt="none", ecolor=TEXT, capsize=4, lw=1.2)
            axis.text(i, high + 0.025, f"{value:.0%}" if "Exact" in title else f"{value:.3f}", ha="center")
        axis.set_title(title, fontsize=11)
        axis.set_xticks(range(3), ["OCR +\nrules", "Zero-shot\nmodel", "Fine-tuned\nmodel"])
        axis.set_ylim(0, 1.08)
        axis.grid(axis="x", visible=False)
    fig.text(0.01, 0.02, "Bars: share on the test set. Lines: 95% bootstrap intervals over receipts.",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "systems.png")
    plt.close(fig)


def review(folder, out):
    use()
    saved = load(folder, "review")
    found, target = saved["finetuned"], saved["target_error"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, (level, title, top) in zip(axes, (("fields", "Single fields", 0.12),
                                                ("receipts", "Whole receipts", 0.42))):
        gates = found[level]
        for gate, colour, style, label in (("confidence", BLUE, "-", "confidence"),
                                           ("both", AQUA, "--", "confidence + checks")):
            points = gates[gate]["curve"]
            axis.plot([p[0] for p in points], [p[1] for p in points], style, color=colour, lw=1.8, label=label)
            e = gates[gate]["evaluation"]
            axis.plot(e["coverage"], e["error"], "o" if gate == "confidence" else "D", color=colour, ms=9,
                      mec=TEXT, label=f"fitted threshold, {label}")
        e = gates["checks"]["evaluation"]
        axis.plot(e["coverage"], e["error"], "X", color=ORANGE, ms=11, mec=TEXT, label="checks alone")
        axis.axhline(target, color=MUTED, lw=1, ls=":")
        axis.text(0.01, target + top * 0.015, f"target {target:.0%}", color=MUTED, fontsize=9)
        axis.set(title=title, xlim=(0, 1.02), ylim=(-top * 0.04, top), xlabel="share accepted automatically")
        axis.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        axis.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    axes[0].set_ylabel("error among accepted")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "review.png")
    plt.close(fig)
    clipped = [p for level, top in (("fields", 0.12), ("receipts", 0.42)) for g in ("confidence", "both")
               for p in found[level][g]["curve"] if p[1] > top]
    if clipped:
        print(f"{len(clipped)} curve points lie above the axis range")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=HERE / "results" / "full")
    p.add_argument("--out", type=Path, default=HERE / "figures")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    hero(a.results, a.out)
    systems(a.results, a.out)
    review(a.results, a.out)
    print(f"wrote hero.png, systems.png and review.png to {a.out}")


if __name__ == "__main__":
    main()
