import json

import numpy as np
import pytest
from PIL import Image

import errors
import splits
from receipts import data
from tests.test_data_metrics import ROW, answer


def entry(rid, exact, predicted):
    return {"id": rid, "exact": exact, "predicted": predicted, "gold": ROW["gold"]}


def changed(index, **values):
    pred = json.loads(json.dumps(ROW["gold"]))
    (pred if index is None else pred["items"][index]).update(values)
    return pred


def test_error_split():
    found = errors.split_errors([
        entry("a", True, ROW["gold"]), entry("b", False, changed(0, name="nasi gorang")),
        entry("c", False, changed(0, price=1)), entry("d", False, changed(None, total=1)),
        entry("e", False, None), entry("f", False, changed(None, items=ROW["gold"]["items"][:2]))])
    assert found["ids"] == {"item_names_only": ["b"], "amounts_counts_or_structure": ["c", "d", "e", "f"]}
    assert (found["wrong"], found["unreadable"]) == (5, 1)
    assert found["right_except_item_names"] == pytest.approx(2 / 6)
    assert errors.interval([True] * 5, samples=100) == [1.0, 1.0]
    assert errors.upper_bound(25) == pytest.approx(0.113, abs=0.001)


def picture(seed):
    pixels = np.random.default_rng(seed).integers(0, 255, (16, 17), dtype=np.uint8)
    return Image.fromarray(pixels).resize((170, 160), Image.NEAREST).convert("RGB")


def row(rid, seed, name, price):
    raw = {"items": [{"name": name, "count": "1", "price": price}], "total": price}
    return {"id": rid, "raw": raw, "gold": data.normalise(raw), "amounts": {data.amount(price)},
            "text": name.replace(" ", ""), "image": lambda: picture(seed)}


def test_overlap_and_scores(tmp_path):
    train = [row("t0", 0, "es teh", "5.000"), row("t1", 1, "kopi", "8.000")]
    dev = [row("v0", 0, "es teh", "5.000"), row("v1", 2, "kopi", "9.000")]
    test = [row("s0", 3, "kopi", "8.000"), row("s1", 4, "roti", "7.000")]
    for name in splits.SYSTEMS:
        for part, rows in (("validation", dev), ("evaluation", test)):
            records = [{"id": r["id"], "output": data.dumps({**{f: None for f in data.SCALARS}, **r["raw"]})}
                       for r in rows]
            (tmp_path / f"{name}.{part}.json").write_text(json.dumps(records[::-1]), encoding="utf-8")
    out = splits.analyse(tmp_path, train, dev, test)
    val, held = out["overlap_with_train"]["validation"], out["overlap_with_train"]["test"]
    assert val["same_image"] == ["v0"] == val["similar_image"] == val["same_labels"]
    assert val["item_names_in_train"] == 1
    assert held["same_image"] == [] and held["same_labels"] == ["s0"] and held["item_names_in_train"] == 0.5
    assert out["validation"]["finetuned"]["exact_match"] == 1
    assert out["test"]["finetuned"]["without_same_image_or_labels"]["receipts"] == 1
    assert out["test"]["finetuned"]["some_name_new"]["receipts"] == 1
    splits.export(test, ["s1"], tmp_path / "images", 80)
    assert Image.open(tmp_path / "images" / "s1.jpg").height == 80


def test_near_hash_survives_rescaling():
    image = picture(5)
    _, a = splits.image_hashes(image)
    _, b = splits.image_hashes(image.resize((340, 320)))
    assert (a != b).sum() <= splits.NEAR_BITS
    assert (a != splits.image_hashes(picture(6))[1]).sum() > splits.NEAR_BITS


def test_hero_total_goes_to_review():
    """The recorded receipt in the first figure: its total is confident but fails the check."""
    import visualise

    fields, threshold, passed = visualise.hero_fields(visualise.HERE / "results" / "full", visualise.HERO)
    total = next(f for f in fields if f[0] == "total")
    assert total[2] >= threshold and not total[3] and passed["total_sum"] is False
