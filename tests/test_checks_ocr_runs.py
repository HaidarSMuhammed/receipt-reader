import json

import pytest

import app
import run
from receipts import checks, data, ocr, runs
from tests.test_data_metrics import ROW, answer


def receipt(prices, **fields):
    return {"items": [{"name": "a", "count": 1, "price": p} for p in prices],
            **{f: fields.get(f) for f in data.SCALARS}}


def test_arithmetic():
    ok = receipt([25000, 10000], subtotal=35000, tax=3500, total=38500)
    assert checks.arithmetic(ok) == {"items_sum": True, "total_sum": True}
    assert checks.arithmetic({**ok, "total": 48500})["total_sum"] is False
    assert checks.arithmetic({**ok, "subtotal": 30000})["items_sum"] is False
    assert checks.arithmetic(receipt([20000], subtotal=20000, service=1000, discount=-2000, total=19000))[
        "total_sum"] is True
    assert checks.arithmetic(receipt([11000], tax=1000, total=11000))["total_sum"] is True  # tax included
    assert checks.arithmetic(receipt([None], total=5000)) == {"items_sum": None, "total_sum": None}
    assert checks.arithmetic(None) == {"items_sum": None, "total_sum": None}


def test_confidence_follows_the_value():
    text = '{"items":[{"name":"ab","count":null,"price":"5"}],"total":"9"}'
    found = checks.spans(text)
    assert {p: text[a:b] for p, (a, b) in found.items()} == {
        "items.0.name": '"ab"', "items.0.count": "null", "items.0.price": '"5"', "total": '"9"'}
    ends = list(range(1, len(text) + 1))  # one token per character
    probs = [1.0] * len(text)
    probs[found["total"][0] + 1] = 0.25
    conf = checks.field_confidence(text, ends, probs)
    assert conf["total"] == 0.25 and conf["items.0.price"] == 1.0
    assert checks.spans('{"total": "1') == {} and checks.spans("nothing") == {}


def unit(confidence, correct, failed=False):
    return {"confidence": confidence, "correct": correct, "failed": failed, "passed": not failed}


def test_threshold_selection():
    found = [unit(0.99, True), unit(0.9, True), unit(0.8, False), unit(0.7, True), unit(0.6, False)]
    assert checks.fit_threshold(found, "confidence", 0.0) == 0.9
    assert checks.fit_threshold(found, "confidence", 0.25) == 0.7
    assert checks.fit_threshold([unit(0.9, False)], "confidence", 0.05) is None
    assert checks.fit_threshold([unit(0.9, True), unit(0.9, False)], "confidence", 0.0) is None  # ties stay together
    with_check = [unit(0.99, False, failed=True), unit(0.8, True)]
    assert checks.fit_threshold(with_check, "both", 0.0) == 0.8
    assert checks.fit_threshold(with_check, "confidence", 0.0) is None
    out = checks.outcome([found[:2], found[2:]], "confidence", 0.7, samples=200)
    assert (out["accepted"], out["wrong"]) == (4, 1) and out["coverage"] == 0.8 and out["error"] == 0.25
    none = checks.outcome([found], "confidence", None, samples=200)
    assert none["accepted"] == 0 and none["error"] is None and none["error_ci95"] is None
    assert checks.curve(found, "confidence")[-1] == [1.0, 0.4, 0.6]


def test_units_mark_correct_values_and_failed_checks():
    record = {"output": answer(total="48.500"), "conf": {"total": 0.4, "tax": 0.9}}
    found = {u["path"]: u for u in checks.units(record, ROW["gold"])}
    assert found["tax"]["correct"] and not found["total"]["correct"]
    assert found["total"]["failed"] and found["total"]["confidence"] == 0.4
    assert found["items.0"]["correct"] and "service" not in found
    assert not checks.receipt_unit(record, ROW["gold"])["correct"]
    assert checks.receipt_unit({"output": "x", "conf": {}}, ROW["gold"])["failed"]


def box(x, y, text, score=0.9):
    return [x, y, y + 20, text, score]


def test_layout_rules():
    boxes = [box(0, 0, "TOKO MAJU"), box(0, 30, "2 NASI GORENG"), box(300, 33, "50.000", 0.8),
             box(0, 60, "ES TEH"), box(20, 90, "2 x 5.000"), box(300, 90, "10.000"),
             box(0, 120, "Sub Total"), box(300, 120, "60.000"), box(0, 150, "PB1"), box(300, 150, "6.000"),
             box(0, 180, "TOTAL"), box(300, 180, "66.000", 0.7), box(0, 210, "CASH"), box(300, 210, "100.000")]
    text, conf = ocr.parse(boxes, row=0.6, min_price=100, join=True)
    raw = json.loads(text)
    assert raw["items"] == [{"name": "NASI GORENG", "count": "2", "price": "50.000"},
                            {"name": "ES TEH", "count": "2", "price": "10.000"}]
    assert (raw["subtotal"], raw["tax"], raw["total"], raw["service"]) == ("60.000", "6.000", "66.000", None)
    assert conf["total"] == 0.7 and conf["items.0.price"] == 0.8
    assert json.loads(ocr.parse([], 0.6, 100, True)[0])["items"] == []


def test_resume(tmp_path):
    rows, seen = [{"id": str(i)} for i in range(5)], []

    def predict(part):
        seen.extend(r["id"] for r in part)
        if len(seen) > 3:
            raise KeyboardInterrupt
        return [{"output": r["id"]} for r in part]

    path = tmp_path / "a.jsonl"
    with pytest.raises(KeyboardInterrupt):
        runs.predict(path, rows, predict, 2)
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"id": "2", "out')  # a line cut off by the stop
    seen.clear()
    assert [r["output"] for r in runs.predict(path, rows, predict, 2)] == list("01234")
    assert seen == ["2", "3", "4"]
    assert runs.predict(tmp_path / "b.jsonl", rows, predict, 2, deadline=0) is None
    runs.check_config(tmp_path / "out", {"seed": 0})
    with pytest.raises(SystemExit):
        runs.check_config(tmp_path / "out", {"seed": 1})


class Reader:
    def predict(self, rows):
        return [{"output": answer(), "conf": {"total": 0.9, "tax": 0.9}} for _ in rows]


def test_run_writes_metrics_and_review(tmp_path, monkeypatch):
    boxes = [box(0, 0, "NASI GORENG"), box(300, 0, "25.000"), box(0, 30, "TOTAL"), box(300, 30, "25.000")]
    monkeypatch.setattr(ocr, "engine", lambda: None)
    monkeypatch.setattr(ocr, "read", lambda engine, image: boxes)
    rows = [{**ROW, "id": str(i), "image": lambda: None} for i in range(3)]
    assert run.run_classical(tmp_path, rows, rows, float("inf"))
    for name in ("zeroshot", "finetuned"):
        assert run.run_model(tmp_path, name, Reader(), rows, rows, 2, float("inf"), {})
    run.report(tmp_path, rows, rows, 0.05)
    table = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert table["finetuned"]["exact_match"] == 1 and "finetuned_minus_this_ci95" in table["classical"]
    queue = json.loads((tmp_path / "review.json").read_text(encoding="utf-8"))
    assert set(queue) == {"target_error", *run.SYSTEMS}
    assert runs.done(tmp_path, "classical")


def test_app_view_sends_doubtful_fields_to_review():
    conf = {f"items.{n}.{k}": 0.99 for n in range(3) for k in data.ITEM_KEYS}
    conf.update(subtotal=0.99, tax=0.5, total=0.99)
    table, lines = app.view(answer(), conf, 0.9)
    status = {row[0]: row[3] for row in table}
    assert status["total"] == "accept" and status["tax"] == "REVIEW"
    assert "not possible" in lines  # the add-on line has no price, so the line sum cannot be checked
    assert app.view("x", {}, 0.9)[0] == []
    assert all(row[3] == "REVIEW" for row in app.view(answer(), conf, None)[0])
