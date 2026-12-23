import json

import pytest

from receipts import data, metrics

GT = {"gt_parse": {
    "menu": [{"nm": "NASI GORENG", "cnt": "1 x", "price": "25.000"},
             {"nm": ["ES TEH", "MANIS"], "cnt": "2", "price": "10,000", "sub": {"nm": "Less ice"}}],
    "sub_total": {"subtotal_price": "35.000", "tax_price": "3.500"},
    "total": {"total_price": ["Rp 38.500", "38.500"], "cashprice": "50.000"}},
    "valid_line": [{"words": [{"text": t} for t in line.split()]} for line in
                   ("1 x NASI GORENG 25.000", "2 ES TEH MANIS 10,000", "Less ice", "SUBTOTAL 35.000",
                    "TAX 3.500", "TOTAL Rp 38.500")]}
ROW = data.parse_row("r0", json.dumps(GT), None)


@pytest.mark.parametrize("text, value", [
    ("60.000", 60000), ("60,000", 60000), ("Rp 1.234.567", 1234567), ("Rp. 5.000,-", 5000),
    ("IDR60,000.00", 60000), ("1.000,50", 1000.5), ("12.5", 12.5), ("-2.000", -2000), ("(2,000)", -2000),
    ("@12,000", 12000), ("45000", 45000), ("0", 0), (15000, 15000),
    ("2x1.000", None), ("1.0000", None), ("12.34.567", None), ("abc", None), ("", None), (None, None),
    (True, None)])
def test_amount(text, value):
    assert data.amount(text) == value


def test_count_and_name():
    assert [data.count(x) for x in ("2", "x2", "1.00 x", "3X", "", None)] == [2, 2, 1, 3, None, None]
    assert data.name("  Es  TEH * ") == "es teh"
    assert data.name("-") is None


def test_ground_truth_parsing():
    assert ROW["raw"]["items"] == [
        {"name": "NASI GORENG", "count": "1 x", "price": "25.000"},
        {"name": "ES TEH MANIS", "count": "2", "price": "10,000"},
        {"name": "Less ice", "count": None, "price": None}]
    assert ROW["gold"]["total"] == 38500 and ROW["gold"]["tax"] == 3500
    assert ROW["gold"]["service"] is None and ROW["gold"]["discount"] is None
    assert 38500 in ROW["amounts"] and 50000 not in ROW["amounts"]


def test_single_item_menu_and_missing_groups():
    raw = data.gold_fields({"menu": {"nm": "Kopi", "price": "8.000"}})
    assert raw["items"] == [{"name": "Kopi", "count": None, "price": "8.000"}]
    assert all(raw[f] is None for f in data.SCALARS)


def answer(**changes):
    raw = json.loads(data.dumps(ROW["raw"]))
    raw.update(changes)
    return data.dumps(raw)


def test_perfect_prediction():
    s = metrics.score(metrics.counts([ROW], [answer()]))
    assert all(s[k] == 1 for k in ("valid_json", "exact_match", "total_accuracy", "micro_f1", "line_item_f1"))
    assert s["invented_rate"] == 0


def test_known_scores():
    items = [ROW["raw"]["items"][0], {"name": "ES TEH MANIS", "count": "2", "price": "12.000"}]
    text = "Here it is: " + answer(items=items, total="99.000")
    s = metrics.score(metrics.counts([ROW], [text]))
    assert s["valid_json"] == 0 and s["exact_match"] == 0 and s["total_accuracy"] == 0
    assert s["line_item_f1"] == pytest.approx(2 * 1 / (2 + 3))
    assert s["f1_item_name"] == pytest.approx(2 * 2 / (2 + 3))
    assert s["f1_item_price"] == pytest.approx(2 * 1 / (2 + 2))
    assert s["f1_total"] == 0 and s["f1_tax"] == 1
    assert s["invented_rate"] == pytest.approx(2 / 7)  # 12.000 and 99.000 among 5 amounts and 2 names


def test_unreadable_output_and_unquoted_numbers():
    assert metrics.predicted("no idea") is None
    text = answer().replace('"25.000"', "25.000")
    assert metrics.predicted(text)["items"][0]["price"] == 25000
    s = metrics.score(metrics.counts([ROW], ["no idea"]))
    assert s["valid_json"] == 0 and s["micro_f1"] == 0


def test_bootstrap():
    good, bad = (metrics.counts([ROW] * 3, [x] * 3) for x in (answer(), "nothing"))
    assert metrics.bootstrap(good, samples=200)["exact_match"] == [1.0, 1.0]
    assert metrics.bootstrap(good, bad, samples=200)["micro_f1"] == [1.0, 1.0]
