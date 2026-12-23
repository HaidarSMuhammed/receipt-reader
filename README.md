# Receipt reader: which fields can be accepted without a person?

A photo of a shop receipt goes in; structured JSON comes out: line items (name, count, price), subtotal, tax, service charge, discount and total. Each value then gets a decision: accept it automatically, or send it to a person.

Three systems are compared on the official CORD v2 test set (100 Indonesian receipts):

- **OCR + rules**: RapidOCR and layout rules.
- **Zero-shot model**: Qwen3.5-2B with an instruction and a JSON template.
- **Fine-tuned model**: the same model with LoRA adapters trained on 800 receipts.

![A receipt beside the values the fine-tuned model read from it](figures/hero.png)

*This receipt was chosen to show a caught mistake, not picked at random. The model read the total as 377,059; the receipt prints 377,859. It was confident enough to pass the threshold, and the arithmetic check sent it to a person.*

## Main findings

- The fine-tuned model reads **68%** of test receipts completely right (95% interval 59–77%), against 14% for OCR + rules and 10% for the zero-shot model.
- **The official split repeats content.** 22 of the 100 test receipts carry exactly the same labelled items and amounts as a training receipt. Without those and without receipts with a near-identical image, the fine-tuned model gets **62%**.
- With a threshold fitted for at most 5% error, **73.7% of fields** are accepted automatically with 4.8% of them wrong (95% interval 2.3–8.0%).
- Arithmetic checks were expected to help the review queue. **On average they add almost nothing** over model confidence, although they do catch some misread digits that confidence lets through.

## Results

Test set, 100 receipts. Brackets are 95% bootstrap intervals over receipts.

| | OCR + rules | Zero-shot model | Fine-tuned model |
|---|---|---|---|
| Exact match (whole receipt) | 14% (8–21) | 10% (5–16) | **68%** (59–77) |
| Field F1 (micro) | 0.691 (0.634–0.743) | 0.537 (0.449–0.619) | **0.956** (0.940–0.970) |
| Line-item F1 (name and price) | 0.519 (0.432–0.604) | 0.428 (0.322–0.533) | **0.859** (0.806–0.906) |
| Total amount right | 71.6% (62.2–80.4) | 55.8% (45.7–65.6) | **97.9%** (94.7–100) |
| Predicted values not in the annotated text | 7.2% | 3.5% | 1.7% |
| Seconds per receipt | 1.6 | 4.8 | 4.7 |

The paired difference in exact match between the fine-tuned model and the others is 44 to 64 points over OCR + rules and 48 to 68 points over the zero-shot model.

The zero-shot model wraps every answer in a code fence, so strictly valid JSON is 0%. The receipt object can be read out of 65% of the answers, and those are scored. Of the 35 unreadable ones, 33 are a bare list of lines instead of the requested object. The fine-tuned model returns valid JSON every time.

![The three systems with 95% intervals](figures/systems.png)

### Repeated receipts

No test image is identical to a training image, but the labelled content often is. 24 test receipts match a training receipt by labelled values or by a near-identical image hash. Validation has the same problem (23 receipts with the same labels as a training receipt).

| Exact match | All 100 | Without same labels (78) | Without any repeat (76) |
|---|---|---|---|
| OCR + rules | 14% | 12% | 12% |
| Zero-shot model | 10% | 8% | 8% |
| Fine-tuned model | 68% | 60% (50–71) | 62% (51–72) |

Item names matter too:

| Test receipts | Count | Fine-tuned exact match |
|---|---|---|
| Every item name also occurs in training | 43 | 91% (81–98) |
| At least one new item name | 57 | 51% (39–63) |

So part of the skill is knowing the shop's items, and a new shop should be expected to be nearer the lower number. This is an observation, not a controlled comparison: the two groups also differ in other ways, for example in length.

### Validation against test

The fine-tuned model gets 81% exact match on validation (73–88) and 68% on test (59–77). The overlap with training is about equal in both (23 and 22 receipts with the same labels; 52% and 53% of item names seen in training), and field F1 is about equal (0.960 and 0.956). The data shows no explanation beyond small samples and the choice of the epoch on validation. The two intervals overlap.

## The review queue

Every predicted value gets a confidence: the lowest token probability behind it. Two checks use arithmetic (within 100 rupiah): line prices against the subtotal, and subtotal, tax, service and discount against the total. The threshold is fitted on the 100 validation receipts for at most 5% error among accepted units, then applied once to the test set.

A unit is one predicted field or one line item (name, count and price together). Values the model left out are not units; they only show in the whole-receipt results.

Fine-tuned model, test set:

| Rule | Fields accepted | Wrong among them | Receipts accepted | Wrong among them |
|---|---|---|---|---|
| Confidence | 73.7% | 4.8% (18 of 375) | 25% | 0 of 25 |
| Confidence + checks | 69.2% | 4.5% (16 of 352) | 27% | 1 of 27 |
| Checks alone | 69.0% | 5.7% (20 of 351) | 87% | **28.7%** (25 of 87) |

- **Zero errors in 25 receipts does not mean zero risk.** The one-sided 95% upper bound on the error is about 11%.
- **Checks alone are a poor filter for whole receipts.** 87 receipts pass and 28.7% of them are wrong, against 32% when everything is accepted. A wrong item name, or a value filed under subtotal instead of total, need not break the sums.
- **Added to confidence, checks change little on average**: 23 fewer fields accepted, 2 fewer wrong ones.
- **They do catch particular mistakes.** The three misread numbers listed under "Where it fails" all fail a check. Confidence alone would have accepted two of them (377,059 for 377,859, and 709 for 909); the third (a leading dot read as a minus sign) it already sent to review.

The other two systems are not usable this way: at the fitted threshold OCR + rules accepts 3.9% of fields with 20% of them wrong, the zero-shot model 9.2% with 9.1% wrong, and neither accepts any whole receipt by confidence.

![Error among accepted against share accepted](figures/review.png)

The curves are drawn from the test set; the marked thresholds were chosen on validation.

## Where it fails

Of the fine-tuned model's 32 wrong receipts:

| Kind | Receipts |
|---|---|
| Only the text of an item name differs | 18 |
| Amounts, counts or structure | 14 |

Most name differences are a character or a space: "( l )" read as "(l)", "crispy" as "crspy". A few add or drop a short code. With all item-name text set aside, **86%** of receipts (79–92) are right, against 17% for OCR + rules and 14% for the zero-shot model. This measure was added after the results were seen, so exact match remains the headline number.

Some labels are wrong or incomplete. At least two of the 14 other errors trace back to the label:

- `test-37`: the receipt prints TOTAL 20.000, the label has no total, and the model read 20000.
- `test-71`: the receipt prints "Sub Total 198000"; the label stores it as the total, and the model reported it as the subtotal, as printed.

Real model errors include `test-20` (377,059 where 377,859 is printed), `test-91` (a leading dot read as a minus sign, -6000) and `test-7` (709 for 909).

## How it works

- **Data**: CORD v2, official split of 800 training, 100 validation and 100 test receipts.
- **Amounts**: "." and "," are read as thousands separators unless one or two digits follow. The rules are listed in `receipts/data.py` and tested.
- **Matching**: per receipt, as multisets after normalisation. Exact match needs every scalar field and every item (name, count, price). Names ignore case, repeated spaces and punctuation at the ends.
- **Model**: Qwen3.5-2B, images scaled to about 1280 image tokens. The language model is loaded in 4-bit (NF4) and gets LoRA adapters of rank 16; the vision encoder stays frozen in float16.
- **Training**: 4 epochs, batch 4, loss on the JSON answer only. The epoch with the best validation field F1 is kept (the fourth). About 42 minutes per epoch including validation, with a peak of 6.1 GB of GPU memory, on Kaggle.
- **OCR + rules**: text boxes are grouped into lines; keywords find the summary fields. Three settings of the rules are chosen on validation.

## Limits

- 100 test receipts, so intervals are wide, and 100 validation receipts, so thresholds are noisy.
- One training seed.
- Indonesian receipts from one dataset. The thresholds only hold for receipts like these.
- Repeated content across the official split makes the headline numbers optimistic for new shops.
- "Not in the annotated text" counts values against the annotations, which do not cover everything printed.
- The Gradio page has not been run with the trained weights.
- The trained weights are not in this repository.

## How to run

Unit tests need no downloads and no GPU (they use tiny random models):

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

Rebuild the error analysis and the figures from the recorded results:

```bash
python errors.py
python visualise.py
```

Train and evaluate again (needs a GPU; the dataset and the model are downloaded). Use a new output folder, because finished systems in an existing folder are skipped and the recorded results would otherwise be mixed up with the new run:

```bash
python run.py --out results/new
python errors.py --results results/new
python splits.py --results results/new
```

A quick check on a few receipts, without touching the test rows: `python run.py --limit 8 --epochs 2`.

The web page uses the adapters and thresholds of a run:

```bash
python app.py --adapter weights/new/finetuned/best --review results/new/review.json
```

Without adapters it loads the zero-shot model.

## Files

| Path | Content |
|---|---|
| `receipts/` | data and amount rules, metrics, checks and thresholds, OCR baseline, model |
| `run.py` | the three systems and the review queue |
| `errors.py`, `splits.py`, `visualise.py` | error analysis, repeated receipts, figures |
| `results/full/` | predictions, metrics and intervals of the recorded run |

## Data, model and licences

- Code: MIT, see `LICENSE`.
- Data: [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The receipt in the first figure is test receipt 20 from this dataset, scaled down.
- Model: [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), Apache 2.0.
- OCR: [RapidOCR](https://pypi.org/project/rapidocr/), Apache 2.0.

Dataset citation, as given by the [authors](https://github.com/clovaai/cord):

```bibtex
@article{park2019cord,
  title={CORD: A Consolidated Receipt Dataset for Post-OCR Parsing},
  author={Park, Seunghyun and Shin, Seung and Lee, Bado and Lee, Junyeop and Surh, Jaeheung and Seo, Minjoon and Lee, Hwalsuk},
  booktitle={Document Intelligence Workshop at Neural Information Processing Systems},
  year={2019}
}
```
