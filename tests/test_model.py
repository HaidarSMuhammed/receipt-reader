import re

import pytest
import torch
from PIL import Image
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

from receipts import data, model
from tests.test_data_metrics import ROW

PAD, END, IMAGE = 0, 1, 250


class Tokenizer:
    """One id per character."""
    pad_token_id, eos_token_id = PAD, END

    def convert_tokens_to_ids(self, token):
        return END

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + ord(c) % 200 for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i + 30) for i in ids)


class Processor:
    """Image placeholders followed by the prompt; a wide image gets more patches."""
    tokenizer = Tokenizer()

    def apply_chat_template(self, chat, **kwargs):
        assert kwargs["enable_thinking"] is False and kwargs["add_generation_prompt"]
        return "read<a>"

    def __call__(self, text, images, return_tensors):
        image = images[0]
        h, w = 2, 4 if image.width > image.height else 2
        ids = [IMAGE] * (h * w // 4) + self.tokenizer(text[0])["input_ids"]
        types = [1] * (h * w // 4) + [0] * (len(ids) - h * w // 4)
        torch.manual_seed(image.width)
        return {"input_ids": torch.tensor([ids]), "mm_token_type_ids": torch.tensor([types]),
                "pixel_values": torch.randn(h * w, 3 * 2 * 4 * 4).double(),
                "image_grid_thw": torch.tensor([[1, h, w]])}


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    text = dict(vocab_size=256, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
                num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
                linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, pad_token_id=PAD,
                eos_token_id=END, bos_token_id=END,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1],
                                 "partial_rotary_factor": 0.5})
    vision = dict(depth=1, hidden_size=16, intermediate_size=24, num_heads=2, patch_size=4,
                  out_hidden_size=32, num_position_embeddings=16)
    config = Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=IMAGE,
                           video_token_id=251, vision_start_token_id=252, vision_end_token_id=253)
    return Qwen3_5ForConditionalGeneration(config).double().eval()


@pytest.fixture(scope="module")
def encoder():
    return model.Encoder(Processor())


IMAGES = [Image.new("RGB", (40, 60)), Image.new("RGB", (90, 40))]
RAWS = [ROW["raw"], {"items": [], "total": "5.000"}]


def test_lora_targets_only_the_language_model(tiny):
    names = [n for n, m in tiny.named_modules() if isinstance(m, torch.nn.Linear)]
    chosen = [n for n in names if re.fullmatch(model.TARGET_PATTERN, n)]
    assert any("linear_attn" in n for n in chosen) and any("self_attn" in n for n in chosen)
    assert all(".language_model." in n for n in chosen)


def test_loss_covers_only_the_answer(tiny, encoder):
    prompt = encoder(IMAGES[0])["input_ids"]
    example = encoder.training_example(IMAGES[0], ROW["raw"])
    answer = encoder.tok(data.dumps(ROW["raw"]))["input_ids"] + [END]
    assert example["input_ids"] == prompt + answer
    assert example["labels"] == [-100] * len(prompt) + answer
    assert len(example["types"]) == len(example["input_ids"])
    batch = model.collate([example], PAD)
    with torch.no_grad():
        out = tiny(**batch)
    start = len(prompt) - 1
    expected = torch.nn.functional.cross_entropy(out.logits[0, start:-1].float(), torch.tensor(answer))
    assert out.loss.item() == pytest.approx(expected.item(), abs=1e-5)


def test_right_padding_does_not_change_the_loss(tiny, encoder):
    examples = [encoder.training_example(i, r) for i, r in zip(IMAGES, RAWS)]
    sizes = [sum(x != -100 for x in e["labels"]) for e in examples]
    with torch.no_grad():
        alone = [tiny(**model.collate([e], PAD)).loss.item() for e in examples]
        both = tiny(**model.collate(examples, PAD)).loss.item()
    assert both == pytest.approx(sum(a * n for a, n in zip(alone, sizes)) / sum(sizes), abs=1e-5)


def test_answer_loss_equals_the_full_loss(tiny, encoder):
    examples = [encoder.training_example(i, r) for i, r in zip(IMAGES, RAWS)]
    batch, size = model.collate(examples, PAD), sum(x != -100 for e in examples for x in e["labels"])
    with torch.no_grad():
        assert model.answer_loss(tiny, batch).item() / size == pytest.approx(tiny(**batch).loss.item(), abs=1e-5)


def test_batched_greedy_equals_one_at_a_time(tiny, encoder):
    examples = [encoder(IMAGES[0]), encoder(IMAGES[1])]
    examples[1]["input_ids"] += [7, 8, 9]
    examples[1]["types"] += [0, 0, 0]
    together = model.generate(tiny, examples, [END], PAD, max_new_tokens=10)
    for one, (ids, probs) in zip(examples, together):
        alone_ids, alone_probs = model.generate(tiny, [one], [END], PAD, max_new_tokens=10)[0]
        assert ids == alone_ids and probs == pytest.approx(alone_probs, abs=1e-5)
        assert len(probs) == len(ids) and all(0 < p <= 1 for p in probs)


def test_shrink():
    assert model.shrink(Image.new("RGB", (100, 100)), 20000).size == (100, 100)
    w, h = model.shrink(Image.new("RGB", (2000, 4000)), 1_000_000).size
    assert w * h <= 1_000_000 and h / w == pytest.approx(2, rel=0.01)
