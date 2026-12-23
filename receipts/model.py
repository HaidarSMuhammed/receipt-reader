"""Vision-language model: prompts, masked batches, greedy decoding with token probabilities, QLoRA."""
import json
import math
import random
import shutil
import time

import torch

from . import checks, metrics
from .data import dumps

MODEL = "Qwen/Qwen3.5-2B"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
           "gate_proj", "up_proj", "down_proj"]
# the language model only: the vision encoder has its own projections and stays frozen
TARGET_PATTERN = r".*language_model\..*\.(" + "|".join(TARGETS) + ")"
MAX_PIXELS = 1280 * 32 * 32  # about 1280 image tokens
MAX_NEW_TOKENS = 1024
MICRO = 2  # receipts per forward pass in training
PROMPT = (
    "Read this receipt. Answer with JSON only, in exactly this form:\n"
    '{"items":[{"name":"...","count":"...","price":"..."}],"subtotal":"...","tax":"...","service":"...",'
    '"discount":"...","total":"..."}\n'
    "Copy names and numbers as they are printed. price is the line total of the item. List add-on lines as "
    "items too. service is the service charge. Use null for anything that is not on the receipt.")


def shrink(image, pixels):
    """Scale down to at most `pixels`, keeping the shape."""
    scale = math.sqrt(pixels / (image.width * image.height))
    if scale >= 1:
        return image
    return image.resize((max(32, int(image.width * scale)), max(32, int(image.height * scale))))


class Encoder:
    """Turns an image and the fixed instruction into model inputs."""

    def __init__(self, processor, pixels=MAX_PIXELS):
        self.processor, self.pixels = processor, pixels
        self.tok = processor.tokenizer
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        self.end_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.end_ids = sorted({self.end_id, self.tok.eos_token_id})
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def __call__(self, image):
        out = self.processor(text=[self.text], images=[shrink(image, self.pixels)], return_tensors="pt")
        return {"input_ids": out["input_ids"][0].tolist(), "types": out["mm_token_type_ids"][0].tolist(),
                "pixel_values": out["pixel_values"], "grid": out["image_grid_thw"]}

    def training_example(self, image, raw):
        """The loss covers the JSON answer and its end token only."""
        x = self(image)
        answer = self.tok(dumps(raw), add_special_tokens=False)["input_ids"] + [self.end_id]
        x["labels"] = [-100] * len(x["input_ids"]) + answer
        x["input_ids"] = x["input_ids"] + answer
        x["types"] = x["types"] + [0] * len(answer)
        return x


def pad(sequences, value, left=False):
    width = max(map(len, sequences))
    filled = [[value] * (width - len(s)) + s if left else s + [value] * (width - len(s)) for s in sequences]
    return torch.tensor(filled)


def collate(examples, pad_id, left=False):
    """Right padding for training, left padding for generation."""
    out = {"input_ids": pad([x["input_ids"] for x in examples], pad_id, left),
           "attention_mask": pad([[1] * len(x["input_ids"]) for x in examples], 0, left),
           "mm_token_type_ids": pad([x["types"] for x in examples], 0, left),
           "pixel_values": torch.cat([x["pixel_values"] for x in examples]),
           "image_grid_thw": torch.cat([x["grid"] for x in examples])}
    if "labels" in examples[0]:
        out["labels"] = pad([x["labels"] for x in examples], -100, left)
    return out


def answer_loss(model, batch):
    """Summed cross-entropy of the answer tokens. Logits are computed only where some row has an answer token:
    for all image positions as well they would need several GB."""
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    targets = batch["labels"][:, 1:]
    keep = (targets != -100).any(0).nonzero()[:, 0]
    logits = model(**inputs, use_cache=False, logits_to_keep=keep).logits
    return torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), targets[:, keep].flatten(),
                                             ignore_index=-100, reduction="sum")


@torch.inference_mode()
def generate(model, examples, end_ids, pad_id, max_new_tokens=MAX_NEW_TOKENS):
    """Batched greedy decoding; returns (new ids, their probabilities) for each example."""
    from transformers import LogitsProcessor, LogitsProcessorList

    class Probabilities(LogitsProcessor):
        def __init__(self):
            self.steps = []

        def __call__(self, input_ids, scores):
            self.steps.append(scores.float().softmax(-1).amax(-1).cpu())
            return scores

    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in collate(examples, pad_id, left=True).items()}
    seen = Probabilities()
    out = model.generate(**inputs, do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
                         eos_token_id=end_ids, pad_token_id=pad_id, repetition_penalty=1.0,
                         logits_processor=LogitsProcessorList([seen]))
    probs = torch.stack(seen.steps, 1)
    new = []
    for i, ids in enumerate(out[:, inputs["input_ids"].shape[1]:].tolist()):
        stop = next((j for j, t in enumerate(ids) if t in end_ids), len(ids))
        new.append((ids[:stop], probs[i, :stop].tolist()))
    return new


class Reader:
    """A loaded model that answers for a list of receipts."""

    def __init__(self, model, encoder):
        self.model, self.encoder = model, encoder

    def answer(self, images):
        """[(text, confidence per field)] for PIL images."""
        self.model.eval()
        enc, out = self.encoder, []
        for ids, probs in generate(self.model, [enc(i) for i in images], enc.end_ids, enc.pad_id):
            text = enc.tok.decode(ids, skip_special_tokens=True)
            ends = [len(enc.tok.decode(ids[:n + 1], skip_special_tokens=True)) for n in range(len(ids))]
            out.append((text, checks.field_confidence(text, ends, probs)))
        return out

    def predict(self, rows):
        """Records for runs.predict."""
        return [{"output": t, "conf": c} for t, c in self.answer([r["image"]() for r in rows])]


def load(model_name=MODEL, adapter=None, trainable=False, pixels=MAX_PIXELS):
    """4-bit NF4 language model with a float16 vision encoder; plain float32 without a GPU (app only)."""
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    gpu = torch.cuda.is_available()
    settings = {"dtype": torch.float32}
    if gpu:
        # float16 compute: the T4 has no bf16. No autocast, so float32 parts of the model stay float32.
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
                                   llm_int8_skip_modules=["lm_head", "model.visual"])
        settings = {"dtype": torch.float16, "quantization_config": quant, "device_map": {"": 0}}
    model, info = AutoModelForImageTextToText.from_pretrained(model_name, output_loading_info=True, **settings)
    missing = [k for k in info["missing_keys"] if "lm_head" not in k]
    if missing:
        raise RuntimeError(f"weights not loaded: {missing[:5]}")
    model.requires_grad_(False)
    if adapter or trainable:
        from peft import LoraConfig, PeftModel, get_peft_model

        if adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
        else:
            model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                     target_modules=TARGET_PATTERN))
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    return Reader(model, Encoder(AutoProcessor.from_pretrained(model_name), pixels))


def train(folder, rows, dev, epochs, seed, batch, deadline, log, lr=1e-4, model_name=MODEL,
          pixels=MAX_PIXELS):
    """Train with a validation evaluation per epoch. Returns the history, or None if the budget stopped it.

    folder/state.pt points at the last finished epoch; folder/best holds the best validation micro F1.
    """
    torch.manual_seed(seed)
    state_path = folder / "state.pt"
    state = torch.load(state_path, weights_only=False) if state_path.exists() else None
    if state and state["epoch"] >= epochs:
        return state["history"]
    reader = load(model_name, folder / f"epoch{state['epoch']}" if state else None, trainable=True,
                  pixels=pixels)
    model, enc = reader.model, reader.encoder
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    steps = math.ceil(len(rows) / batch)
    total, warmup = steps * epochs, max(1, steps * epochs // 20)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 8)  # the default 2^16 overflows for many first steps
    history, best, first, last_minutes = [], -1.0, 0, 0.0
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        history, best, first = state["history"], state["best"], state["epoch"]
        last_minutes = history[-1]["minutes"]

    # the longest answers first, so that a lack of memory shows now and not after hours
    longest = sorted(rows, key=lambda r: -len(dumps(r["raw"])))[:MICRO]
    model.train()
    answer_loss(model, {k: v.cuda() for k, v in collate(
        [enc.training_example(r["image"](), r["raw"]) for r in longest], enc.pad_id).items()}).backward()
    opt.zero_grad(set_to_none=True)
    log(f"longest batch fits: {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")

    for epoch in range(first, epochs):
        if time.time() + 60 * last_minutes > deadline:
            return None
        start = time.time()
        order = random.Random(seed * 1000 + epoch).sample(rows, len(rows))
        model.train()
        losses, seconds, skipped = [], [], 0
        for i in range(0, len(order), batch):
            tick = time.perf_counter()
            examples = [enc.training_example(r["image"](), r["raw"]) for r in order[i:i + batch]]
            tokens, loss = sum(sum(t != -100 for t in x["labels"]) for x in examples), 0.0
            for j in range(0, len(examples), MICRO):  # gradients add up to the mean over the batch's answer tokens
                part = {k: v.cuda() for k, v in collate(examples[j:j + MICRO], enc.pad_id).items()}
                part_loss = answer_loss(model, part) / tokens
                if not torch.isfinite(part_loss):
                    raise RuntimeError(f"non-finite loss at epoch {epoch + 1}, batch {i // batch}")
                scaler.scale(part_loss).backward()
                loss += part_loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if scaler.get_scale() < before:  # float16 overflow: the optimizer did not move
                skipped += 1
            else:
                sched.step()
            losses.append(loss)
            seconds.append(time.perf_counter() - tick)
            if len(losses) % 25 == 0:
                log(f"epoch {epoch + 1} step {len(losses)}/{steps} loss {sum(losses[-25:]) / 25:.4f}")
        tick = time.perf_counter()
        if skipped == len(losses):
            raise RuntimeError("every optimizer step was skipped, the model has not changed")
        outputs = []
        for i in range(0, len(dev), batch):
            outputs += [t for t, _ in reader.answer([r["image"]() for r in dev[i:i + batch]])]
        dev_scores = metrics.score(metrics.counts(dev, outputs))
        last_minutes = (time.time() - start) / 60
        history.append({"epoch": epoch + 1, "loss": sum(losses) / len(losses), "validation": dev_scores,
                        "skipped_steps": skipped, "minutes": last_minutes, "step_seconds": sorted(seconds)[len(seconds) // 2],
                        "eval_seconds_per_receipt": (time.perf_counter() - tick) / len(dev),
                        "gpu_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
        log(json.dumps(history[-1]))
        model.save_pretrained(folder / f"epoch{epoch + 1}")
        if dev_scores["micro_f1"] > best:
            best = dev_scores["micro_f1"]
            model.save_pretrained(folder / "best")
        torch.save({"epoch": epoch + 1, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "history": history, "best": best}, folder / "state.tmp")
        (folder / "state.tmp").replace(state_path)
        shutil.rmtree(folder / f"epoch{epoch}", ignore_errors=True)
    return history
