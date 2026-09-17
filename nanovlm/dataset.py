"""Synthetic visual-arithmetic datasets, one class per task-progression step.

All four dataset variants render a tiny grayscale image of an equation like
"7+5=" and return a standardized 5-tuple:

    (img_tensor, dec_in, dec_tgt, task, answer)

`task` is None for the plain v1 dataset (no instruction prefix) and a string
like "READ:" / "SOLVE:" / "LOCATE: 7" otherwise. Standardizing the return shape
is what lets train.py/visualize.py use one code path for every recipe instead
of five.
"""

import random
import re

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset

PAD_IDX = 0
BOS_IDX = 1
EOS_IDX = 2
IGNORE_INDEX = -100

_BASE_CHARS = ["<pad>", "<bos>", "<eos>"]
_DIGITS = [str(i) for i in range(10)]
_ARITH_OPS = ["+", "-", "="]


class Vocab:
    """Character-level vocabulary. <pad>/<bos>/<eos> always occupy indices 0/1/2."""

    def __init__(self, chars: list[str]):
        assert chars[:3] == _BASE_CHARS, "vocab must start with <pad>, <bos>, <eos>"
        self.chars = chars
        self.char2idx = {c: i for i, c in enumerate(chars)}
        self.idx2char = {i: c for i, c in enumerate(chars)}
        self.pad_idx = self.char2idx["<pad>"]
        self.bos_idx = self.char2idx["<bos>"]
        self.eos_idx = self.char2idx["<eos>"]
        assert (self.pad_idx, self.bos_idx, self.eos_idx) == (PAD_IDX, BOS_IDX, EOS_IDX)

    def __len__(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.char2idx[c] for c in text]

    def decode(self, ids, strip_special: bool = True) -> str:
        special = {self.pad_idx, self.eos_idx} if strip_special else set()
        return "".join(self.idx2char[int(i)] for i in ids if int(i) not in special)


def build_vocab(extra_chars: list[str] = ()) -> Vocab:
    chars = list(_BASE_CHARS)
    for c in _DIGITS + _ARITH_OPS + list(extra_chars):
        if c not in chars:
            chars.append(c)
    return Vocab(chars)


VOCAB_V1 = build_vocab([])
VOCAB_MULTITASK = build_vocab([":", " "] + list("READSOLV"))
VOCAB_GROUNDED = build_vocab([":", " ", "[", "]", ","] + list("READSOLVCAT"))


def render_equation(img_w: int, img_h: int, text: str, font=None, track_bboxes: bool = False):
    """Renders `text` onto a jittered-position grayscale canvas.

    If track_bboxes, also returns a dict mapping each character in `text` to its
    (left, top, right, bottom) bounding box on the canvas (first occurrence wins).
    """
    img = Image.new("L", (img_w, img_h), color=0)
    draw = ImageDraw.Draw(img)

    x = random.randint(4, 10)
    y = random.randint(4, 10)

    bboxes = None
    if not track_bboxes:
        draw.text((x, y), text, fill=255, font=font)
    else:
        font = font or ImageFont.load_default()
        bboxes = {}
        for ch in text:
            left, top, right, bottom = draw.textbbox((x, y), ch, font=font)
            left = max(0, min(img_w - 1, left))
            right = max(0, min(img_w, right))
            top = max(0, min(img_h - 1, top))
            bottom = max(0, min(img_h, bottom))
            if ch not in bboxes:
                bboxes[ch] = (left, top, right, bottom)
            draw.text((x, y), ch, fill=255, font=font)
            x += max(right - left, 6)

    img_tensor = torch.tensor(list(img.getdata()), dtype=torch.float32)
    img_tensor = (img_tensor / 255.0).view(1, img_h, img_w)
    return img_tensor, bboxes


def _sample_equation():
    a = random.randint(0, 9)
    b = random.randint(0, 9)
    op = random.choice(["+", "-"])
    ans = a + b if op == "+" else a - b
    return a, b, op, ans, f"{a}{op}{b}="


class ArithmeticDataset(Dataset):
    """v1: image shows 'a+b=', target is the bare numeric answer. No task prompt."""

    def __init__(self, vocab: Vocab, size: int = 5000, img_w: int = 64, img_h: int = 32):
        self.vocab = vocab
        self.size = size
        self.img_w = img_w
        self.img_h = img_h

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx):
        _, _, _, ans, prompt_text = _sample_equation()
        answer = str(ans)

        img_tensor, _ = render_equation(self.img_w, self.img_h, prompt_text)

        dec_in = [self.vocab.bos_idx] + self.vocab.encode(answer)
        dec_tgt = self.vocab.encode(answer) + [self.vocab.eos_idx]

        return img_tensor, torch.tensor(dec_in), torch.tensor(dec_tgt), None, answer


class MultiTaskDataset(Dataset):
    """v2: same image, but randomly asked READ: (OCR) or SOLVE: (arithmetic)."""

    def __init__(self, vocab: Vocab, size: int = 8000, img_w: int = 64, img_h: int = 32):
        self.vocab = vocab
        self.size = size
        self.img_w = img_w
        self.img_h = img_h

    def __len__(self) -> int:
        return self.size

    def _solve_answer(self, equation_str: str, ans: int) -> str:
        return str(ans)

    def __getitem__(self, idx):
        _, _, _, ans, equation_str = _sample_equation()
        img_tensor, _ = render_equation(self.img_w, self.img_h, equation_str)

        task = random.choice(["READ:", "SOLVE:"])
        answer = equation_str if task == "READ:" else self._solve_answer(equation_str, ans)

        prompt_ids = [self.vocab.bos_idx] + self.vocab.encode(f"{task} ")
        ans_ids = self.vocab.encode(answer) + [self.vocab.eos_idx]
        full_seq = prompt_ids + ans_ids

        dec_in = full_seq[:-1]
        dec_tgt = full_seq[1:]
        prompt_len = len(prompt_ids)
        dec_tgt = [IGNORE_INDEX if i < prompt_len - 1 else t for i, t in enumerate(dec_tgt)]

        return img_tensor, torch.tensor(dec_in), torch.tensor(dec_tgt), task, answer


class ThinkingDataset(MultiTaskDataset):
    """v3: identical to MultiTaskDataset except SOLVE emits a scratchpad ('7+5=12')."""

    def _solve_answer(self, equation_str: str, ans: int) -> str:
        return f"{equation_str}{ans}"


class GroundedDataset(Dataset):
    """v4: adds LOCATE: <char>, which must emit that character's '[x1,y1,x2,y2]' bbox."""

    def __init__(self, vocab: Vocab, size: int = 10000, img_w: int = 64, img_h: int = 32):
        self.vocab = vocab
        self.size = size
        self.img_w = img_w
        self.img_h = img_h
        self.font = ImageFont.load_default()

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx):
        a, b, op, ans, _ = _sample_equation()
        chars_in_eq = [str(a), op, str(b), "="]
        equation_str = "".join(chars_in_eq)

        img_tensor, bboxes = render_equation(
            self.img_w, self.img_h, equation_str, font=self.font, track_bboxes=True
        )

        task_choice = random.choice(["READ:", "SOLVE:", "LOCATE:"])
        if task_choice == "READ:":
            task_prompt = "READ:"
            answer = equation_str
        elif task_choice == "SOLVE:":
            task_prompt = "SOLVE:"
            answer = f"{equation_str}{ans}"
        else:
            target_char = random.choice([str(a), op, str(b)])
            task_prompt = f"LOCATE: {target_char}"
            box = bboxes[target_char]
            answer = f"[{box[0]},{box[1]},{box[2]},{box[3]}]"

        prompt_ids = [self.vocab.bos_idx] + self.vocab.encode(f"{task_prompt} ")
        ans_ids = self.vocab.encode(answer) + [self.vocab.eos_idx]
        full_seq = prompt_ids + ans_ids

        dec_in = torch.tensor(full_seq[:-1], dtype=torch.long)
        dec_tgt = torch.tensor(full_seq[1:], dtype=torch.long)
        num_prompt_steps = len(prompt_ids) - 1
        dec_tgt[:num_prompt_steps] = IGNORE_INDEX

        return img_tensor, dec_in, dec_tgt, task_prompt, answer


def collate_batch(batch):
    assert len(batch) > 0, "empty batch"
    imgs, ins, tgts, tasks, answers = zip(*batch)
    imgs = torch.stack(imgs, 0)

    max_len = max(len(x) for x in ins)
    padded_ins = torch.full((len(ins), max_len), PAD_IDX, dtype=torch.long)
    padded_tgts = torch.full((len(tgts), max_len), IGNORE_INDEX, dtype=torch.long)

    for i, (seq_in, seq_tgt) in enumerate(zip(ins, tgts)):
        padded_ins[i, : len(seq_in)] = seq_in
        padded_tgts[i, : len(seq_tgt)] = seq_tgt

    return imgs, padded_ins, padded_tgts, list(tasks), list(answers)


def _build_synthetic_splits(dataset_cls, vocab):
    """Returns a DATASET_REGISTRY builder ("recipe") for a generative Dataset class.

    A builder is just `(cfg) -> (train_loader, val_loader, test_ds, vocab)`. This
    one seeds each split differently (train: `seed`, val: `seed + 1000`, test:
    `seed + 2000`, matching the reference notebook) so the same seed always
    reproduces the same train batches / val set / held-out qualitative examples,
    then wraps everything in DataLoaders with the shared `collate_batch`.

    To plug in your own dataset (synthetic or real), write your own builder
    function with this same signature and register it:

        def build_my_splits(cfg):
            vocab = build_vocab([...])            # or your own Vocab-like object
            train_ds, val_ds, test_ds = ...        # however you want to load/split
            train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                                       shuffle=True, collate_fn=collate_batch)
            val_loader = DataLoader(val_ds, batch_size=cfg.batch_size,
                                     collate_fn=collate_batch)
            return train_loader, val_loader, test_ds, vocab

        DATASET_REGISTRY["my_task"] = build_my_splits

    Each example just needs to be `(img_tensor[C, H, W], dec_in, dec_tgt, task_or_None,
    answer_str)` -- nothing else here cares whether the data was generated or loaded
    from disk. See README.md's "Bring your own dataset" section.
    """

    def build(cfg):
        random.seed(cfg.seed)
        train_ds = dataset_cls(vocab, size=cfg.train_size, img_w=cfg.img_w, img_h=cfg.img_h)

        random.seed(cfg.seed + 1000)
        val_ds = dataset_cls(vocab, size=cfg.val_size, img_w=cfg.img_w, img_h=cfg.img_h)

        random.seed(cfg.seed + 2000)
        test_ds = dataset_cls(vocab, size=cfg.test_size, img_w=cfg.img_w, img_h=cfg.img_h)

        random.seed()

        g = torch.Generator().manual_seed(cfg.seed)
        train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_batch, generator=g
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_batch
        )
        return train_loader, val_loader, test_ds, vocab

    return build


DATASET_REGISTRY = {
    "v1": _build_synthetic_splits(ArithmeticDataset, VOCAB_V1),
    "v2": _build_synthetic_splits(MultiTaskDataset, VOCAB_MULTITASK),
    "v3": _build_synthetic_splits(ThinkingDataset, VOCAB_MULTITASK),
    "v4": _build_synthetic_splits(GroundedDataset, VOCAB_GROUNDED),
}


def get_data(cfg):
    """Dispatches to the registered builder ("recipe") for cfg.dataset_version.

    Every entry in DATASET_REGISTRY is a function `(cfg) -> (train_loader,
    val_loader, test_ds, vocab)`. The four built-in ones generate synthetic data
    on the fly; see `_build_synthetic_splits` for how to register your own.
    """
    assert cfg.dataset_version in DATASET_REGISTRY, (
        f"unknown dataset_version {cfg.dataset_version!r}, choose from {list(DATASET_REGISTRY)}"
    )
    return DATASET_REGISTRY[cfg.dataset_version](cfg)


def compute_iou(box1, box2) -> float:
    """IoU between two [x1, y1, x2, y2] boxes, used to score LOCATE: predictions."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def parse_box(text: str):
    """Parses '[x1,y1,x2,y2]' into a list of 4 ints, or None if malformed."""
    match = re.search(r"\[(\d+),(\d+),(\d+),(\d+)\]", text)
    if match:
        return [int(v) for v in match.groups()]
    return None
