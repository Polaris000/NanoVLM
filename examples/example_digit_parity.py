#!/usr/bin/env python3
"""Quick example: train on digit parity (odd/even classification)."""

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from nanovlm import config, dataset, train

def build_digit_parity_splits(cfg):
    vocab = dataset.build_vocab(list("oddeven"))

    class SimpleDataset:
        def __init__(self, n):
            self.n = n
        def __len__(self):
            return self.n
        def __getitem__(self, idx):
            # Generate a 32x64 image with a digit
            img = Image.new("L", (cfg.img_w, cfg.img_h), 255)
            draw = ImageDraw.Draw(img)
            digit = str((idx % 10))
            draw.text((10, 10), digit, fill=0)
            img_tensor = torch.tensor(list(img.getdata()), dtype=torch.float32).view(1, cfg.img_h, cfg.img_w) / 255.0  # noqa: F821

            answer = "odd" if int(digit) % 2 else "even"
            dec_in = [vocab.bos_idx] + vocab.encode(answer)
            dec_tgt = vocab.encode(answer) + [vocab.eos_idx]
            return img_tensor, torch.tensor(dec_in), torch.tensor(dec_tgt), None, answer

    train_ds = SimpleDataset(1000)
    val_ds = SimpleDataset(100)
    test_ds = SimpleDataset(10)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                               collate_fn=dataset.collate_batch)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size,
                             collate_fn=dataset.collate_batch)
    return train_loader, val_loader, test_ds, vocab

dataset.DATASET_REGISTRY["digit_parity"] = build_digit_parity_splits

cfg = config.build_config("baseline", dataset_version="digit_parity", task_mode="none",
                          epochs=5, verbose=True)
train.main(cfg)
