"""Small cross-cutting helpers: device/seed, timing, run-dir + checkpoint I/O, logging."""

import json
import os
import random
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch


def get_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Timer:
    """Context manager measuring wall-clock elapsed time in milliseconds."""

    def __enter__(self):
        self._start = time.perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, *exc_info):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        return False


class History:
    """Append-only dict-of-lists for per-epoch metrics, with json persistence."""

    def __init__(self):
        self._data: dict[str, list] = defaultdict(list)

    def append(self, **kwargs) -> None:
        for key, value in kwargs.items():
            self._data[key].append(value)

    def __getitem__(self, key):
        return self._data[key]

    def __contains__(self, key):
        return key in self._data

    def to_dict(self) -> dict:
        return dict(self._data)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "History":
        hist = cls()
        with open(path) as f:
            data = json.load(f)
        for key, values in data.items():
            hist._data[key] = list(values)
        return hist


def log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(msg)


def make_run_dir(out_dir: str, recipe: str, config_dict: dict | None = None) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(out_dir, f"{recipe}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    if config_dict is not None:
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)
    return run_dir


def save_checkpoint(model: torch.nn.Module, path: str) -> None:
    torch.save(model.state_dict(), path)


def load_checkpoint(model: torch.nn.Module, path: str, device: torch.device) -> None:
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
