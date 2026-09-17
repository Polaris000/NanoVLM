"""Single config that scales the whole package, plus the curated recipe registry.

RECIPES intentionally does NOT expose every model x dataset combination as a flag
matrix -- most combinations don't make sense (vlm1/vlm2 have no prompt-conditioning,
vlm5's vocab only exists on dataset v4). Instead each recipe is a named, historically
faithful experiment (these are the exact six runs the original notebook produced),
and users scale within a recipe via the Config fields below.
"""

import dataclasses
from dataclasses import dataclass, field


@dataclass
class Config:
    recipe: str = "baseline"
    model_version: str = "vlm1"
    dataset_version: str = "v1"
    task_mode: str = "none"  # "none" | "multitask" | "grounded"

    seed: int = 42
    device: str | None = None  # None -> auto-detect

    # data
    img_h: int = 32
    img_w: int = 64
    img_channels: int = 1  # 1 = grayscale (all built-in recipes); set 3 for RGB real-world data
    train_size: int = 8000
    val_size: int = 500
    test_size: int = 10
    batch_size: int = 64

    # model (scale knobs)
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 4
    dim_feedforward: int = 512
    patch_size: int = 8  # vlm1 only
    stem_dim: int = 64  # vlm2+
    max_txt_len: int = 32

    # optimization
    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-2
    max_new_tokens: int = 8

    # verbosity / reporting
    verbose: bool = True
    log_every: int = 1
    visualize_every: int = 0  # 0 = only visualize at the end
    inspect_forward_pass: bool = False
    dry_run: bool = False

    # io
    out_dir: str = "runs"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# name -> overrides applied on top of Config() defaults
RECIPES: dict[str, dict] = {
    "baseline": dict(
        model_version="vlm1",
        dataset_version="v1",
        task_mode="none",
        epochs=5,
        max_new_tokens=4,
        description="Flat linear patch projection + joint causal self-attention over [vision|text].",
    ),
    "convstem": dict(
        model_version="vlm2",
        dataset_version="v1",
        task_mode="none",
        epochs=15,
        max_new_tokens=4,
        description="Swaps the linear patch projection for a 2-layer conv stem (2D inductive bias).",
    ),
    "pixel_unshuffle": dict(
        model_version="vlm3",
        dataset_version="v1",
        task_mode="none",
        epochs=20,
        max_new_tokens=4,
        description="Adds pixel-unshuffle token compression (128 -> 32 visual tokens) + Prefix-LM attention.",
    ),
    "instruction": dict(
        model_version="vlm4",
        dataset_version="v2",
        task_mode="multitask",
        epochs=10,
        max_new_tokens=6,
        train_size=10000,
        val_size=600,
        description="Same architecture as pixel_unshuffle, trained multi-task (READ: OCR / SOLVE: arithmetic).",
    ),
    "chain_of_thought": dict(
        model_version="vlm4",
        dataset_version="v3",
        task_mode="multitask",
        epochs=10,
        max_new_tokens=8,
        train_size=10000,
        val_size=600,
        description="Same as instruction, but SOLVE targets emit a scratchpad ('7+5=12') instead of jumping to the answer.",
    ),
    "grounded": dict(
        model_version="vlm5",
        dataset_version="v4",
        task_mode="grounded",
        epochs=10,
        max_new_tokens=15,
        train_size=12000,
        val_size=600,
        max_txt_len=40,
        dim_feedforward=256,
        description="Adds a third task, LOCATE:, which emits a '[x1,y1,x2,y2]' bounding box for a queried character.",
    ),
}


def list_recipes() -> str:
    lines = []
    for name, spec in RECIPES.items():
        lines.append(f"{name:<18} {spec['model_version']:<6} {spec['dataset_version']:<4} {spec['description']}")
    return "\n".join(lines)


def build_config(recipe: str, **overrides) -> Config:
    assert recipe in RECIPES, f"unknown recipe {recipe!r}, choose from {list(RECIPES)}"
    spec = dict(RECIPES[recipe])
    spec.pop("description", None)
    cfg = Config(recipe=recipe, **spec)
    for key, value in overrides.items():
        if value is None:
            continue
        assert hasattr(cfg, key), f"unknown config field {key!r}"
        setattr(cfg, key, value)
    return cfg
