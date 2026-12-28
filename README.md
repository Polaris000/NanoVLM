# NanoVLM

The smallest possible vision-language model, built up in 5 architectural steps and
4 task steps, in the spirit of [micrograd](https://github.com/karpathy/micrograd) /
[nanoGPT](https://github.com/karpathy/nanoGPT). Everything trains in seconds to
minutes on CPU/MPS on a synthetic task: read a tiny (32x64) grayscale image of an
equation like `7+5=` and answer questions about it.

![Training the grounded recipe to 96% multi-task accuracy in ~5 minutes](assets/grounded_curves.png)

`config.py` defines a handful of curated **recipes** -- named, historically
faithful experiments you can run and diff against each other -- and one `Config`
dataclass lets you freely scale hyperparameters within any of them.

## Quickstart

```bash
pip install -e .
nanovlm-train --list-recipes
nanovlm-train --recipe baseline --dry-run     # smoke-test only, no training
nanovlm-train --recipe baseline               # full training run
nanovlm-train --recipe grounded --epochs 20 --d-model 256 --visualize-every 5
```

Each run writes a timestamped directory under `runs/` with the config, a dataset
sample grid, a checkpoint, loss/accuracy curves (always `.html`, `.png` if you
`pip install kaleido`), and a qualitative PASS/FAIL table printed to stdout.
Every epoch also logs batch and per-sample generation latency, not just loss/accuracy.

## Recipes

| recipe | what changed |
|---|---|
| `baseline` | Flat linear patch projection + joint causal attention over `[vision\|text]`. |
| `convstem` | Swaps the linear patch projection for a 2-layer conv stem (2D inductive bias). |
| `pixel_unshuffle` | Pixel-unshuffle token compression (128 -> 32 visual tokens) + Prefix-LM attention. |
| `instruction` | Same architecture as `pixel_unshuffle`, trained multi-task (`READ:` OCR / `SOLVE:` arithmetic). |
| `chain_of_thought` | Same as `instruction`, but `SOLVE:` emits a scratchpad (`7+5=12`) instead of jumping to the answer. |
| `grounded` | Adds `LOCATE: <char>`, which must emit a `[x1,y1,x2,y2]` bounding box. |

## Examples

Below are training curves and dataset samples from two recipes. All images are exported
to `runs/<recipe>_<timestamp>/` after each training run.

### Built-in Recipe: Grounded (Multi-task with Bounding Boxes)

Dataset samples with READ, SOLVE, and LOCATE tasks:

![Grounded samples](assets/grounded_samples.png)

Predicted bounding boxes (red) overlaid on test images:

![Grounded locate predictions](assets/grounded_locate.png)

### Custom Dataset Example: Digit Parity Classification

A simple dataset generated on-the-fly — classify digits as odd/even. See the
["Bring your own dataset"](#bring-your-own-dataset) section below for the full code.

Dataset samples:

![Digit parity samples](assets/digit_parity_samples.png)

Training curves after 5 epochs on CPU/MPS:

![Digit parity curves](assets/digit_parity_curves.png)

---

See `nanovlm/config.py` for the exact hyperparameters each recipe uses, and
`nanovlm/vlm.py` for the five model classes themselves (each is small and
self-contained -- compare `convstem` vs `baseline` to see exactly what changed).

## Inspecting a model

`nanovlm/visualize.py` has everything used to teach the models, not just train
them: dataset sample grids, generation traces, attention-mass heatmaps over the
image, embedding PCA + cosine-similarity clustering, and:

```python
from nanovlm import visualize
visualize.inspect_forward_pass(model, image, dec_input_ids, device, prompt="SOLVE:", model_version="instruction")
```

which walks one forward pass end-to-end: the input, what the vision stem reacted
to, the actual attention mask used, hidden-state norm per layer (also a NaN /
exploding-activation guard), and the top-k next-token probabilities at the final
position. Pass `--inspect-forward-pass` to `nanovlm-train` to run it automatically
at the end of a training run.

## Bring your own dataset

Register a builder function with `DATASET_REGISTRY`:

```python
from nanovlm import config, dataset, train

def build_my_splits(cfg):
    vocab = dataset.build_vocab(["class1", "class2"])
    # Return (train_loader, val_loader, test_ds, vocab)
    # Each example: (img_tensor[C,H,W], dec_in, dec_tgt, task_or_None, answer_str)
    return train_loader, val_loader, test_ds, vocab

dataset.DATASET_REGISTRY["my_task"] = build_my_splits
cfg = config.build_config("baseline", dataset_version="my_task")
train.main(cfg)
```

See [`examples/example_digit_parity.py`](examples/example_digit_parity.py) for a runnable end-to-end
example generating synthetic data on the fly (achieves 95%+ accuracy in seconds).

The only constraint: each example returns `(img_tensor[C,H,W], dec_in, dec_tgt, task_or_None, answer_str)`.
The `img_channels` config (default 1 for grayscale) is threaded into every model automatically, so RGB photos
are a config change, not code.

## Tests

```bash
python -m nanovlm.tests      # or: pytest nanovlm/tests.py
```

Plain-assert smoke tests covering vocab round-tripping, dataset shapes, attention
mask correctness, and an end-to-end forward+backward pass for every recipe at tiny
sizes -- both a regression check and a teaching tool for the package's invariants.
