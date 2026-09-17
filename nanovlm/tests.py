"""Plain-assert smoke tests, doubling as documentation of the package's invariants.

Run standalone (`python -m nanovlm.tests`, loops over test_* functions and prints
PASS/FAIL) or collect explicitly with pytest (`pytest nanovlm/tests.py` -- pytest
can collect an explicit file path regardless of its naming pattern).
"""

import os
import sys
import tempfile

import torch
import torch.nn as nn

from . import config as config_module
from . import dataset as dataset_module
from . import train as train_module
from . import utils as utils_module
from . import visualize as visualize_module
from .dataset import (
    DATASET_REGISTRY,
    IGNORE_INDEX,
    PAD_IDX,
    VOCAB_GROUNDED,
    VOCAB_MULTITASK,
    VOCAB_V1,
    ArithmeticDataset,
    GroundedDataset,
    MultiTaskDataset,
    ThinkingDataset,
    collate_batch,
    compute_iou,
    parse_box,
)
from .vlm import MODEL_REGISTRY, build_causal_mask, build_model, build_prefix_mask


def test_vocab_roundtrip():
    for vocab in (VOCAB_V1, VOCAB_MULTITASK, VOCAB_GROUNDED):
        assert (vocab.pad_idx, vocab.bos_idx, vocab.eos_idx) == (0, 1, 2)
        text = "".join(c for c in vocab.chars if c not in ("<pad>", "<bos>", "<eos>"))
        ids = vocab.encode(text)
        assert vocab.decode(ids, strip_special=False) == text


def test_collate_batch_padding():
    ds = ArithmeticDataset(VOCAB_V1, size=4)
    batch = [ds[i] for i in range(4)]
    imgs, dec_in, dec_tgt, tasks, answers = collate_batch(batch)

    assert imgs.shape[0] == 4 and imgs.shape[1:] == (1, 32, 64)
    assert dec_in.shape == dec_tgt.shape
    assert dec_in.dtype == torch.long and dec_tgt.dtype == torch.long
    max_len = dec_in.shape[1]
    for i, (_, seq_in, seq_tgt, _, _) in enumerate(batch):
        assert torch.equal(dec_in[i, : len(seq_in)], seq_in)
        assert (dec_in[i, len(seq_in) :] == PAD_IDX).all()
        assert (dec_tgt[i, len(seq_tgt) :] == IGNORE_INDEX).all()
    assert tasks == [None, None, None, None]
    assert len(answers) == 4


def test_dataset_shapes_and_tasks():
    cases = [
        (ArithmeticDataset(VOCAB_V1, size=5), False),
        (MultiTaskDataset(VOCAB_MULTITASK, size=5), True),
        (ThinkingDataset(VOCAB_MULTITASK, size=5), True),
        (GroundedDataset(VOCAB_GROUNDED, size=5), True),
    ]
    for ds, expects_task in cases:
        for i in range(len(ds)):
            img, dec_in, dec_tgt, task, answer = ds[i]
            assert img.shape == (1, 32, 64)
            assert dec_in.dtype == torch.long and dec_tgt.dtype == torch.long
            assert dec_in.shape == dec_tgt.shape
            assert isinstance(answer, str) and len(answer) > 0
            assert (task is not None) == expects_task


def test_grounded_locate_bboxes_are_valid():
    ds = GroundedDataset(VOCAB_GROUNDED, size=40)
    found_locate = False
    for i in range(len(ds)):
        _, _, _, task, answer = ds[i]
        if task.startswith("LOCATE:"):
            found_locate = True
            box = parse_box(answer)
            assert box is not None and len(box) == 4
            x1, y1, x2, y2 = box
            assert 0 <= x1 <= x2 <= 64
            assert 0 <= y1 <= y2 <= 32
    assert found_locate, "expected at least one LOCATE: sample in 40 draws"


def test_compute_iou():
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert 0.0 < compute_iou([0, 0, 10, 10], [5, 5, 15, 15]) < 1.0


def test_attention_masks():
    device = torch.device("cpu")

    mask = build_prefix_mask(num_vis=2, num_txt=3, device=device)
    assert mask.dtype == torch.bool and mask.shape == (5, 5)
    assert not mask[:2, :2].any(), "vision tokens should attend to each other bidirectionally"
    assert mask[:2, 2:].all(), "vision tokens must not attend to text"
    assert not mask[2:, :2].any(), "text tokens must attend to all vision tokens"
    expected_text_causal = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
    assert torch.equal(mask[2:, 2:], expected_text_causal)

    causal = build_causal_mask(total_len=4, device=device)
    assert causal.shape == (4, 4)
    assert torch.isinf(causal[0, 1]) and causal[0, 0] == 0


def _tiny_cfg(model_version: str, dataset_version: str, task_mode: str) -> config_module.Config:
    return config_module.Config(
        model_version=model_version, dataset_version=dataset_version, task_mode=task_mode,
        d_model=16, nhead=2, num_layers=1, dim_feedforward=32, batch_size=4,
        train_size=8, val_size=4, test_size=2, max_txt_len=24,
    )


def test_models_forward_shapes_and_prompt_invariant():
    device = torch.device("cpu")
    specs = [
        ("vlm1", "v1", "none", ""),
        ("vlm2", "v1", "none", ""),
        ("vlm3", "v1", "none", ""),
        ("vlm4", "v2", "multitask", "SOLVE:"),
        ("vlm5", "v4", "grounded", "READ:"),
    ]
    for model_version, dataset_version, task_mode, prompt in specs:
        cfg = _tiny_cfg(model_version, dataset_version, task_mode)
        _, _, test_ds, vocab = dataset_module.get_data(cfg)
        model = build_model(cfg, vocab).to(device)

        img, dec_in, dec_tgt, _, _ = test_ds[0]
        logits = model(img.unsqueeze(0), dec_in.unsqueeze(0))
        assert logits.shape == (1, dec_in.shape[0], len(vocab)), model_version

        pred = model.generate(img.unsqueeze(0), prompt=prompt, max_new_tokens=6, device=device)
        assert isinstance(pred, str)

        if model_version in ("vlm1", "vlm2", "vlm3"):
            try:
                model.generate(img.unsqueeze(0), prompt="SOLVE:", device=device)
                assert False, f"{model_version} should reject a non-empty prompt"
            except AssertionError as e:
                assert "not prompt-conditioned" in str(e)


def test_recipe_registry_consistency():
    """Every recipe resolves to a valid model x dataset pair and, at tiny sizes,
    survives one real forward+backward pass without a non-finite loss."""
    device = torch.device("cpu")
    for name in config_module.RECIPES:
        cfg = config_module.build_config(
            name, d_model=16, nhead=2, num_layers=1, dim_feedforward=32,
            batch_size=4, train_size=8, val_size=4, test_size=2,
        )
        assert cfg.model_version in MODEL_REGISTRY, name
        assert cfg.dataset_version in DATASET_REGISTRY, name

        train_loader, _, _, vocab = dataset_module.get_data(cfg)
        model = build_model(cfg, vocab).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

        imgs, dec_in, dec_tgt, _, _ = next(iter(train_loader))
        logits = model(imgs, dec_in)
        loss = criterion(logits.view(-1, logits.size(-1)), dec_tgt.view(-1))
        loss.backward()
        optimizer.step()

        assert torch.isfinite(loss), f"recipe {name!r} produced non-finite loss"


def test_custom_dataset_registration():
    """The extension point documented in README's "Bring your own dataset":
    registering a builder function under a new name must make it reachable via
    cfg.dataset_version, with no other code path changes."""

    class TinyDataset(torch.utils.data.Dataset):
        def __init__(self, vocab, n=6):
            self.vocab = vocab
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            img = torch.zeros(1, 32, 64)
            answer = "5"
            dec_in = [self.vocab.bos_idx] + self.vocab.encode(answer)
            dec_tgt = self.vocab.encode(answer) + [self.vocab.eos_idx]
            return img, torch.tensor(dec_in), torch.tensor(dec_tgt), None, answer

    def build_tiny_splits(cfg):
        from torch.utils.data import DataLoader

        vocab = dataset_module.build_vocab([])
        train_loader = DataLoader(TinyDataset(vocab, n=8), batch_size=4, shuffle=True, collate_fn=collate_batch)
        val_loader = DataLoader(TinyDataset(vocab, n=4), batch_size=4, collate_fn=collate_batch)
        return train_loader, val_loader, TinyDataset(vocab, n=2), vocab

    DATASET_REGISTRY["_test_custom"] = build_tiny_splits
    try:
        cfg = config_module.Config(
            model_version="vlm1", dataset_version="_test_custom", task_mode="none",
            d_model=16, nhead=2, num_layers=1, dim_feedforward=32, max_txt_len=16,
        )
        train_loader, val_loader, test_ds, vocab = dataset_module.get_data(cfg)
        model = build_model(cfg, vocab)

        imgs, dec_in, dec_tgt, tasks, _ = next(iter(train_loader))
        logits = model(imgs, dec_in)
        assert logits.shape == (imgs.shape[0], dec_in.shape[1], len(vocab))
        assert tasks == [None] * imgs.shape[0]
    finally:
        del DATASET_REGISTRY["_test_custom"]


def test_rgb_img_channels():
    """img_channels is a config knob, not a code change -- a model built with
    img_channels=3 must accept RGB input and loudly reject grayscale input."""
    cfg = config_module.Config(
        model_version="vlm2", dataset_version="v1", task_mode="none", img_channels=3,
        d_model=16, nhead=2, num_layers=1, dim_feedforward=32, max_txt_len=16,
    )
    model = build_model(cfg, VOCAB_V1)

    rgb_image = torch.rand(1, 3, cfg.img_h, cfg.img_w)
    dec_in = torch.tensor([[VOCAB_V1.bos_idx]])
    logits = model(rgb_image, dec_in)
    assert logits.shape == (1, 1, len(VOCAB_V1))

    try:
        model(torch.rand(1, 1, cfg.img_h, cfg.img_w), dec_in)
        assert False, "expected an assertion error for a channel-count mismatch"
    except AssertionError as e:
        assert "expected" in str(e)


# --- utils.py -----------------------------------------------------------


def test_utils_timer_measures_elapsed_time():
    import time

    with utils_module.Timer() as t:
        time.sleep(0.01)
    assert t.elapsed_ms >= 10.0


def test_utils_history_roundtrip():
    history = utils_module.History()
    history.append(epoch=1, train_loss=0.5)
    history.append(epoch=2, train_loss=0.3)
    assert history["epoch"] == [1, 2]

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "history.json")
        history.save(path)
        loaded = utils_module.History.load(path)
        assert loaded.to_dict() == history.to_dict()


def test_utils_checkpoint_roundtrip():
    cfg = _tiny_cfg("vlm1", "v1", "none")
    model_a = build_model(cfg, VOCAB_V1)
    model_b = build_model(cfg, VOCAB_V1)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "model.pt")
        utils_module.save_checkpoint(model_a, path)
        utils_module.load_checkpoint(model_b, path, torch.device("cpu"))

    for p_a, p_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(p_a, p_b)


def test_utils_make_run_dir_writes_config():
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = utils_module.make_run_dir(tmp, "myrecipe", {"seed": 42})
        assert os.path.isdir(run_dir)
        assert os.path.basename(run_dir).startswith("myrecipe_")
        assert os.path.isfile(os.path.join(run_dir, "config.json"))


# --- train.py -------------------------------------------------------------


def test_smoke_test_clears_grads_and_returns_finite_loss():
    cfg = _tiny_cfg("vlm4", "v2", "multitask")
    train_loader, _, _, vocab = dataset_module.get_data(cfg)
    model = build_model(cfg, vocab)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    loss = train_module.smoke_test(model, train_loader, criterion, torch.device("cpu"), verbose=False)
    assert loss == loss and loss != float("inf")  # finite, not NaN
    assert all(p.grad is None for p in model.parameters()), "smoke_test must not leave gradients behind"


def test_train_one_epoch_actually_updates_parameters():
    cfg = _tiny_cfg("vlm1", "v1", "none")
    train_loader, _, _, vocab = dataset_module.get_data(cfg)
    model = build_model(cfg, vocab)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    before = [p.clone() for p in model.parameters()]
    avg_loss, avg_batch_latency_ms = train_module.train_one_epoch(
        model, train_loader, optimizer, criterion, torch.device("cpu")
    )

    assert avg_loss > 0 and avg_batch_latency_ms > 0
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters())), (
        "no parameter changed after an epoch of real gradient steps"
    )


def _evaluate_for(model_version, dataset_version, task_mode, max_new_tokens=8):
    cfg = _tiny_cfg(model_version, dataset_version, task_mode)
    cfg.max_new_tokens = max_new_tokens
    cfg.max_txt_len = max(cfg.max_txt_len, max_new_tokens + 16)
    _, val_loader, _, vocab = dataset_module.get_data(cfg)
    model = build_model(cfg, vocab)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    return train_module.evaluate(model, val_loader, criterion, torch.device("cpu"), task_mode, max_new_tokens)


def test_evaluate_none_task_mode_has_no_breakdown():
    val_loss, val_acc, breakdown, gen_latency_ms = _evaluate_for("vlm1", "v1", "none")
    assert val_loss > 0 and 0.0 <= val_acc <= 100.0
    assert breakdown == {}
    assert gen_latency_ms > 0


def test_evaluate_multitask_breakdown_keys():
    _, val_acc, breakdown, _ = _evaluate_for("vlm4", "v2", "multitask")
    assert 0.0 <= val_acc <= 100.0
    # read_acc/solve_acc only appear if that task was actually sampled into the tiny val set
    assert set(breakdown) <= {"read_acc", "solve_acc"}
    assert all(0.0 <= v <= 100.0 for v in breakdown.values())


def test_evaluate_grounded_mean_iou_in_unit_range():
    _, _, breakdown, _ = _evaluate_for("vlm5", "v4", "grounded", max_new_tokens=15)
    if "mean_iou" in breakdown:
        assert 0.0 <= breakdown["mean_iou"] <= 1.0


def test_main_dry_run_stops_before_training():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _tiny_cfg("vlm1", "v1", "none")
        cfg.out_dir, cfg.verbose, cfg.dry_run, cfg.device = tmp, False, True, "cpu"
        _, history, run_dir = train_module.main(cfg)
        assert history is None
        assert os.path.isfile(os.path.join(run_dir, "config.json"))
        assert not os.path.isfile(os.path.join(run_dir, "model.pt")), "dry_run must not train or checkpoint"


def test_main_end_to_end_writes_all_artifacts():
    """Runs the full orchestration (train -> eval -> save -> every visualize.py
    call main() makes) on the hardest recipe at tiny sizes. This alone exercises
    almost every function in visualize.py, not just the ones with dedicated tests."""
    with tempfile.TemporaryDirectory() as tmp:
        cfg = config_module.build_config(
            "grounded", out_dir=tmp, verbose=True, epochs=1, visualize_every=1,
            inspect_forward_pass=True, device="cpu",
            d_model=16, nhead=2, num_layers=1, dim_feedforward=32,
            batch_size=4, train_size=8, val_size=4, test_size=2,
        )
        _, history, run_dir = train_module.main(cfg)

        assert history is not None and history["epoch"] == [1]
        for name in ("model.pt", "history.json", "config.json", "samples.png",
                     "curves.html", "locate.png", "forward_pass_topk_logits.png"):
            assert os.path.isfile(os.path.join(run_dir, name)), f"missing artifact {name}"
        assert os.path.isfile(os.path.join(run_dir, "epoch_01", "attention.png"))


# --- visualize.py ----------------------------------------------------------


def test_get_attention_and_generate_lengths_stay_in_lockstep():
    """Regression test for the bug where attn_maps/mass_breakdowns could end up
    one entry longer than chars whenever the model emitted <eos> early."""
    cfg = _tiny_cfg("vlm4", "v2", "multitask")
    _, _, test_ds, vocab = dataset_module.get_data(cfg)
    model = build_model(cfg, vocab)
    img, _, _, task, _ = test_ds[0]

    for max_new_tokens in (1, 4, 12):  # forces both early-EOS and run-to-limit paths
        chars, attn_maps, mass_breakdowns = visualize_module.get_attention_and_generate(
            model, img.unsqueeze(0), prompt=task, max_new_tokens=max_new_tokens,
            device="cpu", model_version="vlm4",
        )
        assert len(chars) == len(attn_maps) == len(mass_breakdowns)


def test_generate_with_trace_matches_plain_generate():
    """generate_with_trace re-implements the decode loop for instrumentation --
    it must produce the exact same final answer as model.generate() on the same
    input, or the two code paths have silently diverged."""
    cfg = _tiny_cfg("vlm4", "v2", "multitask")
    _, _, test_ds, vocab = dataset_module.get_data(cfg)
    model = build_model(cfg, vocab)
    img, _, _, task, _ = test_ds[0]

    expected = model.generate(img.unsqueeze(0), prompt=task, max_new_tokens=8, device="cpu")
    traced_pred, trace = visualize_module.generate_with_trace(
        model, img.unsqueeze(0), prompt=task, max_new_tokens=8, device="cpu", model_version="vlm4"
    )
    assert traced_pred == expected
    assert len(trace) >= 1


def test_qualitative_report_shape():
    cfg = _tiny_cfg("vlm1", "v1", "none")
    _, _, test_ds, vocab = dataset_module.get_data(cfg)
    model = build_model(cfg, vocab)

    df = visualize_module.qualitative_report(model, test_ds, "cpu", n=2, task_mode="none", max_new_tokens=4)
    assert list(df.columns) == ["image", "task", "expected", "predicted", "correct"]
    assert len(df) == 2


def test_plot_embedding_clusters_covers_every_label_exactly_once():
    cfg = _tiny_cfg("vlm1", "v1", "none")
    model = build_model(cfg, VOCAB_V1)

    with tempfile.TemporaryDirectory() as tmp:
        groups = visualize_module.plot_embedding_clusters(
            model.tok_embed.weight, VOCAB_V1.chars, "test", save_path=os.path.join(tmp, "clusters.png"),
        )
    all_members = [m for members in groups.values() for m in members]
    expected_labels = [c if c != " " else "space" for c in VOCAB_V1.chars]
    assert sorted(all_members) == sorted(expected_labels)


def _run_all():
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:
            failures.append((name, e))
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()
