"""CLI entry point: `nanovlm-train --recipe <name> [overrides]` (or `python -m nanovlm.train`).

Runs a one-batch smoke test before training (so a bad config fails in
milliseconds instead of after burning a full epoch), then trains with per-batch
and per-sample-generation latency reported alongside loss/accuracy every epoch.
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn

from . import config as config_module
from . import dataset as dataset_module
from . import utils
from . import vlm as vlm_module
from . import visualize
from .dataset import IGNORE_INDEX, compute_iou, parse_box


def smoke_test(model, train_loader, criterion, device, verbose: bool = True) -> float:
    """One real forward+backward pass; asserts the loss is finite.

    Catches config mistakes (sequence length exceeding max_txt_len, vocab
    mismatches, NaN-producing initializations) before spending time on a full
    training run -- this is also what `--dry-run` uses to let you "try out" a
    recipe without committing to a full train loop.
    """
    imgs, dec_in, dec_tgt, _, _ = next(iter(train_loader))
    imgs, dec_in, dec_tgt = imgs.to(device), dec_in.to(device), dec_tgt.to(device)

    logits = model(imgs, dec_in)
    loss = criterion(logits.view(-1, logits.size(-1)), dec_tgt.view(-1))
    loss.backward()
    model.zero_grad(set_to_none=True)

    assert torch.isfinite(loss), f"smoke test failed: loss is {loss.item()}"
    utils.log(f"smoke test passed | loss={loss.item():.4f} | logits shape={tuple(logits.shape)}", verbose)
    return loss.item()


def train_one_epoch(model, train_loader, optimizer, criterion, device) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    batch_latencies_ms = []

    for imgs, dec_in, dec_tgt, _, _ in train_loader:
        imgs, dec_in, dec_tgt = imgs.to(device), dec_in.to(device), dec_tgt.to(device)
        with utils.Timer() as t:
            optimizer.zero_grad()
            logits = model(imgs, dec_in)
            loss = criterion(logits.view(-1, logits.size(-1)), dec_tgt.view(-1))
            loss.backward()
            optimizer.step()
        batch_latencies_ms.append(t.elapsed_ms)
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    avg_batch_latency_ms = sum(batch_latencies_ms) / len(batch_latencies_ms)
    return avg_loss, avg_batch_latency_ms


@torch.no_grad()
def evaluate(model, val_loader, criterion, device, task_mode: str, max_new_tokens: int):
    """One evaluate() for every recipe: val loss + exact-match accuracy, plus
    task-specific breakdowns (READ:/SOLVE:/LOCATE:) and per-sample generation
    latency -- replaces the notebook's three near-duplicate evaluate_* functions.
    """
    model.eval()
    total_loss = 0.0
    total, correct = 0, 0
    task_counts: dict[str, list[int]] = {}
    loc_iou_sum = 0.0
    gen_latencies_ms = []

    for imgs, dec_in, dec_tgt, tasks, answers in val_loader:
        imgs, dec_in, dec_tgt = imgs.to(device), dec_in.to(device), dec_tgt.to(device)

        logits = model(imgs, dec_in)
        loss = criterion(logits.view(-1, logits.size(-1)), dec_tgt.view(-1))
        total_loss += loss.item() * imgs.size(0)

        for j in range(imgs.size(0)):
            task = tasks[j]
            target_str = answers[j]

            with utils.Timer() as t:
                if task_mode == "none":
                    pred = model.generate(imgs[j : j + 1], device=device, max_new_tokens=max_new_tokens)
                else:
                    pred = model.generate(imgs[j : j + 1], prompt=task, device=device, max_new_tokens=max_new_tokens)
            gen_latencies_ms.append(t.elapsed_ms)

            is_correct = pred == target_str
            total += 1
            correct += int(is_correct)

            if task_mode != "none":
                task_key = task.split(":")[0] + ":"  # collapses "LOCATE: 7" -> "LOCATE:"
                bucket = task_counts.setdefault(task_key, [0, 0])
                bucket[0] += 1
                bucket[1] += int(is_correct)

                if task_key == "LOCATE:":
                    pred_box, gt_box = parse_box(pred), parse_box(target_str)
                    if pred_box and gt_box:
                        loc_iou_sum += compute_iou(pred_box, gt_box)

    val_loss = total_loss / total
    val_acc = 100.0 * correct / total
    avg_gen_latency_ms = sum(gen_latencies_ms) / len(gen_latencies_ms)

    breakdown = {
        f"{key.rstrip(':').lower()}_acc": 100.0 * task_correct / task_total
        for key, (task_total, task_correct) in task_counts.items()
    }
    if "LOCATE:" in task_counts:
        loc_total = task_counts["LOCATE:"][0]
        breakdown["mean_iou"] = loc_iou_sum / loc_total if loc_total else 0.0

    return val_loss, val_acc, breakdown, avg_gen_latency_ms


def main(cfg: config_module.Config):
    # Without this, print() output is block-buffered whenever stdout isn't a
    # terminal (piped to a file, `tee`, etc.) -- training can look completely
    # frozen for minutes even though it's progressing normally. Guarded because
    # test runners (pytest) may swap in a stdout replacement without this method.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    utils.set_seed(cfg.seed)
    device = utils.get_device(cfg.device)
    utils.log(
        f"recipe={cfg.recipe} | model={cfg.model_version} | dataset={cfg.dataset_version} | device={device}",
        cfg.verbose,
    )

    train_loader, val_loader, test_ds, vocab = dataset_module.get_data(cfg)
    model = vlm_module.build_model(cfg, vocab).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    utils.log(
        f"vocab_size={len(vocab)} | params={num_params:,} | "
        f"arch: d_model={cfg.d_model} nhead={cfg.nhead} num_layers={cfg.num_layers} dim_feedforward={cfg.dim_feedforward}",
        cfg.verbose,
    )
    utils.log(
        f"data: train={len(train_loader.dataset):,} val={len(val_loader.dataset):,} test={len(test_ds):,} "
        f"| batch_size={cfg.batch_size} | epochs={cfg.epochs}",
        cfg.verbose,
    )

    run_dir = utils.make_run_dir(cfg.out_dir, cfg.recipe, cfg.to_dict())
    utils.log(f"run_dir={run_dir}", cfg.verbose)

    if cfg.verbose:
        visualize.plot_dataset_samples(test_ds, n=min(8, len(test_ds)), save_path=os.path.join(run_dir, "samples.png"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    smoke_test(model, train_loader, criterion, device, verbose=cfg.verbose)
    if cfg.dry_run:
        utils.log("--dry-run: stopping after smoke test (no training performed).", cfg.verbose)
        return model, None, run_dir

    history = utils.History()
    start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        train_loss, batch_latency_ms = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, breakdown, gen_latency_ms = evaluate(
            model, val_loader, criterion, device, cfg.task_mode, cfg.max_new_tokens
        )

        history.append(
            epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_acc=val_acc,
            batch_latency_ms=batch_latency_ms, gen_latency_ms=gen_latency_ms, **breakdown,
        )

        if cfg.verbose and epoch % cfg.log_every == 0:
            extra = " | ".join(f"{k} {v:.1f}" for k, v in breakdown.items())
            print(
                f"epoch {epoch:02d}/{cfg.epochs:02d} | train_loss {train_loss:.4f} | "
                f"val_loss {val_loss:.4f} | val_acc {val_acc:.1f}% | "
                f"batch {batch_latency_ms:.1f}ms | gen {gen_latency_ms:.1f}ms/sample"
                + (f" | {extra}" if extra else "")
            )
            # A live qualitative example, not just numbers -- this is what actually
            # shows a reader that the model is (or isn't) learning the task, and it's
            # the same held-out sample every epoch so it's a fair before/after.
            sample_img, _, _, sample_task, sample_answer = test_ds[0]
            sample_pred = model.generate(
                sample_img.unsqueeze(0).to(device), prompt=(sample_task or ""),
                device=device, max_new_tokens=cfg.max_new_tokens,
            )
            print(f"  sample: '{sample_task or ''}' -> '{sample_pred}' (expected '{sample_answer}')")

        if cfg.visualize_every and epoch % cfg.visualize_every == 0 and cfg.model_version in vlm_module.PREFIX_LM_MODELS:
            epoch_dir = os.path.join(run_dir, f"epoch_{epoch:02d}")
            os.makedirs(epoch_dir, exist_ok=True)
            sample_img, _, _, sample_task, _ = test_ds[0]
            visualize.plot_token_attention_heatmaps_for_sample(
                model, sample_img, sample_task or "", device, cfg.model_version,
                max_new_tokens=cfg.max_new_tokens, save_path=os.path.join(epoch_dir, "attention.png"),
            )

    total_time_s = time.perf_counter() - start
    utils.save_checkpoint(model, os.path.join(run_dir, "model.pt"))
    history.save(os.path.join(run_dir, "history.json"))
    utils.log(f"training done in {total_time_s:.1f}s", cfg.verbose)

    visualize.plot_training_curves(history, run_dir, title=cfg.recipe)
    visualize.inspect_predictions(model, test_ds, device, n=min(5, len(test_ds)), task_mode=cfg.task_mode, max_new_tokens=cfg.max_new_tokens)

    if cfg.task_mode == "grounded":
        visualize.plot_locate_predictions(
            model, test_ds, device, n=min(5, len(test_ds)), max_new_tokens=cfg.max_new_tokens,
            save_path=os.path.join(run_dir, "locate.png"),
        )

    if cfg.inspect_forward_pass:
        sample_img, sample_dec_in, _, sample_task, _ = test_ds[0]
        visualize.inspect_forward_pass(
            model, sample_img, sample_dec_in, device, prompt=sample_task or "",
            model_version=cfg.model_version, save_dir=run_dir,
        )

    return model, history, run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a NanoVLM recipe.")
    parser.add_argument("--recipe", default="baseline", choices=list(config_module.RECIPES))
    parser.add_argument("--list-recipes", action="store_true", help="print all recipes and exit")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--d-model", type=int, dest="d_model")
    parser.add_argument("--num-layers", type=int, dest="num_layers")
    parser.add_argument("--nhead", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-size", type=int, dest="train_size")
    parser.add_argument("--val-size", type=int, dest="val_size")
    parser.add_argument("--test-size", type=int, dest="test_size")
    parser.add_argument("--visualize-every", type=int, dest="visualize_every")
    parser.add_argument("--inspect-forward-pass", action="store_true", dest="inspect_forward_pass", default=None)
    parser.add_argument("--dry-run", action="store_true", dest="dry_run", default=None)
    parser.add_argument("--verbose", dest="verbose", action="store_true", default=None)
    parser.add_argument("--quiet", dest="verbose", action="store_false")
    return parser.parse_args()


def main_cli():
    args = parse_args()
    if args.list_recipes:
        print(config_module.list_recipes())
        return

    overrides = {
        k: v for k, v in vars(args).items()
        if k not in ("recipe", "list_recipes") and v is not None
    }
    cfg = config_module.build_config(args.recipe, **overrides)
    main(cfg)


if __name__ == "__main__":
    main_cli()
