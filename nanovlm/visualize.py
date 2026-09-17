"""Every visualization from the original research notebook, generalized to work
off the standardized (model, dataset) interface instead of one-off notebook cells.

Functions that need to know whether a model is prompt-conditioned / Prefix-LM take
an explicit `model_version` string (e.g. "vlm4") rather than guessing from
`type(model)` -- callers (train.py) already have `cfg.model_version` on hand, and
being explicit here keeps this module simple to read.
"""

import base64
import io
import os

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA

from . import vlm as vlm_module
from .dataset import parse_box


def plot_dataset_samples(dataset, n: int = 8, save_path: str | None = None):
    """Grid of raw dataset samples with their task/answer -- the first thing to
    look at before training anything."""
    n = min(n, len(dataset))
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2.5 * rows))
    axes = np.array(axes).reshape(-1)

    for i in range(n):
        img_tensor, _, _, task, answer = dataset[i]
        assert img_tensor.dim() == 3 and img_tensor.shape[0] == 1, "expected a (1, H, W) grayscale tensor"
        axes[i].imshow(img_tensor.squeeze(0).numpy(), cmap="gray")
        title = f"task: {task}\nanswer: {answer}" if task else f"answer: {answer}"
        axes[i].set_title(title, fontsize=9)
        axes[i].axis("off")
    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_training_curves(history, run_dir: str, title: str = ""):
    """Plotly train/val loss + exact-match accuracy (overall + any task breakdown
    keys present in history, e.g. read_acc/solve_acc/locate_acc)."""
    data = history.to_dict()
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Training & Validation Loss", "Exact Match Accuracy"),
        horizontal_spacing=0.12,
    )

    fig.add_trace(
        go.Scatter(x=data["epoch"], y=data["train_loss"], mode="lines+markers",
                   name="Train Loss", line=dict(color="#EF553B")),
        row=1, col=1,
    )
    if data.get("val_loss"):
        fig.add_trace(
            go.Scatter(x=data["epoch"], y=data["val_loss"], mode="lines+markers",
                       name="Val Loss", line=dict(color="#FFA15A", dash="dash")),
            row=1, col=1,
        )

    fig.add_trace(
        go.Scatter(x=data["epoch"], y=data["val_acc"], mode="lines+markers",
                   name="Overall Val Acc", line=dict(color="#636EFA", width=3)),
        row=1, col=2,
    )
    for key, color in {"read_acc": "#00CC96", "solve_acc": "#AB63FA", "locate_acc": "#FFA15A"}.items():
        if data.get(key):
            fig.add_trace(
                go.Scatter(x=data["epoch"], y=data[key], mode="lines+markers",
                           name=key, line=dict(color=color, dash="dot")),
                row=1, col=2,
            )

    fig.update_xaxes(title_text="Epoch", dtick=1, row=1, col=1)
    fig.update_xaxes(title_text="Epoch", dtick=1, row=1, col=2)
    fig.update_yaxes(title_text="Cross Entropy Loss", row=1, col=1)
    fig.update_yaxes(title_text="Accuracy (%)", range=[0, 105], row=1, col=2)
    fig.update_layout(
        title_text=f"Training Metrics ({title})".strip(),
        template="plotly_white", height=450, width=950, showlegend=True,
    )

    fig.write_html(os.path.join(run_dir, "curves.html"))
    try:
        fig.write_image(os.path.join(run_dir, "curves.png"), scale=2)
    except Exception as e:
        print(f"static image save skipped: {e}")


def inspect_predictions(model, test_ds, device, n: int = 5, task_mode: str = "none", max_new_tokens: int = 8):
    """Prints a PASS/FAIL table of expected vs. predicted strings on held-out samples."""
    model.eval()
    n = min(n, len(test_ds))
    header = f"{'sample':<8} | {'task':<10} | {'expected':<14} | {'predicted':<14} | status"
    print("\nQualitative inspection on held-out test set:")
    print(header)
    print("-" * len(header))

    for i in range(n):
        img, _, _, task, answer = test_ds[i]
        img_input = img.unsqueeze(0).to(device)
        pred = (
            model.generate(img_input, device=device, max_new_tokens=max_new_tokens)
            if task_mode == "none"
            else model.generate(img_input, prompt=task, device=device, max_new_tokens=max_new_tokens)
        )
        status = "PASS" if pred == answer else "FAIL"
        print(f"{i + 1:<8} | {(task or '-'):<10} | {answer:<14} | {pred:<14} | {status}")


@torch.no_grad()
def generate_with_trace(model, image, prompt: str = "", max_new_tokens: int = 8, device="cpu", model_version: str = "vlm4"):
    """Autoregressively generates while recording the decoded-so-far string at every step."""
    model.eval()
    vis_tokens = model.extract_visual_tokens(image)
    num_vis = vis_tokens.shape[1]
    use_prefix = model_version in vlm_module.PREFIX_LM_MODELS

    if prompt:
        assert use_prefix, f"{model_version} is not prompt-conditioned"
        prompt_ids = [model.vocab.bos_idx] + model.vocab.encode(f"{prompt} ")
    else:
        prompt_ids = [model.vocab.bos_idx]
    curr_tokens = torch.tensor([prompt_ids], device=device)

    trace = []
    for step in range(max_new_tokens):
        seq_len = curr_tokens.shape[1]
        txt_tokens = model.tok_embed(curr_tokens) + model.txt_pos_embed[:, :seq_len, :]
        joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)

        if use_prefix:
            mask = vlm_module.build_prefix_mask(num_vis, seq_len, device)
            hidden = model.transformer(joint_seq, mask=mask, is_causal=False)
        else:
            mask = vlm_module.build_causal_mask(joint_seq.shape[1], device)
            hidden = model.transformer(joint_seq, mask=mask, is_causal=True)

        next_id = torch.argmax(model.lm_head(hidden[:, -1, :]), dim=-1, keepdim=True)
        if next_id.item() == model.vocab.eos_idx:
            trace.append(f"step {step + 1}: <eos>")
            break
        curr_tokens = torch.cat([curr_tokens, next_id], dim=1)
        emitted = model.vocab.decode(curr_tokens[0, len(prompt_ids):].tolist())
        trace.append(f"step {step + 1}: '{emitted}'")

    final_pred = model.vocab.decode(curr_tokens[0, len(prompt_ids):].tolist())
    return final_pred, trace


def _tensor_to_base64_html(img_tensor: torch.Tensor) -> str:
    arr = (img_tensor.squeeze().cpu().numpy() * 255.0).astype("uint8")
    pil_img = Image.fromarray(arr).resize((arr.shape[1] * 2, arr.shape[0] * 2), resample=Image.NEAREST)
    buff = io.BytesIO()
    pil_img.save(buff, format="PNG")
    b64 = base64.b64encode(buff.getvalue()).decode()
    return f'<img src="data:image/png;base64,{b64}" style="border:1px solid #ddd; border-radius:4px;"/>'


def qualitative_report(model, test_ds, device, n: int = 10, task_mode: str = "none", max_new_tokens: int = 8) -> pd.DataFrame:
    """DataFrame with embedded base64 image thumbnails, for viewing in a notebook."""
    model.eval()
    n = min(n, len(test_ds))
    rows = []
    for i in range(n):
        img, _, _, task, answer = test_ds[i]
        img_input = img.unsqueeze(0).to(device)
        pred = (
            model.generate(img_input, device=device, max_new_tokens=max_new_tokens)
            if task_mode == "none"
            else model.generate(img_input, prompt=task, device=device, max_new_tokens=max_new_tokens)
        )
        rows.append({
            "image": _tensor_to_base64_html(img),
            "task": task or "-",
            "expected": answer,
            "predicted": pred,
            "correct": pred == answer,
        })
    return pd.DataFrame(rows)


@torch.no_grad()
def get_attention_and_generate(model, image, prompt: str = "", max_new_tokens: int = 8, device="cpu", model_version: str = "vlm4"):
    """Generates autoregressively while capturing the final layer's attention over
    visual tokens, plus the image-vs-text attention-mass split, at every step.

    Only meaningful for Prefix-LM models (vlm3+): correctly reconstructs the last
    encoder layer's forward pass for both pre-norm (norm_first=True) and post-norm
    layers so the intercepted logits actually match what generate() would produce.
    """
    assert model_version in vlm_module.PREFIX_LM_MODELS, (
        f"attention visualization needs a Prefix-LM model (vlm3+), got {model_version!r}"
    )
    model.eval()
    vis_tokens = model.extract_visual_tokens(image)
    num_vis = vis_tokens.shape[1]

    prompt_ids = [model.vocab.bos_idx] + (model.vocab.encode(f"{prompt} ") if prompt else [])
    curr_tokens = torch.tensor([prompt_ids], device=device)

    last_layer = model.transformer.layers[-1]
    chars, attn_maps, mass_breakdowns = [], [], []

    for _ in range(max_new_tokens):
        seq_len = curr_tokens.shape[1]
        txt_tokens = model.tok_embed(curr_tokens) + model.txt_pos_embed[:, :seq_len, :]
        joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)
        mask = vlm_module.build_prefix_mask(num_vis, seq_len, device)

        x = joint_seq
        for layer in model.transformer.layers[:-1]:
            x = layer(x, src_mask=mask, is_causal=False)

        norm_first = last_layer.norm_first
        qkv_input = last_layer.norm1(x) if norm_first else x
        attn_out, attn_weights = last_layer.self_attn(
            qkv_input, qkv_input, qkv_input, attn_mask=mask, need_weights=True, average_attn_weights=True
        )
        if norm_first:
            x = x + attn_out
            x = x + last_layer._ff_block(last_layer.norm2(x))
        else:
            x = last_layer.norm1(x + attn_out)
            x = last_layer.norm2(x + last_layer._ff_block(x))
        if getattr(model.transformer, "norm", None) is not None:
            x = model.transformer.norm(x)

        next_id = torch.argmax(model.lm_head(x[:, -1, :]), dim=-1, keepdim=True)
        if next_id.item() == model.vocab.eos_idx:
            break

        curr_query_attn = attn_weights[0, -1, :]
        vis_mass = curr_query_attn[:num_vis].sum().item()
        txt_mass = curr_query_attn[num_vis:].sum().item()
        mass_breakdowns.append((vis_mass, txt_mass))
        attn_maps.append(curr_query_attn[:num_vis].cpu().numpy())
        chars.append(model.vocab.idx2char[next_id.item()])
        curr_tokens = torch.cat([curr_tokens, next_id], dim=1)

    return chars, attn_maps, mass_breakdowns


def plot_token_attention_heatmaps(model, image, chars, attn_maps, mass_breakdowns, prompt: str = "", save_path: str | None = None):
    """Per-generated-character spatial attention over visual tokens + image/text mass split."""
    assert len(chars) == len(attn_maps) == len(mass_breakdowns)
    grid_h, grid_w = model.img_h // 8, model.img_w // 8

    n_steps = max(len(chars), 1)
    fig, axes = plt.subplots(2, n_steps + 1, figsize=(3 * (n_steps + 1), 6))

    axes[0, 0].imshow(image.squeeze().cpu().numpy(), cmap="gray")
    axes[0, 0].set_title(f"input\nprompt: {prompt}", fontsize=9)
    axes[0, 0].axis("off")
    axes[1, 0].axis("off")

    for i, (ch, attn, (vis_mass, txt_mass)) in enumerate(zip(chars, attn_maps, mass_breakdowns)):
        assert attn.size == grid_h * grid_w, f"attention slice size {attn.size} != grid {grid_h}x{grid_w}"
        axes[0, i + 1].imshow(attn.reshape(grid_h, grid_w), cmap="viridis")
        axes[0, i + 1].set_title(f"'{ch}'\nimg {vis_mass * 100:.0f}% / txt {txt_mass * 100:.0f}%", fontsize=8)
        axes[0, i + 1].axis("off")
        axes[1, i + 1].bar(["image", "text"], [vis_mass, txt_mass], color=["#2b5c8f", "#d95f02"])
        axes[1, i + 1].set_ylim(0, 1)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_token_attention_heatmaps_for_sample(model, image, prompt, device, model_version, max_new_tokens=8, save_path=None):
    """Convenience wrapper combining get_attention_and_generate + plot_token_attention_heatmaps
    for a single (unbatched) sample image."""
    chars, attn_maps, mass_breakdowns = get_attention_and_generate(
        model, image.unsqueeze(0).to(device), prompt=prompt, max_new_tokens=max_new_tokens,
        device=device, model_version=model_version,
    )
    plot_token_attention_heatmaps(model, image, chars, attn_maps, mass_breakdowns, prompt=prompt, save_path=save_path)


def plot_locate_predictions(model, test_ds, device, n: int = 5, max_new_tokens: int = 15, save_path: str | None = None):
    """Overlays predicted LOCATE: bounding boxes on the source images."""
    model.eval()
    n = min(n, len(test_ds))
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.5))
    axes = np.atleast_1d(axes)

    for i in range(n):
        img_tensor, _, _, task, answer = test_ds[i]
        img_input = img_tensor.unsqueeze(0).to(device)
        query_prompt = task if task.startswith("LOCATE:") else f"LOCATE: {answer[0]}"

        pred_str = model.generate(img_input, prompt=query_prompt, max_new_tokens=max_new_tokens, device=device)
        pred_box = parse_box(pred_str)

        axes[i].imshow(img_tensor.squeeze().cpu().numpy(), cmap="gray")
        if pred_box:
            x1, y1, x2, y2 = pred_box
            rect = patches.Rectangle(
                (x1, y1), max(1, x2 - x1), max(1, y2 - y1),
                linewidth=2, edgecolor="#00FF00", facecolor="none",
            )
            axes[i].add_patch(rect)
        axes[i].set_title(f"{query_prompt}\n-> {pred_str}", fontsize=8, fontweight="bold")
        axes[i].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_token_embeddings(model, save_path: str | None = None):
    """PCA scatter + cosine-similarity heatmap of the raw text token embedding table."""
    weights = model.tok_embed.weight.detach().cpu()
    weights_norm = F.normalize(weights, p=2, dim=1)
    chars = model.vocab.chars

    embeds_2d = PCA(n_components=2).fit_transform(weights.numpy())
    cos_sim = torch.mm(weights_norm, weights_norm.t()).numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    ax1.scatter(embeds_2d[:, 0], embeds_2d[:, 1], color="#2b5c8f", s=80, alpha=0.7)
    for i, char in enumerate(chars):
        label = char if char not in (" ",) else "space"
        ax1.annotate(label, (embeds_2d[i, 0], embeds_2d[i, 1]), fontsize=9, xytext=(4, 4), textcoords="offset points")
    ax1.set_title("Text Token Embeddings (2D PCA)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)

    labels = [c if c != " " else "sp" for c in chars]
    im = ax2.imshow(cos_sim, cmap="coolwarm", vmin=-1, vmax=1)
    ax2.set_xticks(range(len(chars)))
    ax2.set_yticks(range(len(chars)))
    ax2.set_xticklabels(labels, fontsize=7, rotation=90)
    ax2.set_yticklabels(labels, fontsize=7)
    ax2.set_title("Token Cosine Similarity", fontweight="bold")
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_visual_glyph_embeddings(model, device, save_path: str | None = None):
    """Probes the vision stem with synthetic single-glyph images and PCA-projects the
    mean-pooled visual tokens -- do visually similar glyphs end up nearby?"""
    glyphs = [str(i) for i in range(10)] + ["+", "-", "="]
    font = ImageFont.load_default()
    vis_vectors = []

    model.eval()
    with torch.no_grad():
        for ch in glyphs:
            img = Image.new("L", (model.img_w, model.img_h), color=0)
            draw = ImageDraw.Draw(img)
            draw.text((model.img_w // 2 - 6, model.img_h // 2 - 6), ch, fill=255, font=font)
            t = (torch.tensor(list(img.getdata()), dtype=torch.float32) / 255.0).view(1, 1, model.img_h, model.img_w)
            tokens = model.extract_visual_tokens(t.to(device)).squeeze(0)
            vis_vectors.append(tokens.mean(dim=0).cpu().numpy())

    vis_2d = PCA(n_components=2).fit_transform(np.array(vis_vectors))

    plt.figure(figsize=(7, 5))
    plt.scatter(vis_2d[:, 0], vis_2d[:, 1], color="#d95f02", s=90)
    for i, ch in enumerate(glyphs):
        plt.annotate(ch, (vis_2d[i, 0], vis_2d[i, 1]), fontsize=12, fontweight="bold", xytext=(5, 5), textcoords="offset points")
    plt.title("Visual Glyph Embeddings (mean-pooled vision-stem output)", fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def plot_layer_embedding_comparison(model, device, save_path: str | None = None):
    """Compares raw token-embedding similarity (layer 0) against fully-contextualized
    single-token similarity (final layer) -- shows how depth reorganizes the vocab."""
    chars = model.vocab.chars
    w_l0 = model.tok_embed.weight.detach().cpu()
    sim_l0 = torch.mm(F.normalize(w_l0, p=2, dim=-1), F.normalize(w_l0, p=2, dim=-1).t()).numpy()

    model.eval()
    final_vectors = []
    with torch.no_grad():
        for i in range(len(chars)):
            tok_id = torch.tensor([[i]], device=device)
            x = model.tok_embed(tok_id) + model.txt_pos_embed[:, :1, :]
            for layer in model.transformer.layers:
                x = layer(x)
            if getattr(model.transformer, "norm", None) is not None:
                x = model.transformer.norm(x)
            final_vectors.append(x.squeeze(0).squeeze(0).cpu())

    w_lf = torch.stack(final_vectors, dim=0)
    sim_lf = torch.mm(F.normalize(w_lf, p=2, dim=-1), F.normalize(w_lf, p=2, dim=-1).t()).numpy()

    labels = [c if c != " " else "sp" for c in chars]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    for ax, sim, title in [
        (ax1, sim_l0, "Layer 0: Input Lookup Table"),
        (ax2, sim_lf, f"Layer {len(model.transformer.layers)}: Final Hidden State"),
    ]:
        im = ax.imshow(sim, cmap="viridis", vmin=-0.3, vmax=1.0)
        ax.set_xticks(range(len(chars)))
        ax.set_yticks(range(len(chars)))
        ax.set_xticklabels(labels, fontsize=7, rotation=90)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(title, fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=[ax1, ax2], fraction=0.025, pad=0.04)
    plt.suptitle("How Transformer Depth Self-Organizes the Token Space", fontsize=13, y=0.98)
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


def plot_embedding_clusters(weight_matrix, labels: list[str], title: str, save_path: str | None = None, n_clusters: int = 4) -> dict:
    """Hierarchically clusters rows of `weight_matrix` (e.g. tok_embed OR lm_head
    weights -- same function, different matrix) by cosine distance, plots a
    dendrogram-reordered heatmap, and returns the discrete cluster groupings."""
    w = weight_matrix.detach().cpu() if torch.is_tensor(weight_matrix) else torch.tensor(weight_matrix)
    w_norm = F.normalize(w, p=2, dim=-1)
    sim_matrix = torch.mm(w_norm, w_norm.t()).numpy()

    dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)
    np.fill_diagonal(dist_matrix, 0.0)
    linkage_matrix = linkage(squareform(dist_matrix), method="average")

    order = dendrogram(linkage_matrix, no_plot=True)["leaves"]
    reordered_sim = sim_matrix[np.ix_(order, order)]
    display_labels = [labels[i] if labels[i] != " " else "sp" for i in order]

    plt.figure(figsize=(9, 7.5))
    sns.heatmap(
        reordered_sim, xticklabels=display_labels, yticklabels=display_labels,
        cmap="magma", vmin=-0.2, vmax=1.0, square=True, cbar_kws={"label": "Cosine Similarity"},
    )
    plt.title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

    cluster_ids = fcluster(linkage_matrix, t=n_clusters, criterion="maxclust")
    groups: dict = {}
    for label, c_id in zip(labels, cluster_ids):
        groups.setdefault(int(c_id), []).append(label if label != " " else "space")
    return groups


def inspect_forward_pass(model, image, dec_input_ids, device, prompt: str = "", model_version: str = "vlm4", save_dir: str | None = None):
    """Walks one forward pass end-to-end and visualizes each stage:
    1. the input image,
    2. per-visual-token activation norms out of the vision stem,
    3. the actual attention mask used for this sequence length,
    4. hidden-state norm per transformer layer (information flow / NaN guard),
    5. the top-k next-token probabilities at the final position.
    """
    assert image.dim() == 3, "expected a single (1, H, W) image, not a batch"
    model.eval()
    image_input = image.unsqueeze(0).to(device)
    use_prefix = model_version in vlm_module.PREFIX_LM_MODELS

    print(f"input image: shape={tuple(image.shape)}")

    with torch.no_grad():
        vis_tokens = model.extract_visual_tokens(image_input)
    print(f"visual tokens: shape={tuple(vis_tokens.shape)} "
          f"({vis_tokens.shape[1]} tokens of dim {vis_tokens.shape[2]})")

    token_norms = vis_tokens.squeeze(0).norm(dim=-1).cpu().numpy()
    plt.figure(figsize=(8, 3))
    plt.bar(range(len(token_norms)), token_norms, color="#2b5c8f")
    plt.xlabel("visual token index")
    plt.ylabel("activation norm")
    plt.title("Per-visual-token activation norm (what the vision stem reacted to)")
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "forward_pass_visual_token_norms.png"), dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

    if prompt:
        assert use_prefix, f"{model_version} is not prompt-conditioned"
        prompt_ids = [model.vocab.bos_idx] + model.vocab.encode(f"{prompt} ")
    else:
        prompt_ids = [model.vocab.bos_idx]
    curr_tokens = torch.tensor([prompt_ids], device=device)
    seq_len = curr_tokens.shape[1]
    num_vis = vis_tokens.shape[1]

    if use_prefix:
        mask = vlm_module.build_prefix_mask(num_vis, seq_len, device)
        mask_display = mask.float().cpu().numpy()
        mask_title = "Prefix-LM attention mask (bright = masked / disallowed)"
    else:
        mask = vlm_module.build_causal_mask(num_vis + seq_len, device)
        mask_display = (mask != 0).float().cpu().numpy()
        mask_title = "Causal attention mask (bright = masked / disallowed)"

    plt.figure(figsize=(5, 5))
    plt.imshow(mask_display, cmap="gray")
    plt.title(mask_title, fontsize=10)
    plt.xlabel("key position")
    plt.ylabel("query position")
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "forward_pass_attention_mask.png"), dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

    with torch.no_grad():
        txt_tokens = model.tok_embed(curr_tokens) + model.txt_pos_embed[:, :seq_len, :]
        x = torch.cat([vis_tokens, txt_tokens], dim=1)
        layer_norms = []
        for layer in model.transformer.layers:
            x = layer(x, src_mask=mask, is_causal=not use_prefix)
            assert torch.isfinite(x).all(), "hidden state became non-finite mid-forward-pass"
            layer_norms.append(x.norm(dim=-1).mean().item())

        if getattr(model.transformer, "norm", None) is not None:
            x = model.transformer.norm(x)
        logits = model.lm_head(x[:, -1, :])

    plt.figure(figsize=(6, 3))
    plt.plot(range(1, len(layer_norms) + 1), layer_norms, marker="o")
    plt.xlabel("transformer layer")
    plt.ylabel("mean hidden-state norm")
    plt.title("Information flow: hidden-state norm by layer")
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "forward_pass_layer_norms.png"), dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()
    topk = torch.topk(probs, k=min(8, probs.numel()))
    top_chars = [model.vocab.idx2char[i.item()] for i in topk.indices]

    plt.figure(figsize=(7, 3))
    plt.bar(top_chars, topk.values.numpy(), color="#d95f02")
    plt.ylabel("probability")
    plt.title("Top-k next-token predictions at the final position")
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, "forward_pass_topk_logits.png"), dpi=120, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

    print(f"top prediction: '{top_chars[0]}' (p={topk.values[0].item():.3f})")
