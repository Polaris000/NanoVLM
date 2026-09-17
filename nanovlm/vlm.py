"""Five VLM architectures, in the same order the blog series introduced them.

Each class is small and self-contained on purpose -- the point is to be able to
diff vlm2 against vlm1 and see exactly what changed (conv stem instead of a flat
linear patch projection), then diff vlm3 against vlm2 (token compression + a
Prefix-LM attention mask), etc. Shared pieces (attention-mask builders, the
pixel-unshuffle compression block) are factored out once so the diffs stay
readable instead of hiding real changes inside copy-pasted boilerplate.

Every model shares one interface so callers don't need to branch on version:
    extract_visual_tokens(images)              -> [B, num_vis, d_model]
    forward(images, dec_input_ids)             -> logits [B, seq_len, vocab_size]
    generate(image, prompt="", max_new_tokens=N, device=...) -> decoded string
vlm1/vlm2/vlm3 were never prompt-conditioned, so their generate() asserts
prompt == "" instead of silently ignoring it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_causal_mask(total_len: int, device) -> torch.Tensor:
    """Float mask (0 / -inf) for standard strictly-causal self-attention."""
    return nn.Transformer.generate_square_subsequent_mask(total_len).to(device)


def build_prefix_mask(num_vis: int, num_txt: int, device) -> torch.Tensor:
    """Boolean Prefix-LM mask: vision attends bidirectionally, text attends causally.

    True = masked (disallowed). Vision tokens may not look at text (they're computed
    once, independent of decoding position); text tokens may attend to all vision
    tokens plus past text tokens only.
    """
    total_len = num_vis + num_txt
    mask = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)
    mask[:num_vis, num_vis:] = True
    mask[num_vis:, num_vis:] = torch.triu(
        torch.ones((num_txt, num_txt), dtype=torch.bool, device=device), diagonal=1
    )
    return mask


class PixelUnshuffleCompression(nn.Module):
    """Groups 2x2 adjacent spatial features (space-to-depth) then projects with an MLP.

    Used by vlm3/vlm4 to cut visual token count 4x (128 -> 32) before the transformer,
    which is the actual lever real VLMs pull to keep image tokens cheap.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp_adapter = nn.Sequential(
            nn.Linear(in_dim * 4, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, D = x.shape
        assert H % 2 == 0 and W % 2 == 0, "PixelUnshuffleCompression needs even spatial dims"
        x = x.view(B, H // 2, 2, W // 2, 2, D)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H // 2, W // 2, 4 * D)
        return self.mlp_adapter(x.view(B, -1, 4 * D))


class PixelUnshuffleStemV2(nn.Module):
    """vlm5's vision stem: adds GroupNorm and uses nn.PixelUnshuffle directly instead
    of PixelUnshuffleCompression's manual reshape -- a real modernization, not just a
    rewrite of the same thing."""

    def __init__(self, in_channels: int = 1, d_model: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.gn1 = nn.GroupNorm(4, 32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.gn2 = nn.GroupNorm(8, 64)
        self.pixel_unshuffle = nn.PixelUnshuffle(downscale_factor=2)
        self.proj = nn.Linear(64 * 4, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.gn1(self.conv1(x)))
        x = F.gelu(self.gn2(self.conv2(x)))
        x = self.pixel_unshuffle(x)
        b, c, h, w = x.shape
        x = x.view(b, c, h * w).permute(0, 2, 1)
        return self.proj(x)


class MinimalVLM(nn.Module):
    """vlm1: flat linear patch projection, joint causal self-attention over
    [vision tokens | text tokens]. No task prompt -- one fixed behavior per image."""

    def __init__(
        self,
        vocab,
        img_h: int = 32,
        img_w: int = 64,
        img_channels: int = 1,
        patch_size: int = 8,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        max_txt_len: int = 32,
    ):
        super().__init__()
        assert img_h % patch_size == 0 and img_w % patch_size == 0
        self.vocab = vocab
        self.img_h, self.img_w, self.img_channels = img_h, img_w, img_channels
        self.patch_size = patch_size
        self.max_txt_len = max_txt_len

        patch_dim = img_channels * patch_size * patch_size
        num_patches = (img_h // patch_size) * (img_w // patch_size)

        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.vis_pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)

        self.tok_embed = nn.Embedding(len(vocab), d_model, padding_idx=vocab.pad_idx)
        self.txt_pos_embed = nn.Parameter(torch.randn(1, max_txt_len, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.lm_head = nn.Linear(d_model, len(vocab), bias=False)

    def extract_visual_tokens(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        assert (C, H, W) == (self.img_channels, self.img_h, self.img_w), (
            f"expected {(self.img_channels, self.img_h, self.img_w)} images, got {(C, H, W)}"
        )
        p = self.patch_size
        patches = images.unfold(2, p, p).unfold(3, p, p).contiguous().view(B, -1, C * p * p)
        return self.patch_proj(patches) + self.vis_pos_embed

    def forward(self, images: torch.Tensor, dec_input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = dec_input_ids.shape[1]
        assert seq_len <= self.max_txt_len, f"seq_len {seq_len} > max_txt_len {self.max_txt_len}"
        assert dec_input_ids.max().item() < len(self.vocab), "token id out of vocab range"

        vis_tokens = self.extract_visual_tokens(images)
        txt_tokens = self.tok_embed(dec_input_ids) + self.txt_pos_embed[:, :seq_len, :]
        joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)

        causal_mask = build_causal_mask(joint_seq.shape[1], images.device)
        hidden = self.transformer(joint_seq, mask=causal_mask, is_causal=True)
        return self.lm_head(hidden[:, vis_tokens.shape[1]:, :])

    @torch.no_grad()
    def generate(self, image: torch.Tensor, prompt: str = "", max_new_tokens: int = 4, device="cpu") -> str:
        assert prompt == "", "MinimalVLM (vlm1) is not prompt-conditioned; call generate(image) with no prompt"
        self.eval()
        vis_tokens = self.extract_visual_tokens(image)
        curr_tokens = torch.tensor([[self.vocab.bos_idx]], device=device)

        for _ in range(max_new_tokens):
            seq_len = curr_tokens.shape[1]
            txt_tokens = self.tok_embed(curr_tokens) + self.txt_pos_embed[:, :seq_len, :]
            joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)
            mask = build_causal_mask(joint_seq.shape[1], device)
            hidden = self.transformer(joint_seq, mask=mask, is_causal=True)
            next_id = torch.argmax(self.lm_head(hidden[:, -1, :]), dim=-1, keepdim=True)
            if next_id.item() == self.vocab.eos_idx:
                break
            curr_tokens = torch.cat([curr_tokens, next_id], dim=1)

        return self.vocab.decode(curr_tokens[0, 1:].tolist())


class ConvStemVLM(nn.Module):
    """vlm2: replaces the flat linear patch projection with a 2-layer conv stem,
    giving the model 2D spatial inductive bias before causal self-attention."""

    def __init__(
        self,
        vocab,
        img_h: int = 32,
        img_w: int = 64,
        img_channels: int = 1,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        max_txt_len: int = 32,
    ):
        super().__init__()
        self.vocab = vocab
        self.img_h, self.img_w, self.img_channels = img_h, img_w, img_channels
        self.max_txt_len = max_txt_len

        self.vision_stem = nn.Sequential(
            nn.Conv2d(img_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, d_model, kernel_size=3, stride=2, padding=1),
        )
        num_patches = (img_h // 4) * (img_w // 4)
        self.vis_pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model) * 0.02)

        self.tok_embed = nn.Embedding(len(vocab), d_model, padding_idx=vocab.pad_idx)
        self.txt_pos_embed = nn.Parameter(torch.randn(1, max_txt_len, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.lm_head = nn.Linear(d_model, len(vocab), bias=False)

    def extract_visual_tokens(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        assert (C, H, W) == (self.img_channels, self.img_h, self.img_w), (
            f"expected {(self.img_channels, self.img_h, self.img_w)} images, got {(C, H, W)}"
        )
        feat = self.vision_stem(images)
        _, _, Hf, Wf = feat.shape
        vis_tokens = feat.flatten(2).transpose(1, 2)
        return vis_tokens + self.vis_pos_embed[:, : Hf * Wf, :]

    def forward(self, images: torch.Tensor, dec_input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = dec_input_ids.shape[1]
        assert seq_len <= self.max_txt_len, f"seq_len {seq_len} > max_txt_len {self.max_txt_len}"
        assert dec_input_ids.max().item() < len(self.vocab), "token id out of vocab range"

        vis_tokens = self.extract_visual_tokens(images)
        txt_tokens = self.tok_embed(dec_input_ids) + self.txt_pos_embed[:, :seq_len, :]
        joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)

        causal_mask = build_causal_mask(joint_seq.shape[1], images.device)
        hidden = self.transformer(joint_seq, mask=causal_mask, is_causal=True)
        return self.lm_head(hidden[:, vis_tokens.shape[1]:, :])

    @torch.no_grad()
    def generate(self, image: torch.Tensor, prompt: str = "", max_new_tokens: int = 4, device="cpu") -> str:
        assert prompt == "", "ConvStemVLM (vlm2) is not prompt-conditioned; call generate(image) with no prompt"
        self.eval()
        vis_tokens = self.extract_visual_tokens(image)
        curr_tokens = torch.tensor([[self.vocab.bos_idx]], device=device)

        for _ in range(max_new_tokens):
            seq_len = curr_tokens.shape[1]
            txt_tokens = self.tok_embed(curr_tokens) + self.txt_pos_embed[:, :seq_len, :]
            joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)
            mask = build_causal_mask(joint_seq.shape[1], device)
            hidden = self.transformer(joint_seq, mask=mask, is_causal=True)
            next_id = torch.argmax(self.lm_head(hidden[:, -1, :]), dim=-1, keepdim=True)
            if next_id.item() == self.vocab.eos_idx:
                break
            curr_tokens = torch.cat([curr_tokens, next_id], dim=1)

        return self.vocab.decode(curr_tokens[0, 1:].tolist())


class ModernizedVLM(nn.Module):
    """vlm3: adds pixel-unshuffle token compression (128 -> 32 visual tokens) and
    switches to Prefix-LM attention (vision sees itself bidirectionally, text is
    causal). Still not prompt-conditioned -- that comes in vlm4."""

    def __init__(
        self,
        vocab,
        img_h: int = 32,
        img_w: int = 64,
        img_channels: int = 1,
        stem_dim: int = 64,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        max_txt_len: int = 32,
    ):
        super().__init__()
        self.vocab = vocab
        self.img_h, self.img_w, self.img_channels = img_h, img_w, img_channels
        self.max_txt_len = max_txt_len

        self.vision_stem = nn.Sequential(
            nn.Conv2d(img_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, stem_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.compressor = PixelUnshuffleCompression(in_dim=stem_dim, out_dim=d_model)
        self.num_vis_tokens = (img_h // 8) * (img_w // 8)
        self.vis_pos_embed = nn.Parameter(torch.randn(1, self.num_vis_tokens, d_model) * 0.02)

        self.tok_embed = nn.Embedding(len(vocab), d_model, padding_idx=vocab.pad_idx)
        self.txt_pos_embed = nn.Parameter(torch.randn(1, max_txt_len, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.lm_head = nn.Linear(d_model, len(vocab), bias=False)

    def extract_visual_tokens(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        assert (C, H, W) == (self.img_channels, self.img_h, self.img_w), (
            f"expected {(self.img_channels, self.img_h, self.img_w)} images, got {(C, H, W)}"
        )
        feat = self.vision_stem(images).permute(0, 2, 3, 1)
        return self.compressor(feat) + self.vis_pos_embed

    def forward(self, images: torch.Tensor, dec_input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = dec_input_ids.shape[1]
        assert seq_len <= self.max_txt_len, f"seq_len {seq_len} > max_txt_len {self.max_txt_len}"
        assert dec_input_ids.max().item() < len(self.vocab), "token id out of vocab range"

        vis_tokens = self.extract_visual_tokens(images)
        txt_tokens = self.tok_embed(dec_input_ids) + self.txt_pos_embed[:, :seq_len, :]
        joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)

        prefix_mask = build_prefix_mask(vis_tokens.shape[1], txt_tokens.shape[1], images.device)
        hidden = self.transformer(joint_seq, mask=prefix_mask, is_causal=False)
        return self.lm_head(hidden[:, vis_tokens.shape[1]:, :])

    @torch.no_grad()
    def generate(self, image: torch.Tensor, prompt: str = "", max_new_tokens: int = 4, device="cpu") -> str:
        assert prompt == "", "ModernizedVLM (vlm3) is not prompt-conditioned; call generate(image) with no prompt"
        self.eval()
        vis_tokens = self.extract_visual_tokens(image)
        num_vis = vis_tokens.shape[1]
        curr_tokens = torch.tensor([[self.vocab.bos_idx]], device=device)

        for _ in range(max_new_tokens):
            seq_len = curr_tokens.shape[1]
            txt_tokens = self.tok_embed(curr_tokens) + self.txt_pos_embed[:, :seq_len, :]
            joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)
            prefix_mask = build_prefix_mask(num_vis, seq_len, device)
            hidden = self.transformer(joint_seq, mask=prefix_mask, is_causal=False)
            next_id = torch.argmax(self.lm_head(hidden[:, -1, :]), dim=-1, keepdim=True)
            if next_id.item() == self.vocab.eos_idx:
                break
            curr_tokens = torch.cat([curr_tokens, next_id], dim=1)

        return self.vocab.decode(curr_tokens[0, 1:].tolist())


class InstructionVLM(ModernizedVLM):
    """vlm4: identical architecture to ModernizedVLM (vlm3) -- the only change is
    that generation is prompt-conditioned, so one trained model can do READ: (OCR)
    or SOLVE: (arithmetic) on the same image depending what's asked."""

    @torch.no_grad()
    def generate(self, image: torch.Tensor, prompt: str = "SOLVE:", max_new_tokens: int = 6, device="cpu") -> str:
        assert prompt, "InstructionVLM (vlm4) requires a task prompt, e.g. 'READ:' or 'SOLVE:'"
        self.eval()
        vis_tokens = self.extract_visual_tokens(image)
        num_vis = vis_tokens.shape[1]

        prompt_ids = [self.vocab.bos_idx] + self.vocab.encode(f"{prompt} ")
        curr_tokens = torch.tensor([prompt_ids], device=device)

        for _ in range(max_new_tokens):
            seq_len = curr_tokens.shape[1]
            assert seq_len <= self.max_txt_len, "generation exceeded max_txt_len"
            txt_tokens = self.tok_embed(curr_tokens) + self.txt_pos_embed[:, :seq_len, :]
            joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)
            prefix_mask = build_prefix_mask(num_vis, seq_len, device)
            hidden = self.transformer(joint_seq, mask=prefix_mask, is_causal=False)
            next_id = torch.argmax(self.lm_head(hidden[:, -1, :]), dim=-1, keepdim=True)
            if next_id.item() == self.vocab.eos_idx:
                break
            curr_tokens = torch.cat([curr_tokens, next_id], dim=1)

        return self.vocab.decode(curr_tokens[0, len(prompt_ids):].tolist())


class GroundedInstructionVLM(nn.Module):
    """vlm5: further modernizes the vision stem (GroupNorm + nn.PixelUnshuffle) and
    adds a third task, LOCATE: <char>, which must emit that character's bounding box
    as '[x1,y1,x2,y2]' -- visual grounding, not just recognition/arithmetic."""

    def __init__(
        self,
        vocab,
        img_h: int = 32,
        img_w: int = 64,
        img_channels: int = 1,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        max_txt_len: int = 40,
    ):
        super().__init__()
        self.vocab = vocab
        self.img_h, self.img_w, self.img_channels = img_h, img_w, img_channels
        self.max_txt_len = max_txt_len
        self.num_vis_tokens = (img_h // 8) * (img_w // 8)

        self.vision_stem = PixelUnshuffleStemV2(in_channels=img_channels, d_model=d_model)
        self.vis_pos_embed = nn.Parameter(torch.randn(1, self.num_vis_tokens, d_model) * 0.02)

        self.tok_embed = nn.Embedding(len(vocab), d_model, padding_idx=vocab.pad_idx)
        self.txt_pos_embed = nn.Parameter(torch.randn(1, max_txt_len, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.lm_head = nn.Linear(d_model, len(vocab), bias=False)

    def extract_visual_tokens(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        assert (C, H, W) == (self.img_channels, self.img_h, self.img_w), (
            f"expected {(self.img_channels, self.img_h, self.img_w)} images, got {(C, H, W)}"
        )
        return self.vision_stem(images) + self.vis_pos_embed

    def forward(self, images: torch.Tensor, dec_input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = dec_input_ids.shape[1]
        assert seq_len <= self.max_txt_len, f"seq_len {seq_len} > max_txt_len {self.max_txt_len}"
        assert dec_input_ids.max().item() < len(self.vocab), "token id out of vocab range"

        vis_tokens = self.extract_visual_tokens(images)
        txt_tokens = self.tok_embed(dec_input_ids) + self.txt_pos_embed[:, :seq_len, :]
        joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)

        prefix_mask = build_prefix_mask(self.num_vis_tokens, seq_len, images.device)
        hidden = self.transformer(joint_seq, mask=prefix_mask, is_causal=False)
        return self.lm_head(hidden[:, self.num_vis_tokens:, :])

    @torch.no_grad()
    def generate(self, image: torch.Tensor, prompt: str = "READ:", max_new_tokens: int = 15, device="cpu") -> str:
        assert prompt, "GroundedInstructionVLM (vlm5) requires a task prompt, e.g. 'LOCATE: 7'"
        self.eval()
        vis_tokens = self.extract_visual_tokens(image)
        num_vis = vis_tokens.shape[1]

        prompt_ids = [self.vocab.bos_idx] + self.vocab.encode(f"{prompt} ")
        curr_tokens = torch.tensor([prompt_ids], device=device)

        for _ in range(max_new_tokens):
            seq_len = curr_tokens.shape[1]
            assert seq_len <= self.max_txt_len, "generation exceeded max_txt_len"
            txt_tokens = self.tok_embed(curr_tokens) + self.txt_pos_embed[:, :seq_len, :]
            joint_seq = torch.cat([vis_tokens, txt_tokens], dim=1)
            prefix_mask = build_prefix_mask(num_vis, seq_len, device)
            hidden = self.transformer(joint_seq, mask=prefix_mask, is_causal=False)
            next_id = torch.argmax(self.lm_head(hidden[:, -1, :]), dim=-1, keepdim=True)
            if next_id.item() == self.vocab.eos_idx:
                break
            curr_tokens = torch.cat([curr_tokens, next_id], dim=1)

        return self.vocab.decode(curr_tokens[0, len(prompt_ids):].tolist())


MODEL_REGISTRY = {
    "vlm1": MinimalVLM,
    "vlm2": ConvStemVLM,
    "vlm3": ModernizedVLM,
    "vlm4": InstructionVLM,
    "vlm5": GroundedInstructionVLM,
}

# Models whose attention is Prefix-LM (bidirectional vision / causal text) rather than
# fully causal -- attention-mass/heatmap visualizations only make sense for these.
PREFIX_LM_MODELS = {"vlm3", "vlm4", "vlm5"}


def build_model(cfg, vocab):
    assert cfg.model_version in MODEL_REGISTRY, (
        f"unknown model_version {cfg.model_version!r}, choose from {list(MODEL_REGISTRY)}"
    )
    model_cls = MODEL_REGISTRY[cfg.model_version]
    kwargs = dict(
        img_h=cfg.img_h,
        img_w=cfg.img_w,
        img_channels=cfg.img_channels,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
        dim_feedforward=cfg.dim_feedforward,
        max_txt_len=cfg.max_txt_len,
    )
    if cfg.model_version == "vlm1":
        kwargs["patch_size"] = cfg.patch_size
    elif cfg.model_version in ("vlm3", "vlm4"):
        kwargs["stem_dim"] = cfg.stem_dim
    return model_cls(vocab, **kwargs)
