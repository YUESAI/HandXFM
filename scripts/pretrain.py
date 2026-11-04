#!/usr/bin/env python3
"""HandXFM multi-expert masked latent alignment pretraining.

Released encoder: DINOv3 ViT-B/16. Frozen teachers: BiomedCLIP and a chest
radiograph ViT. The implementation retains the original training objectives:
expert alignment, masked latent reconstruction, CLS distillation, and EMA.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

class DropPath(nn.Module):
    """Per-sample stochastic depth, matching timm's default scale-by-keep behavior."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0:
            return x
        keep_prob = 1.0 - self.drop_prob
        mask_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(mask_shape).bernoulli_(keep_prob)
        return x * mask / keep_prob


LOGGER = logging.getLogger("handxfm")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DEFAULT_STUDENT = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DEFAULT_BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def make_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10, fill=0),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])


class HandRadiographDataset(Dataset):
    """Recursively discover hand radiographs from the specified training roots."""

    def __init__(self, roots: list[str], transform, exclude_names: list[str]):
        self.transform = transform
        self.paths: list[Path] = []
        exclusions = tuple(x.lower() for x in exclude_names)
        for root in roots:
            root_path = Path(root).expanduser()
            if not root_path.is_dir():
                raise FileNotFoundError(f"Training data directory not found: {root_path}")
            self.paths.extend(sorted(
                p for p in root_path.rglob("*")
                if p.is_file()
                and p.suffix.lower() in IMAGE_EXTENSIONS
                and not any(word in p.name.lower() for word in exclusions)
            ))
        if not self.paths:
            raise ValueError("No images found in --data-roots")
        LOGGER.info("Discovered %d training images", len(self.paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            with Image.open(path) as image:
                return self.transform(image.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"Unable to read image: {path}") from exc


class VisionEncoder(nn.Module):
    """DINOv3 vision encoder returning CLS followed by patch tokens."""

    def __init__(self, model_id: str, local_files_only: bool):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(
            model_id, local_files_only=local_files_only, use_fast=True
        )
        self.encoder = AutoModel.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        self.hidden_size = self.encoder.config.hidden_size
        self.num_register_tokens = getattr(self.encoder.config, "num_register_tokens", 0)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Expected input [B, 3, H, W]")
        # ToTensor has already scaled images into [0, 1].
        inputs = self.processor(
            images=[img.detach().cpu() for img in images],
            return_tensors="pt", do_rescale=False,
        )
        device = next(self.encoder.parameters()).device
        output = self.encoder(pixel_values=inputs["pixel_values"].to(device))
        tokens = output.last_hidden_state
        return torch.cat(
            [tokens[:, :1], tokens[:, 1 + self.num_register_tokens:]], dim=1
        )


class BiomedCLIPTeacher(nn.Module):
    def __init__(self, model_id: str, cache_dir: str | None):
        super().__init__()
        from open_clip import create_model_and_transforms
        self.model, _, self.preprocess = create_model_and_transforms(
            model_id, cache_dir=cache_dir
        )
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pixels = torch.stack([
            self.preprocess(transforms.ToPILImage()(image.detach().cpu()))
            for image in images
        ]).to(next(self.model.parameters()).device)
        features = self.model.visual.trunk.forward_features(pixels)
        if isinstance(features, dict):
            features = features.get("x", features.get("tokens"))
            if features is None:
                features = self.model.encode_image(pixels, proj=False).unsqueeze(1)
        if not isinstance(features, torch.Tensor) or features.ndim != 3:
            raise ValueError("BiomedCLIP visual teacher must return token embeddings")
        return features


class ChestXrayTeacher(nn.Module):
    def __init__(self, model_id: str, local_files_only: bool):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        self.encoder = AutoModel.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        self.encoder.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        inputs = self.processor(
            images=[img.detach().cpu() for img in images],
            return_tensors="pt", do_rescale=False,
        )
        device = next(self.encoder.parameters()).device
        return self.encoder(
            pixel_values=inputs["pixel_values"].to(device)
        ).last_hidden_state


class PatchMasker(nn.Module):
    def __init__(self, num_patches=196, mask_ratio=0.5, hw=14,
                 mask_type="random", edge_alpha=0.5):
        super().__init__()
        self.num_patches = num_patches
        self.mask_ratio = mask_ratio
        self.hw = hw
        self.mask_type = mask_type
        self.edge_alpha = edge_alpha
        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32)
        self.register_buffer("kx", kx.reshape(1, 1, 3, 3), persistent=False)
        self.register_buffer("ky", ky.reshape(1, 1, 3, 3), persistent=False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.shape[0]
        num_masked = int(self.num_patches * self.mask_ratio)
        masks = torch.zeros(batch_size, self.num_patches,
                            dtype=torch.bool, device=images.device)
        if self.mask_type == "edge":
            gray = images.mean(dim=1, keepdim=True)
            gx = F.conv2d(gray, self.kx, padding=1)
            gy = F.conv2d(gray, self.ky, padding=1)
            magnitude = (gx.square() + gy.square()).sqrt()
            grid = F.adaptive_avg_pool2d(magnitude, (self.hw, self.hw)).flatten(1)
            edge_prob = torch.softmax(grid, dim=1)
        for index in range(batch_size):
            if self.mask_type == "edge":
                probs = (self.edge_alpha / self.num_patches
                         + (1.0 - self.edge_alpha) * edge_prob[index])
                selected = torch.multinomial(probs, num_masked, replacement=False)
            else:
                selected = torch.randperm(self.num_patches, device=images.device)[:num_masked]
            masks[index, selected] = True
        return masks


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_scale=None,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError("Attention dimension must be divisible by num_heads")
        self.num_heads = num_heads
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query, key, value, key_padding_mask=None):
        batch, query_len, dim = query.shape
        key_len = key.shape[1]
        q = self.q(query).reshape(batch, query_len, self.num_heads, -1).transpose(1, 2)
        k = self.k(key).reshape(batch, key_len, self.num_heads, -1).transpose(1, 2)
        v = self.v(value).reshape(batch, key_len, self.num_heads, -1).transpose(1, 2)
        attention = (q @ k.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            attention = attention.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf")
            )
        attention = self.attn_drop(attention.softmax(dim=-1))
        out = (attention @ v).transpose(1, 2).reshape(batch, query_len, dim)
        return self.proj_drop(self.proj(out))


class RegressorBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop_path=0.0,
                 init_values=1e-5):
        super().__init__()
        self.norm1_q = nn.LayerNorm(dim)
        self.norm1_k = nn.LayerNorm(dim)
        self.norm1_v = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim), nn.Dropout(0.0),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, query, visible, pos_query, pos_visible, padding_mask=None):
        query = query + self.drop_path(self.gamma_1 * self.cross_attn(
            self.norm1_q(query + pos_query),
            self.norm1_k(visible + pos_visible),
            self.norm1_v(visible), key_padding_mask=padding_mask,
        ))
        return query + self.drop_path(self.gamma_2 * self.mlp(self.norm2(query)))


class MaskedTokenRegressor(nn.Module):
    def __init__(self, dim=768, depth=6, num_heads=8, mlp_ratio=4.0,
                 drop_path_rate=0.1, hw=14):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.register_buffer("pos_embed", self.build_sincos_pos(dim, hw), persistent=False)
        drop_paths = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([
            RegressorBlock(dim, num_heads, mlp_ratio, drop_paths[idx])
            for idx in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    @staticmethod
    def build_sincos_pos(dim, hw, temperature=10000.0):
        if dim % 4:
            raise ValueError("Regressor dimension must be divisible by 4")
        grid_w, grid_h = torch.meshgrid(
            torch.arange(hw).float(), torch.arange(hw).float(), indexing="ij"
        )
        omega = 1.0 / (temperature ** (torch.arange(dim // 4).float() / (dim // 4)))
        out_w = torch.einsum("m,d->md", grid_w.flatten(), omega)
        out_h = torch.einsum("m,d->md", grid_h.flatten(), omega)
        return torch.cat([
            torch.sin(out_w), torch.cos(out_w),
            torch.sin(out_h), torch.cos(out_h),
        ], dim=1)

    def forward(self, visible, masked_indices, visible_indices, visible_lengths):
        batch, visible_count, dim = visible.shape
        num_masked = masked_indices.shape[1]
        pos_masked = self.pos_embed[masked_indices]
        pos_visible = self.pos_embed[visible_indices]
        queries = self.mask_token.expand(batch, num_masked, dim).clone()
        padding_mask = (torch.arange(visible_count, device=visible.device)[None, :]
                        >= visible_lengths[:, None])
        for block in self.blocks:
            queries = block(queries, visible, pos_masked, pos_visible, padding_mask)
        return self.norm(queries)


def alignment_loss(student_visible, student_masked, teacher_visible, teacher_masked):
    return (F.mse_loss(student_visible, teacher_visible)
            + F.mse_loss(student_masked, teacher_masked))


class HandXFMPretrainer(nn.Module):
    def __init__(self, encoder, teachers, regressor, mask_ratio, mask_type,
                 edge_alpha, use_ema, ema_momentum, ema_loss_weight,
                 cls_loss_weight):
        super().__init__()
        self.encoder = encoder
        self.experts = nn.ModuleList(teachers)
        self.regressor = regressor
        self.masker = PatchMasker(mask_ratio=mask_ratio, mask_type=mask_type,
                                  edge_alpha=edge_alpha)
        self._proj_heads = nn.ModuleList([
            nn.LazyLinear(encoder.hidden_size) for _ in teachers
        ])
        self.use_ema = use_ema
        self.ema_momentum = ema_momentum
        self.ema_loss_weight = ema_loss_weight
        self.cls_loss_weight = cls_loss_weight
        if use_ema:
            self.encoder_m = copy.deepcopy(encoder)
            self.encoder_m.eval().requires_grad_(False)
        self._last_logs = {}

    def train(self, mode=True):
        super().train(mode)
        # Frozen teachers and the momentum encoder must never use training-time dropout.
        for teacher in self.experts:
            teacher.eval()
        if self.use_ema:
            self.encoder_m.eval()
        return self

    @torch.no_grad()
    def initialize_projection_heads(self, example: torch.Tensor):
        """Materialize LazyLinear parameters before optimizer construction."""
        for teacher, proj in zip(self.experts, self._proj_heads):
            tokens = teacher(example)
            proj(tokens[:, :1])

    @torch.no_grad()
    def update_ema(self):
        if self.use_ema:
            momentum = self.ema_momentum
            for student, teacher in zip(self.encoder.parameters(), self.encoder_m.parameters()):
                teacher.mul_(momentum).add_(student, alpha=1.0 - momentum)

    @staticmethod
    def gather_tokens(tokens, masks, keep_masked):
        indices = [((m if keep_masked else ~m).nonzero(as_tuple=True)[0]) for m in masks]
        selected = nn.utils.rnn.pad_sequence(
            [tokens[i, inds] for i, inds in enumerate(indices)], batch_first=True
        )
        padded_indices = nn.utils.rnn.pad_sequence(indices, batch_first=True)
        lengths = torch.tensor([len(x) for x in indices], device=tokens.device)
        return selected, padded_indices, lengths

    def forward(self, images):
        masks = self.masker(images)
        student_all = self.encoder(images)
        student_patches = student_all[:, 1:]
        expected = self.masker.num_patches
        if student_patches.shape[1] != expected:
            raise ValueError(f"Student must produce {expected} patch tokens")
        visible, visible_idx, visible_lengths = self.gather_tokens(
            student_patches, masks, keep_masked=False
        )
        _, masked_idx, _ = self.gather_tokens(student_patches, masks, keep_masked=True)
        predicted = self.regressor(visible, masked_idx, visible_idx, visible_lengths)
        total = torch.zeros((), device=images.device)
        logs = {}

        if self.use_ema and self.ema_loss_weight > 0:
            with torch.no_grad():
                momentum_patches = self.encoder_m(images)[:, 1:]
                momentum_visible, _, _ = self.gather_tokens(
                    momentum_patches, masks, keep_masked=False
                )
                momentum_masked, _, _ = self.gather_tokens(
                    momentum_patches, masks, keep_masked=True
                )
            ema_loss = alignment_loss(
                visible, predicted, momentum_visible, momentum_masked
            )
            total = total + self.ema_loss_weight * ema_loss
            logs["ema"] = ema_loss.detach().item()

        for index, (teacher, proj) in enumerate(zip(self.experts, self._proj_heads)):
            with torch.no_grad():
                teacher_tokens = teacher(images)
                if teacher_tokens.ndim != 3 or teacher_tokens.shape[1] != expected + 1:
                    raise ValueError(
                        f"Teacher {index} returned {tuple(teacher_tokens.shape)}; "
                        f"expected [B, {expected + 1}, D]."
                    )
                teacher_patches = teacher_tokens[:, 1:]
                teacher_visible, _, _ = self.gather_tokens(
                    teacher_patches, masks, keep_masked=False
                )
                teacher_masked, _, _ = self.gather_tokens(
                    teacher_patches, masks, keep_masked=True
                )
            projected_visible = proj(teacher_visible)
            projected_masked = proj(teacher_masked)
            expert_loss = alignment_loss(
                visible, predicted, projected_visible, projected_masked
            )
            total = total + expert_loss / len(self.experts)
            logs[f"expert{index}_alignment"] = expert_loss.detach().item()
            if self.cls_loss_weight > 0:
                cls_loss = F.mse_loss(student_all[:, :1], proj(teacher_tokens[:, :1]))
                total = total + self.cls_loss_weight * cls_loss / len(self.experts)
                logs[f"expert{index}_cls"] = cls_loss.detach().item()

        self._last_logs = logs
        return total


def set_encoder_trainable(model: HandXFMPretrainer, enabled: bool):
    model.encoder.requires_grad_(enabled)


def build_optimizer(model: HandXFMPretrainer, args):
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for p in list(model.regressor.parameters())
                   + list(model._proj_heads.parameters()) if p.requires_grad]
    if args.optimizer == "muon":
        if args.muon_module_dir:
            sys.path.insert(0, str(Path(args.muon_module_dir).expanduser()))
        try:
            from muon import MuonWithAuxAdam
        except ImportError as exc:
            raise ImportError(
                "Muon optimizer requested. Install MuonWithAuxAdam or pass "
                "--muon-module-dir pointing to a trusted module."
            ) from exc
        # Muon applies to matrices; bias, norm and 1D tensors use auxiliary Adam.
        muon_params = [p for p in head_params if p.ndim >= 2]
        aux_params = [p for p in head_params if p.ndim < 2]
        groups = []
        if muon_params:
            groups.append(dict(params=muon_params, use_muon=True,
                               lr=args.head_lr, weight_decay=args.weight_decay))
        if aux_params:
            groups.append(dict(params=aux_params, use_muon=False,
                               lr=args.head_lr, weight_decay=args.weight_decay,
                               betas=(0.9, 0.95)))
        if encoder_params:
            groups.append(dict(params=encoder_params, use_muon=False,
                               lr=args.enc_lr, weight_decay=args.weight_decay,
                               betas=(0.9, 0.95)))
        return MuonWithAuxAdam(groups)

    optimizer_class = torch.optim.Adam if args.optimizer == "adam" else torch.optim.AdamW
    groups = []
    if encoder_params:
        groups.append(dict(params=encoder_params, lr=args.enc_lr))
    if head_params:
        groups.append(dict(params=head_params, lr=args.head_lr))
    return optimizer_class(groups, weight_decay=args.weight_decay)


def save_checkpoint(model, optimizer, epoch: int, loss: float, out_dir: Path):
    """Retain legacy checkpoint keys for compatibility with earlier training code."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"handx_pretrain_multiexpert_224_{epoch}.pt"
    torch.save({
        "student_state": model.encoder.state_dict(),
        "ema_state": model.encoder_m.state_dict() if model.use_ema else None,
        "regressor_state": model.regressor.state_dict(),
        "proj_heads_state": model._proj_heads.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "avg_loss": loss,
    }, path)
    LOGGER.info("Saved checkpoint: %s", path)


def restore_checkpoint(model, path: str):
    """Load only locally trusted training checkpoints containing optimizer state."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = ("student_state", "regressor_state", "proj_heads_state", "epoch")
    missing = [name for name in required if name not in checkpoint]
    if missing:
        raise KeyError(f"Missing checkpoint fields: {missing}")
    model.encoder.load_state_dict(checkpoint["student_state"], strict=True)
    model.regressor.load_state_dict(checkpoint["regressor_state"], strict=True)
    model._proj_heads.load_state_dict(checkpoint["proj_heads_state"], strict=True)
    if model.use_ema:
        if checkpoint.get("ema_state") is None:
            raise KeyError("Resume with --use-ema requires checkpoint 'ema_state'")
        model.encoder_m.load_state_dict(checkpoint["ema_state"], strict=True)
    return int(checkpoint["epoch"]) + 1, checkpoint.get("optimizer")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args):
    if not (0.0 < args.mask_ratio < 1.0):
        raise ValueError("--mask-ratio must be strictly between 0 and 1")
    if not (0.0 <= args.mask_edge_alpha <= 1.0):
        raise ValueError("--mask-edge-alpha must be in [0, 1]")
    if args.reg_dim % 4 or args.reg_dim % args.reg_heads:
        raise ValueError("--reg-dim must be divisible by 4 and --reg-heads")
    if args.image_size != 224:
        raise ValueError("This release implements the 224x224, 14x14-patch setup")

    set_seed(args.seed)
    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = device.type == "cuda"
    dataset = HandRadiographDataset(
        args.data_roots, make_transform(args.image_size), args.exclude_names
    )
    if len(dataset) < args.batch_size:
        raise ValueError("Dataset smaller than batch size with drop_last=True")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        drop_last=True, persistent_workers=args.num_workers > 0,
    )

    encoder = VisionEncoder(args.student_model, args.local_files_only)
    teachers = [
        BiomedCLIPTeacher(args.biomedclip_model, args.hf_cache_dir),
        ChestXrayTeacher(args.chest_model, args.local_files_only),
    ]
    regressor = MaskedTokenRegressor(
        dim=args.reg_dim, depth=args.reg_depth, num_heads=args.reg_heads,
        mlp_ratio=args.reg_mlp_ratio, drop_path_rate=args.reg_drop_path,
    )
    if encoder.hidden_size != args.reg_dim:
        raise ValueError("--reg-dim must match student encoder's hidden size")
    model = HandXFMPretrainer(
        encoder, teachers, regressor, args.mask_ratio, args.mask_type,
        args.mask_edge_alpha, args.use_ema, args.ema_m,
        args.ema_loss_weight, args.cls_loss_weight,
    ).to(device)
    model.eval()
    example = dataset[0].unsqueeze(0).to(device)
    model.initialize_projection_heads(example)

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_config.json").open("w") as file:
        json.dump(vars(args), file, indent=2)

    start_epoch, saved_optimizer = (1, None)
    if args.resume:
        start_epoch, saved_optimizer = restore_checkpoint(model, args.resume)
        LOGGER.info("Resuming at epoch %d", start_epoch)
    frozen = start_epoch <= args.freeze_epochs
    set_encoder_trainable(model, not frozen)
    optimizer = build_optimizer(model, args)
    if saved_optimizer and not args.reset_optimizer:
        optimizer.load_state_dict(saved_optimizer)

    for epoch in range(start_epoch, args.epochs + 1):
        if frozen and epoch > args.freeze_epochs:
            frozen = False
            set_encoder_trainable(model, True)
            optimizer = build_optimizer(model, args)
            LOGGER.info("Unfroze student encoder at epoch %d", epoch)

        model.train()
        total_loss = 0.0
        for step, images in enumerate(loader, start=1):
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = model(images)
            loss.backward()
            optimizer.step()
            model.update_ema()
            total_loss += loss.detach().item()
            if step % args.log_every == 0:
                details = " ".join(
                    f"{name}={value:.4f}" for name, value in model._last_logs.items()
                )
                LOGGER.info("Epoch %d step %d: loss=%.4f %s",
                            epoch, step, loss.item(), details)
        mean_loss = total_loss / len(loader)
        LOGGER.info("Epoch %d/%d: mean loss %.6f", epoch, args.epochs, mean_loss)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            save_checkpoint(model, optimizer, epoch, mean_loss, output_dir)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_argument_group("data")
    data.add_argument("--data-roots", "--data_roots", nargs="+", required=True,
                      help="Directories containing training images (searched recursively)")
    data.add_argument("--exclude-names", nargs="*", default=["foot", "feet"],
                      help="Case-insensitive filename substrings to exclude")
    data.add_argument("--image-size", type=int, default=224)
    data.add_argument("--batch-size", "--batch_size", type=int, default=128)
    data.add_argument("--num-workers", "--num_workers", type=int, default=8)

    model = parser.add_argument_group("models")
    model.add_argument("--student-model", default=DEFAULT_STUDENT,
                       help="HF model ID or local DINOv3 directory")
    model.add_argument("--chest-model", required=True,
                       help="HF model ID or local chest X-ray ViT directory")
    model.add_argument("--biomedclip-model", default=DEFAULT_BIOMEDCLIP)
    model.add_argument("--local-files-only", action="store_true")
    model.add_argument("--hf-cache-dir", default=None)
    model.add_argument("--reg-dim", type=int, default=768)
    model.add_argument("--reg-depth", type=int, default=6)
    model.add_argument("--reg-heads", type=int, default=8)
    model.add_argument("--reg-mlp-ratio", type=float, default=4.0)
    model.add_argument("--reg-drop-path", type=float, default=0.1)

    optimization = parser.add_argument_group("optimization")
    optimization.add_argument("--epochs", type=int, default=10)
    optimization.add_argument("--enc-lr", type=float, default=3e-5)
    optimization.add_argument("--head-lr", type=float, default=1e-4)
    optimization.add_argument("--weight-decay", type=float, default=0.0)
    optimization.add_argument("--optimizer", choices=["adam", "adamw", "muon"], default="adam")
    optimization.add_argument("--muon-module-dir", default=None,
                              help="Directory containing a licensed muon.py (for --optimizer muon)")
    optimization.add_argument("--freeze-epochs", type=int, default=0)
    optimization.add_argument("--mask-ratio", type=float, default=0.5)
    optimization.add_argument("--mask-type", choices=["random", "edge"], default="random")
    optimization.add_argument("--mask-edge-alpha", type=float, default=0.5,
                              help="Uniform fraction (0=edge only; 1=uniform only)")
    optimization.add_argument("--use-ema", action="store_true")
    optimization.add_argument("--ema-m", type=float, default=0.996)
    optimization.add_argument("--ema-loss-weight", type=float, default=0.0)
    optimization.add_argument("--cls-loss-weight", type=float, default=0.0)

    output = parser.add_argument_group("outputs")
    output.add_argument("--output-dir", required=True)
    output.add_argument("--save-every", type=int, default=1)
    output.add_argument("--log-every", type=int, default=100)
    output.add_argument("--resume", default=None)
    output.add_argument("--reset-optimizer", action="store_true")
    output.add_argument("--seed", type=int, default=42)
    output.add_argument("--device", default=None)
    return parser


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = make_parser().parse_args()
    if args.epochs < 1 or args.save_every < 1 or args.log_every < 1:
        raise ValueError("epochs, save-every, and log-every must be positive")
    train(args)


if __name__ == "__main__":
    main()
